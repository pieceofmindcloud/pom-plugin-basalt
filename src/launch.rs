//! What is particular to Basalt: where its runtime is, how its server is
//! started for one deployment, and what it can do. Everything else in the
//! plugin (supervision, the POM generation route, the service, the status)
//! is engine-agnostic.
//!
//! The runtime is Basalt's own release archive (`engine.lock`), unpacked as
//! is, plus a `.venv` with its pinned `requirements.txt`
//! (`scripts/build-runtime.sh`). `bin/basalt serve MODEL.basalt` starts its
//! Python server over the engine binary. Basalt reads its own packs
//! (`*.basalt`), never a GGUF, runs whole on one machine (no layer split
//! across machines) and only on Blackwell cards.

use crate::engine::LoadRequest;
use std::path::{Path, PathBuf};

/// GGUF `general.architecture` values this engine runs as GGUF files: none.
pub const ARCHITECTURES: &[&str] = &[];
/// The `general.architecture` of the packs Basalt's server has a dialect for
/// (`serve/models/__init__.py`, `dialect_for`); the POM catalogs packs with
/// `format: "basalt"` and offers them to this service by these names.
pub const BASALT_ARCHITECTURES: &[&str] = &[
    "qwen4exp",
    "qwen35",
    "qwen35moe",
    "deepseek41",
    "gemma4",
    "ernie55",
    "glm5next",
    "glm5-next",
    "hy4flash",
    "hy_v4_flash",
    "inkling2",
];
/// NVIDIA compute capabilities Basalt runs on: desktop Blackwell (sm_120)
/// and the integrated Blackwell of the DGX Spark (sm_121).
pub const GPU_COMPUTE_CAPABILITIES: &[&str] = &["12.0", "12.1"];
/// Images go through the pack's own projector: the POM catalogs a pack with a
/// `vision` section as its own projector, so a deployment with vision on
/// sends the pack as `mmproj_path`, and `--vision` follows it (setting
/// `vision`, `auto` by default).
pub const VISION: bool = true;
/// The engine runs a POM layer slice as one stage of a split (feature L6).
pub const STAGES: bool = false;
pub const STAGE_RANGES: &[&str] = &[];
/// POM settings that apply to this engine's deployments (`pom_settings`).
/// `inference_role` lets the POM put the whole model on several machines and
/// balance the requests between them (each runs Basalt alone).
pub const POM_SETTINGS: &[&str] = &["inference_role"];
/// How long a model may take to load before the load is an error.
pub const LOAD_TIMEOUT_SECS: u64 = 1800;
/// The environment variable an operator sets to a runtime built by hand.
pub const RUNTIME_ENV: &str = "POM_BASALT_RUNTIME_DIR";

/// One start of the engine's server.
#[derive(Debug, Clone, PartialEq)]
pub struct Launch {
    pub program: PathBuf,
    pub args: Vec<String>,
    /// Added to a cleared environment (`PATH` and `HOME` are kept).
    pub env: Vec<(String, String)>,
    /// A GET that answers 200 once the model is loaded.
    pub health_path: String,
    /// The model name the engine's OpenAI API expects in requests.
    pub served_model: String,
}

/// What a usable runtime directory holds.
pub fn is_runtime(dir: &Path) -> bool {
    dir.join("bin/basalt").is_file() && python(dir).is_file()
}

fn python(runtime: &Path) -> PathBuf {
    runtime.join(".venv/bin/python")
}

/// The runtime, first match wins: the operator's directory, then the
/// `build/runtime` of the source this library was built from (the POM's
/// development rebuild compiles the mounted source, so the node reads the
/// runtime straight from the mount), then the plugin directory's copy.
pub fn find_runtime(plugin_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        std::env::var_os(RUNTIME_ENV).map(PathBuf::from),
        Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("build/runtime")),
        Some(plugin_dir.join("runtime")),
    ];
    candidates.into_iter().flatten().find(|dir| is_runtime(dir))
}

/// The version a runtime reports, for the dashboard (`RUNTIME.json`).
pub fn runtime_version(runtime: &Path) -> Option<String> {
    let text = std::fs::read_to_string(runtime.join("RUNTIME.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value["version"].as_str().map(str::to_owned)
}

/// Whether the health answer says the model is loaded. Basalt 0.7.2's
/// `/health` answers 200 while it still loads (`--health-loading 503` came
/// later), with `"loaded": false`; only `"loaded": true` is ready.
pub fn is_ready(status: u16, body: &str) -> bool {
    status == 200
        && serde_json::from_str::<serde_json::Value>(body)
            .is_ok_and(|health| health["loaded"] == serde_json::Value::Bool(true))
}

/// `nvidia-smi --query-gpu=index,compute_cap --format=csv,noheader` read
/// as `index -> capability`.
pub fn parse_compute_caps(csv: &str) -> Vec<(u32, String)> {
    csv.lines()
        .filter_map(|line| {
            let (index, cap) = line.split_once(',')?;
            Some((index.trim().parse().ok()?, cap.trim().to_owned()))
        })
        .collect()
}

/// The chosen GPUs Basalt runs on. A card `caps` names with another
/// capability is left out; one it does not name stays (the engine refuses it
/// with its own message). With no GPU chosen, every Blackwell card `caps`
/// lists. The POM filters the same way before `engine.load`; this is the
/// check for a node that does not.
pub fn blackwell_gpus(chosen: &[u32], caps: &[(u32, String)]) -> Vec<u32> {
    let runs = |index: u32| {
        caps.iter()
            .find(|(i, _)| *i == index)
            .is_none_or(|(_, cap)| GPU_COMPUTE_CAPABILITIES.contains(&cap.as_str()))
    };
    if chosen.is_empty() {
        return caps
            .iter()
            .filter(|(_, cap)| GPU_COMPUTE_CAPABILITIES.contains(&cap.as_str()))
            .map(|(index, _)| *index)
            .collect();
    }
    chosen
        .iter()
        .copied()
        .filter(|index| runs(*index))
        .collect()
}

fn read_compute_caps() -> Vec<(u32, String)> {
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=index,compute_cap", "--format=csv,noheader"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| parse_compute_caps(&String::from_utf8_lossy(&output.stdout)))
        .unwrap_or_default()
}

pub fn command(runtime: &Path, request: &LoadRequest, port: u16) -> Result<Launch, String> {
    command_with(runtime, request, port, &read_compute_caps())
}

/// `command` with the machine's cards given, for the tests.
pub fn command_with(
    runtime: &Path,
    request: &LoadRequest,
    port: u16,
    caps: &[(u32, String)],
) -> Result<Launch, String> {
    if request
        .model_path
        .extension()
        .is_none_or(|extension| extension != "basalt")
    {
        return Err(format!(
            "Basalt runs .basalt packs only, not {}",
            request.model_path.display()
        ));
    }
    let gpus = blackwell_gpus(&request.gpus, caps);
    if gpus.is_empty() {
        return Err(format!(
            "no Blackwell GPU (compute capability {}) among the chosen cards",
            GPU_COMPUTE_CAPABILITIES.join(" or ")
        ));
    }
    let mut args = vec![
        "serve".into(),
        request.model_path.display().to_string(),
        "--python".into(),
        python(runtime).display().to_string(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "--alias".into(),
        request.model_label.clone(),
        "--max-context".into(),
        request.context.to_string(),
        // The POM asks for the room its own count leaves, which does not see
        // an image's tokens: the engine shortens max_tokens to what is left
        // instead of refusing the turn.
        "--fit-max-tokens".into(),
    ];
    // GLM and ERNIE run one slot and refuse the flag.
    if request.sessions > 1 {
        args.extend(["--max-running".into(), request.sessions.min(64).to_string()]);
    }
    // The cards are renumbered from 0 by CUDA_VISIBLE_DEVICES below.
    if gpus.len() > 1 {
        let all: Vec<String> = (0..gpus.len()).map(|index| index.to_string()).collect();
        let mode = request
            .settings
            .get("gpu_mode")
            .and_then(|mode| mode.as_str())
            .unwrap_or("peer");
        args.extend([
            "--gpu".into(),
            all.join(","),
            "--gpu-mode".into(),
            mode.to_owned(),
        ]);
    }
    // `auto` (or no choice): images on the GPU when the deployment turned
    // vision on (the POM then names the pack itself as the projector).
    let vision = request
        .settings
        .get("vision")
        .and_then(|vision| vision.as_str())
        .unwrap_or("auto");
    if vision == "auto" && request.mmproj_path.is_some() {
        args.extend(["--vision".into(), "dynamic".into()]);
    }
    for (key, value) in &request.settings {
        let flag = format!("--{}", key.replace('_', "-"));
        let value = match value {
            // A switch is the bare flag; off passes nothing.
            serde_json::Value::Bool(true) => {
                args.push(flag);
                continue;
            }
            serde_json::Value::Bool(false) => continue,
            serde_json::Value::String(text) => text.clone(),
            other => other.to_string(),
        };
        let value = match (key.as_str(), value.as_str()) {
            (_, "default") | ("gpu_mode", _) | ("vision", "auto") => continue,
            ("spec", "off") => "0".to_owned(),
            ("vram_reserve_mib", "0") => continue,
            _ => value,
        };
        args.extend([flag, value]);
    }
    let visible: Vec<String> = gpus.iter().map(u32::to_string).collect();
    Ok(Launch {
        program: runtime.join("bin/basalt"),
        args,
        env: vec![
            ("CUDA_VISIBLE_DEVICES".into(), visible.join(",")),
            // CUDA 13 runtime libraries the release links against: the ones
            // the runtime carries first, else the node image's.
            (
                "LD_LIBRARY_PATH".into(),
                format!(
                    "{}:/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda/targets/sbsa-linux/lib",
                    runtime.join("lib").display()
                ),
            ),
        ],
        health_path: "/health".into(),
        served_model: request.model_label.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn caps() -> Vec<(u32, String)> {
        vec![(0, "8.6".into()), (1, "12.0".into()), (2, "12.0".into())]
    }

    #[test]
    fn the_server_listens_on_loopback_on_the_given_port() {
        let request = LoadRequest::from_json(
            &json!({"model_path": crate::abs("/models/q.basalt"), "model_label": "q", "n_ctx": 8192, "gpus": [1]}),
        )
        .unwrap();
        let launch = command_with(Path::new("/rt"), &request, 4242, &caps()).unwrap();
        let args = launch.args.join(" ");
        assert!(args.starts_with(&format!(
            "serve {} --python {}",
            crate::abs("/models/q.basalt"),
            python(Path::new("/rt")).display()
        )));
        assert!(args.contains("--host 127.0.0.1 --port 4242"));
        assert!(!args.contains("--gpu "), "one card needs no --gpu");
        assert!(launch
            .env
            .contains(&("CUDA_VISIBLE_DEVICES".into(), "1".into())));
        assert!(!args.contains("key"), "no secret on the command line");
    }

    #[test]
    fn ready_only_once_the_model_is_loaded() {
        assert!(!is_ready(
            200,
            r#"{"status":"ok","loaded":false,"loading":true}"#
        ));
        assert!(is_ready(200, r#"{"status":"ok","loaded":true}"#));
        assert!(!is_ready(503, r#"{"status":"starting"}"#));
        assert!(!is_ready(200, "not json"));
    }

    #[test]
    fn only_blackwell_cards_are_used() {
        assert_eq!(blackwell_gpus(&[0, 1], &caps()), vec![1]);
        assert_eq!(blackwell_gpus(&[], &caps()), vec![1, 2]);
        assert_eq!(blackwell_gpus(&[5], &caps()), vec![5], "unknown card stays");
        let request =
            LoadRequest::from_json(&json!({"model_path": crate::abs("/m.basalt"), "gpus": [0]}))
                .unwrap();
        assert!(command_with(Path::new("/rt"), &request, 1, &caps()).is_err());
    }

    #[test]
    fn two_cards_get_a_mode_and_settings_become_flags() {
        let request = LoadRequest::from_json(&json!({
            "model_path": crate::abs("/m.basalt"), "gpus": [1, 2], "max_sessions": 4,
            "settings": {"drafter": "mtp", "spec": "off", "kv": "default", "gpu_mode": "split"}
        }))
        .unwrap();
        let launch = command_with(Path::new("/rt"), &request, 1, &caps()).unwrap();
        let args = launch.args.join(" ");
        assert!(args.contains("--gpu 0,1 --gpu-mode split"));
        assert!(args.contains("--max-running 4"));
        assert!(args.contains("--drafter mtp"));
        assert!(args.contains("--spec 0"));
        assert!(!args.contains("--kv"));
        assert!(launch
            .env
            .contains(&("CUDA_VISIBLE_DEVICES".into(), "1,2".into())));
    }

    #[test]
    fn vision_follows_the_deployment_unless_chosen() {
        let on = LoadRequest::from_json(
            &json!({"model_path": crate::abs("/m.basalt"), "mmproj_path": crate::abs("/m.basalt"), "gpus": [1]}),
        )
        .unwrap();
        let args = command_with(Path::new("/rt"), &on, 1, &caps())
            .unwrap()
            .args
            .join(" ");
        assert!(args.contains("--vision dynamic"));
        let off =
            LoadRequest::from_json(&json!({"model_path": crate::abs("/m.basalt"), "gpus": [1]}))
                .unwrap();
        let args = command_with(Path::new("/rt"), &off, 1, &caps())
            .unwrap()
            .args
            .join(" ");
        assert!(!args.contains("--vision"));
        let cpu = LoadRequest::from_json(&json!({
            "model_path": crate::abs("/m.basalt"), "mmproj_path": crate::abs("/m.basalt"), "gpus": [1], "settings": {"vision": "cpu"}
        }))
        .unwrap();
        let args = command_with(Path::new("/rt"), &cpu, 1, &caps())
            .unwrap()
            .args
            .join(" ");
        assert!(args.contains("--vision cpu") && !args.contains("dynamic"));
    }

    #[test]
    fn a_gguf_is_refused() {
        let request =
            LoadRequest::from_json(&json!({"model_path": crate::abs("/m.gguf")})).unwrap();
        assert!(command_with(Path::new("/rt"), &request, 1, &caps()).is_err());
    }
}
