//! The engine settings this plugin offers to a deployment.
//!
//! The POM knows no engine: an inference service publishes the settings it
//! takes (`host.services`, field `settings`), the deploy inspector draws
//! them, and the chosen values come back in `engine.load`
//! (`params.settings`). `launch::command` maps them to Basalt's flags
//! (`docs/configuration/index.md` of the Basalt release). A `select` whose
//! value is `default` passes no flag: Basalt picks its own per model.

use serde_json::{json, Map, Value};

pub struct Setting {
    pub key: &'static str,
    /// `number`, `integer`, `boolean` or `select`.
    pub kind: &'static str,
    pub en: (&'static str, &'static str),
    pub pt: (&'static str, &'static str),
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub options: &'static [&'static str],
    pub pom: bool,
}

const fn select(
    key: &'static str,
    en: (&'static str, &'static str),
    pt: (&'static str, &'static str),
    options: &'static [&'static str],
) -> Setting {
    Setting {
        key,
        kind: "select",
        en,
        pt,
        min: None,
        max: None,
        options,
        pom: false,
    }
}

const fn integer(
    key: &'static str,
    en: (&'static str, &'static str),
    pt: (&'static str, &'static str),
    min: f64,
    max: f64,
) -> Setting {
    Setting {
        key,
        kind: "integer",
        en,
        pt,
        min: Some(min),
        max: Some(max),
        options: &[],
        pom: false,
    }
}

/// The engine's settings: `(label, description)` in English and Portuguese.
pub fn all() -> Vec<Setting> {
    vec![
        select(
            "drafter",
            (
                "Draft model",
                "Which drafter of the pack proposes tokens: DFlash 2 (default on one card), MTP (default with several cards) or DMTP.",
            ),
            (
                "Modelo de rascunho",
                "Qual drafter do pack propõe tokens: DFlash 2 (padrão numa placa), MTP (padrão com várias placas) ou DMTP.",
            ),
            &["default", "dflash2", "mtp", "dmtp"],
        ),
        select(
            "spec",
            (
                "Draft tokens",
                "Longest verify window of speculative decoding; off turns drafting off.",
            ),
            (
                "Tokens de rascunho",
                "Maior janela de verificação da decodificação especulativa; off desliga o rascunho.",
            ),
            &["default", "off", "4", "6", "8", "12", "16"],
        ),
        select(
            "kv",
            (
                "KV cache type",
                "How the KV cache is stored. Each model accepts only some types (Qwen4: fp16, int8, nvfp4, q4_0; DeepSeek: fp8, fp16).",
            ),
            (
                "Tipo do cache KV",
                "Como o cache KV é guardado. Cada modelo aceita só alguns tipos (Qwen4: fp16, int8, nvfp4, q4_0; DeepSeek: fp8, fp16).",
            ),
            &["default", "fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5", "fp8"],
        ),
        select(
            "gpu_mode",
            (
                "Several GPUs",
                "What the chosen cards do together when there are two or more: peer (experts on the second card), split (layers) or tensor.",
            ),
            (
                "Várias GPUs",
                "O que as placas escolhidas fazem juntas quando são duas ou mais: peer (experts na segunda placa), split (camadas) ou tensor.",
            ),
            &["peer", "split", "tensor"],
        ),
        select(
            "vision",
            (
                "Images",
                "Image input through the pack's own projector: auto follows the deployment's vision switch (on the GPU), or off, on the GPU (dynamic), on the CPU.",
            ),
            (
                "Imagens",
                "Entrada de imagens pelo projetor do próprio pack: auto segue a chave de visão da implantação (na GPU), ou desligada, na GPU (dynamic), na CPU.",
            ),
            &["auto", "off", "dynamic", "cpu"],
        ),
        select(
            "reasoning_effort",
            (
                "Reasoning effort",
                "Effort for requests that name none.",
            ),
            (
                "Esforço de raciocínio",
                "Esforço para pedidos que não dizem nenhum.",
            ),
            &["default", "none", "low", "medium", "high", "xhigh", "max"],
        ),
        integer(
            "kv_resident",
            (
                "KV cells in VRAM",
                "Keep this many KV cells on the card and the rest in RAM (0 = all on the card; Qwen4 and Flash-Next: at least 20480).",
            ),
            (
                "Células de KV na VRAM",
                "Mantém essas células de KV na placa e o resto na RAM (0 = tudo na placa; Qwen4 e Flash-Next: no mínimo 20480).",
            ),
            0.0,
            16_777_216.0,
        ),
        integer(
            "conversation_cache_mib",
            (
                "Conversation cache (MiB)",
                "RAM for parked conversations, so a returning one resumes without reading its prompt again (0 = off).",
            ),
            (
                "Cache de conversas (MiB)",
                "RAM para conversas estacionadas, para uma que volta continuar sem ler o prompt de novo (0 = desligado).",
            ),
            0.0,
            1_048_576.0,
        ),
        integer(
            "ram_reserve_mib",
            (
                "RAM kept free (MiB)",
                "RAM left for the rest of the machine; experts in RAM take what is above it (Basalt's default: 2048).",
            ),
            (
                "RAM livre (MiB)",
                "RAM deixada para o resto da máquina; os experts na RAM usam o que sobra (padrão do Basalt: 2048).",
            ),
            0.0,
            1_048_576.0,
        ),
        integer(
            "vram_reserve_mib",
            (
                "VRAM kept free (MiB)",
                "VRAM kept free on the main card for graphs and scratch (0 = the model's own default).",
            ),
            (
                "VRAM livre (MiB)",
                "VRAM livre na placa principal para grafos e rascunho (0 = o padrão do modelo).",
            ),
            0.0,
            262_144.0,
        ),
    ]
}

pub fn schema() -> Value {
    Value::Array(
        all()
            .into_iter()
            .map(|setting| {
                let mut entry = json!({
                    "key": setting.key,
                    "type": setting.kind,
                    "label": {"en": setting.en.0, "pt-BR": setting.pt.0},
                    "description": {"en": setting.en.1, "pt-BR": setting.pt.1},
                });
                if let Some(min) = setting.min {
                    entry["min"] = json!(min);
                }
                if let Some(max) = setting.max {
                    entry["max"] = json!(max);
                }
                if !setting.options.is_empty() {
                    entry["options"] = json!(setting.options);
                }
                if setting.pom {
                    entry["placement"] = json!("pom");
                }
                entry
            })
            .collect(),
    )
}

/// The values of a load request that name a published key and have its type;
/// the rest are dropped, never passed to the engine.
pub fn select_values(values: &Value) -> Map<String, Value> {
    let Some(values) = values.as_object() else {
        return Map::new();
    };
    all()
        .into_iter()
        .filter_map(|setting| {
            let value = values.get(setting.key)?;
            let in_range = |number: f64| {
                setting.min.is_none_or(|min| number >= min)
                    && setting.max.is_none_or(|max| number <= max)
            };
            let valid = match setting.kind {
                "integer" => value.as_i64().is_some_and(|number| in_range(number as f64)),
                "number" => value.as_f64().is_some_and(in_range),
                "boolean" => value.is_boolean(),
                "select" => value
                    .as_str()
                    .is_some_and(|choice| setting.options.contains(&choice)),
                _ => false,
            };
            valid.then(|| (setting.key.to_owned(), value.clone()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_has_both_languages_and_a_known_type() {
        for setting in all() {
            assert!(["number", "integer", "boolean", "select"].contains(&setting.kind));
            assert!(!setting.en.0.is_empty() && !setting.pt.0.is_empty());
            assert_eq!(setting.kind == "select", !setting.options.is_empty());
        }
    }

    #[test]
    fn only_published_and_valid_values_reach_the_engine() {
        let chosen = select_values(&json!({"drafter": "mtp", "kv_resident": 20480, "unknown": 1}));
        assert_eq!(chosen.get("drafter"), Some(&json!("mtp")));
        assert_eq!(chosen.get("kv_resident"), Some(&json!(20480)));
        assert!(chosen.get("unknown").is_none());
        assert!(select_values(&json!({"drafter": "eagle"})).is_empty());
        assert!(select_values(&json!({"kv_resident": -1})).is_empty());
        assert!(select_values(&Value::Null).is_empty());
    }
}
