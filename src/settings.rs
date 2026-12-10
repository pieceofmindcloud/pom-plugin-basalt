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

const fn number(
    key: &'static str,
    en: (&'static str, &'static str),
    pt: (&'static str, &'static str),
    min: f64,
    max: f64,
) -> Setting {
    Setting {
        kind: "number",
        ..integer(key, en, pt, min, max)
    }
}

const fn boolean(
    key: &'static str,
    en: (&'static str, &'static str),
    pt: (&'static str, &'static str),
) -> Setting {
    Setting {
        kind: "boolean",
        min: None,
        max: None,
        ..integer(key, en, pt, 0.0, 0.0)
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
        number(
            "temperature",
            ("Default temperature", "Sampling temperature for requests that name none (empty: the pack's own)."),
            ("Temperatura padrão", "Temperatura de amostragem para pedidos que não dizem nenhuma (vazio: a do pack)."),
            0.0,
            2.0,
        ),
        number(
            "top_p",
            ("Default top_p", "Nucleus sampling for requests that name none (empty: the pack's own)."),
            ("top_p padrão", "Amostragem por núcleo para pedidos que não dizem nenhum (vazio: o do pack)."),
            0.0,
            1.0,
        ),
        integer(
            "top_k",
            ("Default top_k", "Candidate tokens for requests that name none (empty: the pack's own)."),
            ("top_k padrão", "Tokens candidatos para pedidos que não dizem nenhum (vazio: o do pack)."),
            0.0,
            1000.0,
        ),
        number(
            "min_p",
            ("Default min_p", "Minimum probability for requests that name none (empty: the pack's own)."),
            ("min_p padrão", "Probabilidade mínima para pedidos que não dizem nenhuma (vazio: a do pack)."),
            0.0,
            1.0,
        ),
        number(
            "presence_penalty",
            ("Default presence_penalty", "Presence penalty for requests that name none (empty: the pack's own)."),
            ("presence_penalty padrão", "Penalidade de presença para pedidos que não dizem nenhuma (vazio: a do pack)."),
            -2.0,
            2.0,
        ),
        number(
            "repetition_penalty",
            ("Default repetition_penalty", "Repetition penalty for requests that name none (empty: the pack's own)."),
            ("repetition_penalty padrão", "Penalidade de repetição para pedidos que não dizem nenhuma (vazio: a do pack)."),
            0.0,
            3.0,
        ),
        integer(
            "reasoning_budget_tokens",
            ("Thinking budget", "Thinking tokens for requests that name no budget; a request's own value wins (0 = none)."),
            ("Orçamento de raciocínio", "Tokens de raciocínio para pedidos que não dizem orçamento; o valor do pedido vence (0 = nenhum)."),
            0.0,
            1_048_576.0,
        ),
        integer(
            "thinking_loop_tokens",
            ("Thinking loop stop", "End thinking when one token repeats this many times in a row (Basalt's default: 256; 0 = off)."),
            ("Parada de laço no raciocínio", "Encerra o raciocínio quando um token se repete tantas vezes seguidas (padrão do Basalt: 256; 0 = desligado)."),
            0.0,
            1_048_576.0,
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
            "conversation_cache_slots",
            ("Parked conversations", "At most this many conversations parked in RAM (Basalt's default: 4). Applies with a conversation cache."),
            ("Conversas estacionadas", "No máximo este número de conversas estacionadas na RAM (padrão do Basalt: 4). Vale com um cache de conversas."),
            0.0,
            1024.0,
        ),
        integer(
            "conversation_cache_disk_mib",
            ("Parked conversations on disk (MiB)", "Disk for parked conversations the RAM cannot hold, instead of dropping them (0 = off)."),
            ("Conversas estacionadas em disco (MiB)", "Disco para as conversas estacionadas que não cabem na RAM, em vez de descartá-las (0 = desligado)."),
            0.0,
            16_777_216.0,
        ),
        select(
            "conversation_cache_eviction",
            ("Which parked conversation leaves first", "Under pressure: the oldest (lru) or the one whose reuse saves the least per MiB (value)."),
            ("Qual conversa estacionada sai primeiro", "Sob pressão: a mais antiga (lru) ou a que economiza menos por MiB ao voltar (value)."),
            &["default", "lru", "value"],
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
        integer(
            "stall_seconds",
            ("Engine silence limit (s)", "Restart the engine when a request shows no progress for this long (Basalt's default: 60; 0 = never)."),
            ("Limite de silêncio do motor (s)", "Reinicia o motor quando um pedido fica sem progresso por esse tempo (padrão do Basalt: 60; 0 = nunca)."),
            0.0,
            86_400.0,
        ),
        integer(
            "idle_sleep",
            ("Idle sleep (s)", "After this long idle, free the VRAM and keep the model in RAM; the next request wakes it in seconds (Linux)."),
            ("Dormir ocioso (s)", "Depois desse tempo ocioso, libera a VRAM e mantém o modelo na RAM; o próximo pedido o acorda em segundos (Linux)."),
            0.0,
            604_800.0,
        ),
        select(
            "script_filter",
            ("Script filter", "Suppress words leaking in another script (CJK, Cyrillic and others): auto, or ban-cjk."),
            ("Filtro de escrita", "Suprime palavras que vazam em outra escrita (CJK, cirílico e outras): auto, ou ban-cjk."),
            &["default", "off", "auto", "ban-cjk"],
        ),
        boolean(
            "no_grammar",
            ("No grammar", "Do not hold tool calls and JSON answers to their schema inside the engine."),
            ("Sem gramática", "Não prende as chamadas de ferramenta e as respostas JSON ao seu esquema dentro do motor."),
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
