//! The experimental micro-turn route, served through the plugin's loopback bridge.
//!
//! Basalt's raw `/v1/completions` endpoint does not return logprobs. Always use
//! Chat Completions (wrapping a raw `prompt` as a user message when needed),
//! with thinking disabled and the first position's 20 alternatives recorded.

use crate::http;
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::io::Read;
use std::time::{Duration, Instant};

const TURN_TIMEOUT: Duration = Duration::from_secs(9);
const DEFAULT_MAX_TOKENS: u64 = 16;
const MAX_MAX_TOKENS: u64 = 256;
const MAX_MESSAGES: usize = 512;

struct Attempt {
    answer: Value,
    prompt_ms: f64,
    decode_ms: f64,
}

fn failure(status: u16, message: impl Into<String>) -> (u16, Value) {
    (status, json!({"error": message.into()}))
}

fn bad_request<T>(message: &str) -> Result<T, (u16, String)> {
    Err((400, message.to_owned()))
}

fn checked_messages(body: &Value) -> Result<Vec<Value>, (u16, String)> {
    let (messages, prompt) = match (body.get("messages"), body.get("prompt")) {
        (Some(_), Some(_)) => return bad_request("send either messages or prompt, not both"),
        (Some(messages), None) => {
            let Some(messages) = messages.as_array() else {
                return bad_request("messages must be an array");
            };
            if messages.is_empty() || messages.len() > MAX_MESSAGES {
                return bad_request("messages must contain 1 to 512 entries");
            }
            (messages.clone(), None)
        }
        (None, Some(prompt)) => {
            let Some(prompt) = prompt.as_str() else {
                return bad_request("prompt must be a string");
            };
            if prompt.is_empty() {
                return bad_request("prompt must not be empty");
            }
            (Vec::new(), Some(prompt))
        }
        (None, None) => return bad_request("messages or prompt is required"),
    };

    let messages = if let Some(prompt) = prompt {
        vec![json!({"role": "user", "content": prompt})]
    } else {
        messages
    };
    let mut checked = Vec::with_capacity(messages.len());
    for message in &messages {
        let Some(role @ ("system" | "user" | "assistant")) = message["role"].as_str() else {
            return bad_request("message role must be system, user or assistant");
        };
        let Some(content) = message["content"].as_str() else {
            return bad_request("message content must be a string");
        };
        checked.push(json!({"role": role, "content": content}));
    }
    Ok(checked)
}

fn checked_request(body: &Value) -> Result<(String, Value), (u16, String)> {
    let Some(model) = body["model"]
        .as_str()
        .filter(|model| !model.trim().is_empty() && model.len() <= 512)
    else {
        return bad_request("model must be a non-empty string of at most 512 bytes");
    };
    let messages = checked_messages(body)?;
    let max_tokens = match body.get("max_tokens") {
        None | Some(Value::Null) => DEFAULT_MAX_TOKENS,
        Some(value) => match value.as_u64() {
            Some(value) if (1..=MAX_MAX_TOKENS).contains(&value) => value,
            _ => return bad_request("max_tokens must be an integer from 1 to 256"),
        },
    };
    let listen_threshold = match body.get("listen_threshold") {
        None | Some(Value::Null) => None,
        Some(value) => match value.as_f64() {
            Some(value) if (0.0..=1.0).contains(&value) => Some(value),
            _ => return bad_request("listen_threshold must be between 0 and 1"),
        },
    };
    let listen_prefix = match body.get("listen_prefix") {
        None | Some(Value::Null) => "<".to_owned(),
        Some(value) => match value.as_str() {
            Some(value) if !value.is_empty() && value.len() <= 32 => value.to_owned(),
            _ => {
                return bad_request("listen_prefix must be a non-empty string of at most 32 bytes")
            }
        },
    };
    let mut request = json!({
        "model": model,
        "messages": messages,
        "stream": false,
        "max_tokens": max_tokens,
        "temperature": 0,
        "logprobs": true,
        "top_logprobs": 20,
        // `reasoning_budget: 0` is Basalt's explicit off switch. These
        // template-level switches also cover protocols that use the standard
        // enable_thinking / reasoning_effort knobs instead.
        "reasoning_budget": 0,
        "enable_thinking": false,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": false},
    });
    if let Some(stop) = body.get("stop") {
        let Some(stop) = stop.as_array() else {
            return bad_request("stop must be an array of strings");
        };
        if stop.len() > 16
            || stop
                .iter()
                .any(|value| value.as_str().is_none_or(|text| text.len() > 256))
        {
            return bad_request("stop must contain at most 16 strings of at most 256 bytes");
        }
        if !stop.is_empty() {
            request["stop"] = Value::Array(stop.clone());
        }
    }
    if let Some(session_id) = body.get("session_id") {
        let Some(session_id) = session_id
            .as_str()
            .filter(|id| !id.is_empty() && id.len() <= 256)
        else {
            return bad_request("session_id must be a non-empty string of at most 256 bytes");
        };
        request["session_id"] = json!(session_id);
    }
    Ok((
        listen_prefix,
        json!({
            "request": request,
            "listen_threshold": listen_threshold,
        }),
    ))
}

fn post_json(
    port: u16,
    path: &str,
    body: &Value,
    deadline: Instant,
) -> Result<Value, (u16, String)> {
    let timeout = deadline.saturating_duration_since(Instant::now());
    if timeout.is_zero() {
        return Err((503, "the engine did not answer in time".into()));
    }
    let payload = body.to_string();
    let mut response = http::request(
        "POST",
        port,
        path,
        &[("content-type", "application/json")],
        Some(payload.as_bytes()),
        timeout,
    )
    .map_err(|_| (503, "the engine did not answer".into()))?;
    let status = response.status;
    let mut bytes = Vec::new();
    response
        .body
        .read_to_end(&mut bytes)
        .map_err(|_| (503, "the engine response was interrupted".into()))?;
    if status != 200 {
        return Err((502, format!("the engine answered HTTP {status}")));
    }
    serde_json::from_slice(&bytes)
        .map_err(|_| (502, "the engine returned an invalid JSON response".into()))
}

fn attempt(port: u16, request: &Value, deadline: Instant) -> Result<Attempt, (u16, String)> {
    let answer = post_json(port, "/v1/chat/completions", request, deadline)?;
    let timings = &answer["timings"];
    let prompt_ms = timings["prompt_ms"].as_f64().unwrap_or(0.0);
    let decode_ms = timings["predicted_ms"]
        .as_f64()
        .or_else(|| timings["decode_ms"].as_f64())
        .unwrap_or(0.0);
    if answer["choices"][0]["message"].is_object()
        && answer["choices"][0]["logprobs"]["content"]
            .as_array()
            .is_some()
    {
        Ok(Attempt {
            answer,
            prompt_ms,
            decode_ms,
        })
    } else {
        Err((502, "the engine did not return text and logprobs".into()))
    }
}

fn first_text(answer: &Value) -> Result<&str, (u16, String)> {
    answer["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| (502, "the engine returned no assistant text".into()))
}

fn top_entries(answer: &Value) -> Result<Vec<(String, f64)>, (u16, String)> {
    let Some(entries) = answer["choices"][0]["logprobs"]["content"][0]["top_logprobs"].as_array()
    else {
        return Err((
            502,
            "the engine returned no top_logprobs at the first position".into(),
        ));
    };
    let mut top = Vec::with_capacity(entries.len());
    for entry in entries {
        let (Some(token), Some(logprob)) = (entry["token"].as_str(), entry["logprob"].as_f64())
        else {
            return Err((
                502,
                "the engine returned an invalid top_logprobs entry".into(),
            ));
        };
        if logprob > 0.0 {
            return Err((
                502,
                "the engine returned an invalid top_logprobs probability".into(),
            ));
        }
        top.push((token.to_owned(), logprob));
    }
    Ok(top)
}

fn listen_probability(top: &[(String, f64)], prefix: &str) -> f64 {
    top.iter()
        .filter(|(token, _)| token.starts_with(prefix))
        .map(|(_, logprob)| logprob.exp())
        .sum()
}

fn banned_ids(
    port: u16,
    top: &[(String, f64)],
    prefix: &str,
    deadline: Instant,
) -> Result<BTreeSet<u64>, (u16, String)> {
    let mut ids = BTreeSet::new();
    for (token, _) in top.iter().filter(|(token, _)| token.starts_with(prefix)) {
        let result = post_json(
            port,
            "/tokenize",
            &json!({"content": token, "parse_special": true}),
            deadline,
        )?;
        let Some(tokens) = result["tokens"].as_array() else {
            return Err((
                502,
                "the engine could not tokenize a listen candidate".into(),
            ));
        };
        for id in tokens.iter().filter_map(Value::as_u64) {
            ids.insert(id);
        }
    }
    if ids.is_empty() {
        return Err((
            502,
            "the engine returned no token ids for listen candidates".into(),
        ));
    }
    Ok(ids)
}

fn usage_number(usage: &Value, key: &str) -> u64 {
    usage[key].as_u64().unwrap_or(0)
}

/// Handle one `POST /pom/route/turn` body and return its HTTP status and JSON answer.
pub fn handle(port: u16, body: &Value) -> (u16, Value) {
    let (prefix, parameters) = match checked_request(body) {
        Ok(request) => request,
        Err((status, message)) => return failure(status, message),
    };
    let mut request = parameters["request"].clone();
    let threshold = parameters["listen_threshold"].as_f64();
    let started = Instant::now();
    let deadline = started + TURN_TIMEOUT;
    let first = match attempt(port, &request, deadline) {
        Ok(attempt) => attempt,
        Err((status, message)) => return failure(status, message),
    };
    let top = match top_entries(&first.answer) {
        Ok(top) => top,
        Err((status, message)) => return failure(status, message),
    };
    let p_listen = listen_probability(&top, &prefix);
    let mut attempts = vec![first];
    let should_retry = threshold.is_some_and(|threshold| {
        first_text(&attempts[0].answer)
            .is_ok_and(|text| text.starts_with(&prefix) && p_listen < threshold)
    });
    if should_retry {
        let ids = match banned_ids(port, &top, &prefix, deadline) {
            Ok(ids) => ids,
            Err((status, message)) => return failure(status, message),
        };
        let mut bias = Map::new();
        for id in ids {
            bias.insert(id.to_string(), json!(-100));
        }
        request["logit_bias"] = Value::Object(bias);
        match attempt(port, &request, deadline) {
            Ok(attempt) => attempts.push(attempt),
            Err((status, message)) => return failure(status, message),
        }
    }
    let final_attempt = attempts.last().expect("at least one generation attempt");
    let text = match first_text(&final_attempt.answer) {
        Ok(text) => text.to_owned(),
        Err((status, message)) => return failure(status, message),
    };
    let listen = text.starts_with(&prefix);
    let (prompt_tokens, cached_tokens, completion_tokens, prompt_ms, decode_ms) =
        attempts.iter().fold(
            (0, 0, 0, 0.0, 0.0),
            |(prompt, cached, completion, prompt_time, decode_time), attempt| {
                let usage = &attempt.answer["usage"];
                (
                    prompt + usage_number(usage, "prompt_tokens"),
                    cached
                        + usage["prompt_tokens_details"]["cached_tokens"]
                            .as_u64()
                            .unwrap_or(0),
                    completion + usage_number(usage, "completion_tokens"),
                    prompt_time + attempt.prompt_ms,
                    decode_time + attempt.decode_ms,
                )
            },
        );
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;
    let top: Vec<Value> = top
        .into_iter()
        .map(|(token, logprob)| json!({"token": token, "logprob": logprob}))
        .collect();
    (
        200,
        json!({
            "text": text,
            "listen": listen,
            "p_listen": p_listen,
            "attempts": attempts.len(),
            "top": top,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "timings": {
                "total_ms": total_ms,
                "prompt_ms": prompt_ms,
                "decode_ms": decode_ms,
            },
            "x_pom": {"usage": {
                "tokens": prompt_tokens + completion_tokens,
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
            }},
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http;
    use std::io::Write;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    type SeenRequests = Arc<Mutex<Vec<(String, Value)>>>;

    fn chat_answer(text: &str, first: Vec<(&str, f64)>, prompt: u64, completion: u64) -> Value {
        json!({
            "choices": [{
                "message": {"role": "assistant", "content": text},
                "logprobs": {"content": [{
                    "token": first.first().map_or("x", |entry| entry.0),
                    "logprob": first.first().map_or(0.0, |entry| entry.1),
                    "top_logprobs": first.iter().map(|(token, logprob)| json!({"token": token, "logprob": logprob})).collect::<Vec<_>>(),
                }]},
            }],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "prompt_tokens_details": {"cached_tokens": prompt.saturating_sub(3)},
            },
            "timings": {"prompt_ms": 2.0, "predicted_ms": 3.0},
        })
    }

    fn fake_engine() -> (u16, SeenRequests, thread::JoinHandle<()>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&seen);
        let worker = thread::spawn(move || {
            for _ in 0..4 {
                let (stream, _) = listener.accept().unwrap();
                let request = http::read_request(&stream).unwrap();
                let body: Value = serde_json::from_slice(&request.body).unwrap();
                recorded
                    .lock()
                    .unwrap()
                    .push((request.path.clone(), body.clone()));
                let answer = match request.path.as_str() {
                    "/v1/chat/completions" if body.get("logit_bias").is_none() => chat_answer(
                        "<listen>",
                        vec![("<", -1.0), (" <", -0.1), ("<wait>", -3.0)],
                        8,
                        1,
                    ),
                    "/tokenize" if body["content"] == "<" => json!({"tokens": [32001]}),
                    "/tokenize" if body["content"] == "<wait>" => json!({"tokens": [32002, 32003]}),
                    "/v1/chat/completions" => chat_answer("Go now.", vec![("Go", -0.1)], 8, 1),
                    _ => panic!("unexpected engine request: {}", request.path),
                };
                let mut stream = &stream;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    answer.to_string().len(),
                    answer
                )
                .unwrap();
            }
        });
        (port, seen, worker)
    }

    #[test]
    fn a_low_listen_probability_bans_matching_token_ids_and_retries() {
        let (port, seen, worker) = fake_engine();
        let (status, answer) = handle(
            port,
            &json!({
                "model": "basalt/test",
                "messages": [{"role": "user", "content": "go?"}],
                "max_tokens": 16,
                "stop": ["!"],
                "temperature": 0,
                "session_id": "jarvis-fixed",
                "listen_threshold": 0.5,
                "listen_prefix": "<",
            }),
        );
        worker.join().unwrap();
        assert_eq!(status, 200);
        assert_eq!(answer["text"], "Go now.");
        assert_eq!(answer["listen"], false);
        assert_eq!(answer["attempts"], 2);
        let expected = (-1.0_f64).exp() + (-3.0_f64).exp();
        assert!((answer["p_listen"].as_f64().unwrap() - expected).abs() < 1e-12);
        assert_eq!(answer["top"][0], json!({"token": "<", "logprob": -1.0}));
        assert_eq!(answer["prompt_tokens"], 16);
        assert_eq!(answer["cached_tokens"], 10);
        assert_eq!(answer["completion_tokens"], 2);
        assert_eq!(answer["x_pom"]["usage"]["tokens"], 18);
        let seen = seen.lock().unwrap();
        let chats: Vec<_> = seen
            .iter()
            .filter(|(path, _)| path == "/v1/chat/completions")
            .collect();
        assert_eq!(chats.len(), 2);
        for (_, body) in &chats {
            assert_eq!(body["model"], "basalt/test");
            assert_eq!(body["session_id"], "jarvis-fixed");
            assert_eq!(body["temperature"], 0);
            assert_eq!(body["logprobs"], true);
            assert_eq!(body["top_logprobs"], 20);
            assert_eq!(body["reasoning_budget"], 0);
            assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        }
        assert_eq!(chats[0].1["stop"], json!(["!"]));
        assert_eq!(chats[1].1["logit_bias"]["32001"], -100);
        assert_eq!(chats[1].1["logit_bias"]["32002"], -100);
        assert_eq!(chats[1].1["logit_bias"]["32003"], -100);
        let tokenizations: Vec<_> = seen
            .iter()
            .filter(|(path, _)| path == "/tokenize")
            .collect();
        assert_eq!(tokenizations.len(), 2);
        assert!(tokenizations
            .iter()
            .all(|(_, body)| body["parse_special"] == true));
        assert!(tokenizations
            .iter()
            .all(|(_, body)| body["content"] != " <"));
    }

    #[test]
    fn no_threshold_never_retries_and_raw_prompt_becomes_chat_content() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let worker = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let request = http::read_request(&stream).unwrap();
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            assert_eq!(request.path, "/v1/chat/completions");
            assert_eq!(
                body["messages"],
                json!([{"role": "user", "content": "raw"}])
            );
            assert!(body.get("session_id").is_none());
            let answer = chat_answer("<listen>", vec![("<listen>", -0.1)], 4, 1);
            let mut stream = &stream;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                answer.to_string().len(),
                answer
            )
            .unwrap();
        });
        let (status, answer) = handle(
            port,
            &json!({"model": "m", "prompt": "raw", "listen_prefix": "<"}),
        );
        worker.join().unwrap();
        assert_eq!(status, 200);
        assert_eq!(answer["attempts"], 1);
        assert_eq!(answer["listen"], true);
    }

    #[test]
    fn invalid_route_inputs_are_rejected_before_the_engine_is_called() {
        for body in [
            json!({"model": "m"}),
            json!({"model": "m", "prompt": "x", "messages": []}),
            json!({"model": "m", "prompt": "x", "listen_threshold": 1.1}),
            json!({"model": "m", "prompt": "x", "messages": [{"role": "tool", "content": "x"}]}),
        ] {
            let (status, answer) = handle(1, &body);
            assert_eq!(status, 400);
            assert!(answer["error"].is_string());
        }
    }
}
