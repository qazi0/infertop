//! Backend auto-detection, parallel port discovery, and polling.

pub mod infernix;
pub mod llamacpp;
pub mod ollama;
pub mod sglang;
pub mod splash;
pub mod tessera;
pub mod tgi;
pub mod trtllm;
pub mod vllm;

use std::collections::HashSet;
use std::thread;
use std::time::Duration;

use serde_json::Value;

use crate::http;
use crate::models::ServerSnapshot;

pub const DEFAULT_PORTS: &[u16] = &[8000, 8123, 18000, 8080, 30000, 11434, 1234, 8002];

pub fn backend_display_name(backend: &str) -> &str {
    match backend {
        "vllm" => "vLLM",
        "splash" => "Splash",
        "infernix" => "Infernix",
        "llamacpp" => "llama.cpp",
        "sglang" => "SGLang",
        "tessera" => "Tessera",
        "ollama" => "Ollama",
        "trtllm" => "TensorRT-LLM",
        "tgi" => "HF TGI",
        "lmstudio" => "LM Studio",
        "openai" => "OpenAI API",
        other => other,
    }
}

pub fn normalize_url(raw: &str) -> String {
    let mut s = raw.trim().trim_end_matches('/');
    if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
        return format!("http://127.0.0.1:{s}");
    }
    if let Some(stripped) = s.strip_suffix("/v1") {
        s = stripped.trim_end_matches('/');
    }
    if !s.contains("://") {
        return format!("http://{s}");
    }
    s.to_string()
}

fn has_metric_prefix(text: &str, prefix: &str) -> bool {
    text.lines().any(|line| {
        let trimmed = line.trim_start();
        !trimmed.is_empty() && !trimmed.starts_with('#') && trimmed.starts_with(prefix)
    })
}

fn extract_context_len(obj: &serde_json::Map<String, Value>) -> Option<u64> {
    obj.get("max_model_len")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .or_else(|| {
            obj.get("context_length")
                .and_then(Value::as_u64)
                .filter(|&n| n > 0)
        })
}

fn format_slots_subtitle(obj: &serde_json::Map<String, Value>) -> Option<String> {
    obj.get("slots")
        .and_then(Value::as_u64)
        .filter(|&s| s > 0)
        .map(|s| {
            let unit = if s == 1 { "slot" } else { "slots" };
            format!("{s} {unit}")
        })
}

pub fn detect_metrics_backend(text: &str) -> Option<&'static str> {
    // Check Tessera before vLLM because Tessera exports vllm:kv_* compatibility gauges;
    // anchor prefixes to non-comment metric names so label values never hijack detection.
    if has_metric_prefix(text, "tessera:") {
        Some("tessera")
    } else if has_metric_prefix(text, "vllm:") {
        Some("vllm")
    } else if has_metric_prefix(text, "sglang:") {
        Some("sglang")
    } else if has_metric_prefix(text, "infernix_") {
        Some("infernix")
    } else if has_metric_prefix(text, "llamacpp:") {
        Some("llamacpp")
    } else if has_metric_prefix(text, "nv_trt_llm_") || has_metric_prefix(text, "trtllm_") {
        Some("trtllm")
    } else if has_metric_prefix(text, "tgi_") {
        Some("tgi")
    } else {
        None
    }
}

fn is_splash_payload(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    obj.contains_key("memory_actual")
        || obj.contains_key("memory_governor")
        || obj.contains_key("active_requests")
        || obj.contains_key("memory_plan")
}

fn is_llamacpp_slots(val: &Value) -> bool {
    let Some(arr) = val.as_array() else {
        return false;
    };
    let Some(first) = arr.first().and_then(Value::as_object) else {
        return false;
    };
    first.contains_key("id") || first.contains_key("n_ctx") || first.contains_key("is_processing")
}

pub fn parse_openai_models(val: &Value, url: &str) -> Option<ServerSnapshot> {
    let first = val.get("data")?.as_array()?.first()?.as_object()?;
    let id = first.get("id").and_then(Value::as_str)?;
    let owned_by = first
        .get("owned_by")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();

    let (backend, hint) = match owned_by.as_str() {
        "sglang" => (
            "sglang",
            "Start SGLang with --enable-metrics for live tok/s & KV stats",
        ),
        "vllm" => (
            "vllm",
            "Online via /v1/models (/metrics not exposed on this endpoint)",
        ),
        "tessera" => (
            "tessera",
            "Online via /v1/models (/metrics not exposed on this endpoint)",
        ),
        "llamacpp" | "llama.cpp" => (
            "llamacpp",
            "Start llama-server with --metrics --slots for live stats",
        ),
        "organization_owner" | "lmstudio" => (
            "lmstudio",
            "LM Studio online (no /metrics endpoint exposed)",
        ),
        _ => (
            "openai",
            "OpenAI-compatible server online (no /metrics endpoint exposed)",
        ),
    };

    let mut snap = ServerSnapshot::new(backend, url);
    snap.model = id.to_string();
    snap.max_context_tokens = extract_context_len(first);
    if backend == "tessera" {
        if let Some(sub) = format_slots_subtitle(first) {
            snap.subtitle_extra = sub;
        }
    }
    snap.notice = Some(hint.to_string());
    Some(snap)
}

pub fn poll_server(
    url: &str,
    backend_hint: Option<&str>,
    timeout: Duration,
    bearer: Option<&str>,
) -> ServerSnapshot {
    let base = normalize_url(url);

    match backend_hint {
        Some("vllm") => {
            return match http::get_text(&format!("{base}/metrics"), timeout, bearer) {
                Some(t) => vllm::parse_vllm_metrics(&t, &base),
                None => ServerSnapshot::with_error("vllm", &base, "unreachable"),
            };
        }
        Some("sglang") => {
            return match http::get_text(&format!("{base}/metrics"), timeout, bearer) {
                Some(t) => sglang::parse_sglang_metrics(&t, &base),
                None => ServerSnapshot::with_error("sglang", &base, "unreachable"),
            };
        }
        Some("tessera") => {
            return match http::get_text(&format!("{base}/metrics"), timeout, bearer) {
                Some(t) => tessera::parse_tessera_metrics(&t, &base),
                None => ServerSnapshot::with_error("tessera", &base, "unreachable"),
            };
        }
        Some("splash") => {
            return match http::get_json(&format!("{base}/status"), timeout, bearer) {
                Some(v) if v.is_object() => splash::parse_splash_status(&v, &base),
                _ => ServerSnapshot::with_error("splash", &base, "unreachable"),
            };
        }
        Some("infernix") => {
            return match http::get_text(&format!("{base}/metrics"), timeout, bearer) {
                Some(t) => infernix::parse_infernix_metrics(&t, &base),
                None => ServerSnapshot::with_error("infernix", &base, "unreachable"),
            };
        }
        Some("llamacpp") => {
            let metrics = http::get_text(&format!("{base}/metrics"), timeout, bearer);
            let slots =
                http::get_json(&format!("{base}/slots"), timeout.min(Duration::from_secs(1)), bearer);
            if metrics.is_none() && slots.as_ref().and_then(Value::as_array).is_none() {
                return ServerSnapshot::with_error("llamacpp", &base, "unreachable");
            }
            return llamacpp::parse_llamacpp(metrics.as_deref(), slots.as_ref(), &base);
        }
        Some("trtllm") => {
            return match http::get_text(&format!("{base}/metrics"), timeout, bearer) {
                Some(t) => trtllm::parse_trtllm_metrics(&t, &base),
                None => ServerSnapshot::with_error("trtllm", &base, "unreachable"),
            };
        }
        Some("tgi") => {
            return match http::get_text(&format!("{base}/metrics"), timeout, bearer) {
                Some(t) => tgi::parse_tgi_metrics(&t, &base),
                None => ServerSnapshot::with_error("tgi", &base, "unreachable"),
            };
        }
        Some("ollama") => {
            return match http::get_json(&format!("{base}/api/ps"), timeout, bearer) {
                Some(v) if v.is_object() => ollama::parse_ollama_ps(&v, &base),
                _ => ServerSnapshot::with_error("ollama", &base, "unreachable"),
            };
        }
        _ => {}
    }

    // Auto-detect backend
    if let Some(text) = http::get_text(&format!("{base}/metrics"), timeout, bearer) {
        match detect_metrics_backend(&text) {
            Some("tessera") => return tessera::parse_tessera_metrics(&text, &base),
            Some("vllm") => return vllm::parse_vllm_metrics(&text, &base),
            Some("sglang") => return sglang::parse_sglang_metrics(&text, &base),
            Some("infernix") => return infernix::parse_infernix_metrics(&text, &base),
            Some("trtllm") => return trtllm::parse_trtllm_metrics(&text, &base),
            Some("tgi") => return tgi::parse_tgi_metrics(&text, &base),
            Some("llamacpp") => {
                let slots = http::get_json(
                    &format!("{base}/slots"),
                    timeout.min(Duration::from_millis(800)),
                    bearer,
                );
                return llamacpp::parse_llamacpp(Some(&text), slots.as_ref(), &base);
            }
            _ => {}
        }
    }

    if let Some(status) = http::get_json(&format!("{base}/status"), timeout, bearer) {
        if is_splash_payload(&status) {
            return splash::parse_splash_status(&status, &base);
        }
    }

    if let Some(ps) = http::get_json(&format!("{base}/api/ps"), timeout, bearer) {
        if ps.get("models").and_then(Value::as_array).is_some() {
            return ollama::parse_ollama_ps(&ps, &base);
        }
    }

    if let Some(slots) = http::get_json(&format!("{base}/slots"), timeout, bearer) {
        if is_llamacpp_slots(&slots) {
            return llamacpp::parse_llamacpp(None, Some(&slots), &base);
        }
    }

    if let Some(models) = http::get_json(&format!("{base}/v1/models"), timeout, bearer) {
        if let Some(snap) = parse_openai_models(&models, &base) {
            return snap;
        }
    }

    ServerSnapshot::with_error(
        backend_hint.unwrap_or("unknown"),
        &base,
        "no supported inference endpoint found",
    )
}

/// Static metadata resolved once on startup for backends whose `/metrics` or `/slots`
/// omits model name, device/spec info, or context size.
#[derive(Debug, Default, Clone)]
pub struct StaticMetadata {
    pub model: Option<String>,
    pub subtitle: Option<String>,
    pub max_ctx: Option<u64>,
}

/// One-time static metadata fetch for backends whose `/metrics` omits model/device/context info.
pub fn fetch_static_metadata(
    url: &str,
    backend: &str,
    timeout: Duration,
    bearer: Option<&str>,
) -> StaticMetadata {
    let base = normalize_url(url);
    let mut meta = StaticMetadata::default();

    if backend == "sglang" {
        if let Some(info) = http::get_json(&format!("{base}/get_server_info"), timeout, bearer) {
            let mut parts = Vec::new();
            if let Some(dev) = info.get("device").and_then(Value::as_str) {
                let dev_up = dev.to_ascii_uppercase();
                let tp = info.get("tp_size").and_then(Value::as_u64).unwrap_or(1);
                parts.push(format!("{dev_up} TP={tp}"));
            }
            if let Some(spec) = info.get("speculative_algorithm").and_then(Value::as_str) {
                if !spec.is_empty() && !spec.eq_ignore_ascii_case("none") {
                    parts.push(spec.to_string());
                }
            }
            meta.subtitle = (!parts.is_empty()).then(|| parts.join(" | "));
            meta.max_ctx = info
                .get("context_length")
                .and_then(Value::as_u64)
                .or_else(|| info.get("max_total_tokens").and_then(Value::as_u64));
            meta.model = info
                .get("served_model_name")
                .and_then(Value::as_str)
                .or_else(|| info.get("model_path").and_then(Value::as_str))
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            return meta;
        }
    }

    if matches!(backend, "vllm" | "sglang" | "tessera" | "llamacpp" | "trtllm" | "tgi") {
        if let Some(models) = http::get_json(&format!("{base}/v1/models"), timeout, bearer) {
            let data_first = models
                .get("data")
                .and_then(Value::as_array)
                .and_then(|a| a.first());
            let models_first = models
                .get("models")
                .and_then(Value::as_array)
                .and_then(|a| a.first());

            meta.model = data_first
                .and_then(|m| m.get("id"))
                .and_then(Value::as_str)
                .or_else(|| {
                    models_first
                        .and_then(|m| m.get("name").or_else(|| m.get("model")))
                        .and_then(Value::as_str)
                })
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);

            meta.max_ctx = data_first
                .and_then(Value::as_object)
                .and_then(extract_context_len);

            if backend == "tessera" {
                meta.subtitle = data_first
                    .and_then(Value::as_object)
                    .and_then(format_slots_subtitle);
            }
        }
    }

    meta
}

pub fn discover_servers(ports: &[u16], host: &str, timeout: Duration) -> Vec<ServerSnapshot> {
    let mut seen = HashSet::new();
    let unique: Vec<u16> = ports.iter().copied().filter(|p| seen.insert(*p)).collect();
    if unique.is_empty() {
        return Vec::new();
    }

    let tcp_timeout = timeout.min(Duration::from_millis(200));
    thread::scope(|s| {
        let handles: Vec<_> = unique
            .into_iter()
            .map(|port| {
                s.spawn(move || {
                    if !http::port_open(host, port, tcp_timeout) {
                        return None;
                    }
                    let snap = poll_server(&format!("http://{host}:{port}"), None, timeout, None);
                    if snap.error.is_some() {
                        None
                    } else {
                        Some(snap)
                    }
                })
            })
            .collect();

        handles
            .into_iter()
            .filter_map(|h| h.join().ok().flatten())
            .collect()
    })
}
