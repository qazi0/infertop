//! Ollama `/api/ps` JSON parser.

use serde_json::Value;

use crate::models::ServerSnapshot;

pub fn parse_ollama_ps(data: &Value, url: &str) -> ServerSnapshot {
    let mut snap = ServerSnapshot::new("ollama", url);

    let Some(models) = data.get("models").and_then(Value::as_array) else {
        snap.model = "no model loaded".to_string();
        snap.notice = Some("Ollama idle (run a model to inspect VRAM & context)".to_string());
        return snap;
    };

    let Some(first) = models.first().and_then(Value::as_object) else {
        snap.model = "no model loaded".to_string();
        snap.notice = Some("Ollama idle (run a model to inspect VRAM & context)".to_string());
        return snap;
    };

    if let Some(name) = first
        .get("name")
        .and_then(Value::as_str)
        .or_else(|| first.get("model").and_then(Value::as_str))
    {
        snap.model = name.to_string();
    }

    let size = first.get("size").and_then(Value::as_u64).unwrap_or(0);
    let vram = first.get("size_vram").and_then(Value::as_u64).unwrap_or(0);
    if size > 0 {
        snap.memory_used_bytes = Some(vram);
        snap.memory_limit_bytes = Some(size);
    }

    let mut extra = Vec::new();
    if let Some(details) = first.get("details").and_then(Value::as_object) {
        if let Some(q) = details.get("quantization_level").and_then(Value::as_str) {
            if !q.is_empty() {
                extra.push(q.to_string());
            }
        }
    }
    if size > 0 {
        let gpu_pct = ((vram as f64 / size as f64) * 100.0).round().clamp(0.0, 100.0) as u64;
        extra.push(format!("{gpu_pct}% GPU"));
    }
    if models.len() > 1 {
        extra.push(format!("+{} more", models.len() - 1));
    }
    snap.subtitle_extra = extra.join(" | ");

    snap.max_context_tokens = first.get("context_length").and_then(Value::as_u64);
    snap.notice = Some("Ollama loaded (no live tok/s HTTP endpoint exposed)".to_string());
    snap
}
