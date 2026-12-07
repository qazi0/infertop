//! llama.cpp server `/metrics` and `/slots` parser.

use serde_json::Value;

use crate::models::{ActiveRequest, ServerSnapshot};
use crate::prometheus::parse_prometheus;
use crate::render::fmt_commas;

pub fn parse_llamacpp(
    metrics_text: Option<&str>,
    slots_data: Option<&Value>,
    url: &str,
) -> ServerSnapshot {
    let mut snap = ServerSnapshot::new("llamacpp", url);

    if let Some(text) = metrics_text {
        let doc = parse_prometheus(text);
        if let Some(m) = doc
            .first_label("model", None)
            .or_else(|| doc.first_label("model_name", None))
        {
            snap.model = m;
        }

        snap.generation_tokens_total = doc.sum("llamacpp:tokens_predicted_total");
        snap.prompt_tokens_total = doc.sum("llamacpp:prompt_tokens_total");
        snap.total_gen_tokens = snap.generation_tokens_total.map(|v| v.max(0.0) as u64);
        snap.reported_decode_tps = doc.sum("llamacpp:predicted_tokens_seconds");
        snap.reported_prefill_tps = doc.sum("llamacpp:prompt_tokens_seconds");

        if let Some(p) = doc.sum("llamacpp:requests_processing") {
            snap.running_requests = p.max(0.0) as u64;
        }
        if let Some(d) = doc.sum("llamacpp:requests_deferred") {
            snap.waiting_requests = d.max(0.0) as u64;
        }
        if let Some(r) = doc.sum("llamacpp:kv_cache_usage_ratio") {
            snap.kv_cache_pct = Some((r * 100.0).clamp(0.0, 100.0));
        }
        if let Some(toks) = doc.sum("llamacpp:kv_cache_tokens") {
            if toks > 0.0 {
                snap.kv_cache_detail = format!("({} tok)", fmt_commas(toks as u64));
            }
        }
    }

    if let Some(arr) = slots_data.and_then(Value::as_array) {
        let total_slots = arr.len();
        let mut busy_slots: u64 = 0;

        for slot in arr {
            let Some(obj) = slot.as_object() else {
                continue;
            };
            if snap.max_context_tokens.is_none() {
                snap.max_context_tokens = obj.get("n_ctx").and_then(Value::as_u64);
            }
            if snap.model == "unknown" {
                if let Some(m) = obj.get("model").and_then(Value::as_str) {
                    snap.model = m.to_string();
                }
            }

            let is_proc = obj
                .get("is_processing")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                || obj.get("state").and_then(Value::as_u64).unwrap_or(0) > 0;
            if is_proc {
                busy_slots += 1;
                let gen_n = obj
                    .get("next_token")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .and_then(|v| v.get("n_decoded"))
                    .and_then(Value::as_u64)
                    .or_else(|| obj.get("n_decoded").and_then(Value::as_u64))
                    .unwrap_or(0);
                let prompt_n = obj
                    .get("n_prompt_tokens_processed")
                    .and_then(Value::as_u64)
                    .or_else(|| obj.get("n_past").and_then(Value::as_u64))
                    .unwrap_or(0);
                let sid = match obj.get("id") {
                    Some(Value::Number(n)) => format!("slot-{n}"),
                    Some(Value::String(s)) => format!("slot-{s}"),
                    _ => "slot-?".to_string(),
                };
                snap.active_requests.push(ActiveRequest {
                    request_id: sid,
                    phase: if gen_n > 0 { "decode" } else { "prefill" }.to_string(),
                    prompt_tokens: prompt_n,
                    generated_tokens: gen_n,
                    age_ms: None,
                });
            }
        }

        if snap.running_requests == 0 && busy_slots > 0 {
            snap.running_requests = busy_slots;
        }
        if total_slots > 0 && snap.kv_cache_detail.is_empty() {
            snap.kv_cache_detail = format!("({busy_slots}/{total_slots} slots)");
        }
    }

    snap
}
