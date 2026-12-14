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
    let mut n_tokens_max: Option<u64> = None;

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

        snap.reported_decode_tps = doc
            .sum("llamacpp:predicted_tokens_seconds")
            .filter(|&v| v > 0.0);
        snap.reported_prefill_tps = doc
            .sum("llamacpp:prompt_tokens_seconds")
            .filter(|&v| v > 0.0);

        if let (Some(gen_tot), Some(gen_sec)) = (
            snap.generation_tokens_total,
            doc.sum("llamacpp:tokens_predicted_seconds_total"),
        ) {
            if gen_tot > 0.0 && gen_sec > 0.0 {
                snap.median_decode_tps = Some(gen_tot / gen_sec);
            }
        }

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
        if let Some(max_t) = doc.sum("llamacpp:n_tokens_max") {
            if max_t > 0.0 {
                n_tokens_max = Some(max_t as u64);
            }
        }

        // Prefix cache: prompt_tokens_total excludes cached tokens in llama.cpp
        if let Some(cached) = doc.sum("llamacpp:prompt_tokens_cached_total") {
            let uncached = snap.prompt_tokens_total.unwrap_or(0.0).max(0.0);
            let total_prompt = cached.max(0.0) + uncached;
            snap.prefix_cache_pct = Some(if total_prompt > 0.0 {
                ((cached / total_prompt) * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            });
            snap.prefix_cache_hits = Some(cached.max(0.0) as u64);
        }

        // Speculative / MTP decoding
        let drafts = doc.sum("llamacpp:spec_decode_num_drafts_total");
        let draft_tok = doc.sum("llamacpp:spec_decode_num_draft_tokens_total");
        let acc_tok = doc.sum("llamacpp:spec_decode_num_accepted_tokens_total");
        if drafts.is_some() || draft_tok.is_some() {
            let positions = doc.distinct_label_values(
                "llamacpp:spec_decode_num_accepted_tokens_per_pos_total",
                "position",
            );
            if !positions.is_empty() {
                snap.spec_label = format!("Spec K={}", positions.len());
            }
            let d_tok = draft_tok.unwrap_or(0.0);
            let a_tok = acc_tok.unwrap_or(0.0);
            let d_cnt = drafts.unwrap_or(0.0);
            snap.spec_accept_pct = Some(if d_tok > 0.0 {
                (100.0 * a_tok / d_tok).clamp(0.0, 100.0)
            } else {
                0.0
            });
            snap.spec_tok_per_step = Some(if d_cnt > 0.0 { 1.0 + (a_tok / d_cnt) } else { 0.0 });
        }
    }

    if let Some(arr) = slots_data.and_then(Value::as_array) {
        let total_slots = arr.len();
        let mut busy_slots: u64 = 0;
        let mut active_kv_tokens: u64 = 0;
        let mut total_ctx_capacity: u64 = 0;

        for slot in arr {
            let Some(obj) = slot.as_object() else {
                continue;
            };
            let slot_ctx = obj.get("n_ctx").and_then(Value::as_u64);
            if let Some(c) = slot_ctx {
                total_ctx_capacity += c;
                if snap.max_context_tokens.is_none() {
                    snap.max_context_tokens = Some(c);
                }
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
                let prompt_total = obj.get("n_prompt_tokens").and_then(Value::as_u64);
                let prompt_proc = obj
                    .get("n_prompt_tokens_processed")
                    .and_then(Value::as_u64)
                    .or_else(|| obj.get("n_past").and_then(Value::as_u64))
                    .unwrap_or(0);
                let in_prefill = match prompt_total {
                    Some(pt) if pt > 0 && prompt_proc < pt => true,
                    _ => gen_n == 0,
                };
                active_kv_tokens += prompt_proc + gen_n;

                let sid = match obj.get("id") {
                    Some(Value::Number(n)) => format!("slot-{n}"),
                    Some(Value::String(s)) => format!("slot-{s}"),
                    _ => "slot-?".to_string(),
                };
                snap.active_requests.push(ActiveRequest {
                    request_id: sid,
                    phase: if in_prefill { "prefill" } else { "decode" }.to_string(),
                    prompt_tokens: prompt_proc,
                    generated_tokens: gen_n,
                    age_ms: None,
                });
            }
        }

        if snap.running_requests == 0 && busy_slots > 0 {
            snap.running_requests = busy_slots;
        }
        if snap.kv_cache_pct.is_none() && total_ctx_capacity > 0 {
            if active_kv_tokens > 0 {
                snap.kv_cache_pct = Some(
                    ((active_kv_tokens as f64 / total_ctx_capacity as f64) * 100.0).clamp(0.0, 100.0),
                );
                if snap.kv_cache_detail.is_empty() {
                    snap.kv_cache_detail = format!("({} tok)", fmt_commas(active_kv_tokens));
                }
            } else if let Some(max_t) = n_tokens_max {
                let denom = snap.max_context_tokens.unwrap_or(total_ctx_capacity).max(1);
                snap.kv_cache_pct = Some(((max_t as f64 / denom as f64) * 100.0).clamp(0.0, 100.0));
                if snap.kv_cache_detail.is_empty() {
                    snap.kv_cache_detail = format!("(peak {} tok)", fmt_commas(max_t));
                }
            }
        }
        if total_slots > 0 && snap.kv_cache_detail.is_empty() {
            snap.kv_cache_detail = format!("({busy_slots}/{total_slots} slots)");
        }
    }

    snap
}
