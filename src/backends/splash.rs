//! Splash `/status` JSON parser (schema_version 8).

use serde_json::Value;

use crate::models::{ActiveRequest, ServerSnapshot};

fn batch_tps(batch: Option<&Value>) -> Option<f64> {
    let b = batch?.as_object()?;
    if !b.get("valid").and_then(Value::as_bool).unwrap_or(false) {
        return None;
    }
    let tps = b.get("tokens_per_second").and_then(Value::as_f64)?;
    if tps > 0.0 {
        Some(tps)
    } else {
        None
    }
}

pub fn parse_splash_status(data: &Value, url: &str) -> ServerSnapshot {
    let mut snap = ServerSnapshot::new("splash", url);

    let inst = data.get("instance");
    let mem_plan = data.get("memory_plan");

    if let Some(model) = inst
        .and_then(|v| v.get("model"))
        .and_then(Value::as_str)
        .or_else(|| {
            mem_plan
                .and_then(|v| v.get("model"))
                .and_then(|v| v.get("model_name"))
                .and_then(Value::as_str)
        })
    {
        snap.model = model.to_string();
    }

    if let Some(dev) = mem_plan
        .and_then(|v| v.get("device"))
        .and_then(|v| v.get("device_name"))
        .and_then(Value::as_str)
    {
        snap.subtitle_extra = dev.to_string();
    }

    let metrics = data.get("metrics");
    let itl = metrics.and_then(|v| v.get("itl_ms"));
    let itl_p50 = itl.and_then(|v| v.get("p50")).and_then(Value::as_f64).unwrap_or(0.0);
    let itl_p50_tps = if itl_p50 > 0.0 { Some(1000.0 / itl_p50) } else { None };
    snap.itl_samples = itl.and_then(|v| v.get("samples")).and_then(Value::as_u64);
    snap.ttft_p50_ms = metrics
        .and_then(|v| v.get("ttft_ms"))
        .and_then(|v| v.get("p50"))
        .and_then(Value::as_f64);

    if let Some(arr) = data.get("active_requests").and_then(Value::as_array) {
        for item in arr {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let request_id = match obj.get("id") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Number(n)) => n.to_string(),
                _ => "?".to_string(),
            };
            let phase = obj
                .get("phase")
                .and_then(Value::as_str)
                .unwrap_or("running")
                .to_string();
            let prompt_tokens = obj.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
            let generated_tokens = obj.get("generated_tokens").and_then(Value::as_u64).unwrap_or(0);
            let age_ms = obj.get("age_ms").and_then(Value::as_f64);

            snap.active_requests.push(ActiveRequest {
                request_id,
                phase,
                prompt_tokens,
                generated_tokens,
                age_ms,
            });
        }
    }
    snap.running_requests = snap.active_requests.len() as u64;
    snap.waiting_requests = data
        .get("admission")
        .and_then(|v| v.get("waiting"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let cur_decode = batch_tps(metrics.and_then(|v| v.get("current_decode_batch")));
    let avg_decode = metrics
        .and_then(|v| v.get("decode_tokens_per_second"))
        .and_then(Value::as_f64)
        .filter(|&v| v > 0.0);

    if !snap.active_requests.is_empty() {
        snap.reported_decode_tps = cur_decode.or(avg_decode);
    }

    let cur_prefill = batch_tps(metrics.and_then(|v| v.get("current_prefill_batch")));
    let avg_prefill = metrics
        .and_then(|v| v.get("prefill_tokens_per_second"))
        .and_then(Value::as_f64)
        .filter(|&v| v > 0.0);
    snap.reported_prefill_tps = cur_prefill.or(avg_prefill);

    snap.median_decode_tps = avg_decode.or(itl_p50_tps);

    // Cumulative output tokens: prefer decode_output_tokens, then requests.output_tokens.
    // Never use itl_ms.samples (which counts DFlash2 verify steps, not tokens).
    let decode_out = metrics
        .and_then(|v| v.get("decode_output_tokens"))
        .and_then(Value::as_u64);
    snap.generation_tokens_total = decode_out.map(|v| v as f64);
    snap.total_gen_tokens = decode_out.or_else(|| {
        data.get("requests")
            .and_then(|v| v.get("output_tokens"))
            .and_then(Value::as_u64)
    });

    if let Some(rate) = metrics
        .and_then(|v| v.get("draft_acceptance_rate"))
        .and_then(Value::as_f64)
    {
        snap.spec_accept_pct = Some((rate * 100.0).clamp(0.0, 100.0));
    }

    let cache = data.get("cache");
    if let Some(hit) = cache
        .and_then(|v| v.get("token_hit_rate"))
        .and_then(Value::as_f64)
        .or_else(|| cache.and_then(|v| v.get("hit_rate")).and_then(Value::as_f64))
    {
        snap.prefix_cache_pct = Some((hit * 100.0).clamp(0.0, 100.0));
    }
    snap.prefix_cache_hits = cache
        .and_then(|v| v.get("kv_hit_tokens"))
        .and_then(Value::as_u64);

    let mem = data.get("memory_actual");
    snap.memory_used_bytes = mem.and_then(|v| v.get("current_bytes")).and_then(Value::as_u64);
    snap.memory_peak_bytes = mem.and_then(|v| v.get("peak_bytes")).and_then(Value::as_u64);
    snap.memory_limit_bytes = data
        .get("memory_governor")
        .and_then(|v| v.get("limit_bytes"))
        .and_then(Value::as_u64);

    snap.thermal_state = data
        .get("thermal_state")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    snap.memory_pressure = data
        .get("memory_pressure")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    snap.max_context_tokens = data.get("maximum_context_tokens").and_then(Value::as_u64);

    snap
}
