//! SGLang Prometheus `/metrics` parser.

use crate::models::ServerSnapshot;
use crate::prometheus::parse_prometheus;

pub fn parse_sglang_metrics(text: &str, url: &str) -> ServerSnapshot {
    let doc = parse_prometheus(text);
    let mut snap = ServerSnapshot::new("sglang", url);

    if let Some(m) = doc.first_label("model_name", None) {
        snap.model = m;
    }

    snap.running_requests = doc.sum("sglang:num_running_reqs").unwrap_or(0.0).max(0.0) as u64;
    snap.waiting_requests = doc.sum("sglang:num_queue_reqs").unwrap_or(0.0).max(0.0) as u64;

    // SGLang's `generation_tokens_total` only increments on request completion;
    // `realtime_tokens_total{mode="decode"|"prefill_compute"}` updates live every step.
    let mut rt_decode: Option<f64> = None;
    let mut rt_prefill: Option<f64> = None;
    for s in &doc.samples {
        if s.name == "sglang:realtime_tokens_total" {
            for (k, v) in &s.labels {
                if k == "mode" && v == "decode" {
                    *rt_decode.get_or_insert(0.0) += s.value;
                } else if k == "mode" && v == "prefill_compute" {
                    *rt_prefill.get_or_insert(0.0) += s.value;
                }
            }
        }
    }

    snap.generation_tokens_total = rt_decode.or_else(|| doc.sum("sglang:generation_tokens_total"));
    snap.prompt_tokens_total = rt_prefill.or_else(|| doc.sum("sglang:prompt_tokens_total"));
    snap.total_gen_tokens = snap.generation_tokens_total.map(|v| v.max(0.0) as u64);
    snap.reported_decode_tps = doc.sum("sglang:gen_throughput");

    snap.kv_cache_pct = doc.sum("sglang:token_usage").map(|v| (v * 100.0).clamp(0.0, 100.0));
    snap.prefix_cache_pct = doc.sum("sglang:cache_hit_rate").map(|v| (v * 100.0).clamp(0.0, 100.0));
    snap.spec_accept_pct = doc.sum("sglang:spec_accept_rate").map(|v| (v * 100.0).clamp(0.0, 100.0));
    snap.spec_tok_per_step = doc.sum("sglang:spec_accept_length");

    snap
}
