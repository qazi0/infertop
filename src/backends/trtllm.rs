//! TensorRT-LLM / Triton Prometheus `/metrics` parser.

use crate::models::ServerSnapshot;
use crate::prometheus::parse_prometheus;

pub fn parse_trtllm_metrics(text: &str, url: &str) -> ServerSnapshot {
    let doc = parse_prometheus(text);
    let mut snap = ServerSnapshot::new("trtllm", url);

    if let Some(m) = doc
        .first_label("model_name", None)
        .or_else(|| doc.first_label("model", None))
    {
        snap.model = m;
    }

    // Running & waiting requests (supports both trtllm-serve and Triton nv_trt_llm_* gauges)
    let mut running = doc.sum("trtllm_num_requests_running").unwrap_or(0.0);
    let mut waiting = doc.sum("trtllm_num_requests_waiting").unwrap_or(0.0);
    let mut kv_frac = doc.sum("trtllm_kv_cache_usage_perc");

    for s in &doc.samples {
        if s.name == "nv_trt_llm_request_metrics" {
            for (k, v) in &s.labels {
                if k == "request_type" && v == "active" {
                    running += s.value;
                } else if k == "request_type" && v == "waiting" {
                    waiting += s.value;
                }
            }
        } else if s.name == "nv_trt_llm_kv_cache_block_metrics" && kv_frac.is_none() {
            for (k, v) in &s.labels {
                if k == "kv_cache_block_type" && v == "fraction" {
                    kv_frac = Some(s.value);
                }
            }
        }
    }

    snap.running_requests = running.max(0.0) as u64;
    snap.waiting_requests = waiting.max(0.0) as u64;
    snap.kv_cache_pct = kv_frac.map(|v| (v * 100.0).clamp(0.0, 100.0));

    snap.generation_tokens_total = doc
        .sum("trtllm_generation_tokens_total")
        .or_else(|| doc.sum("nv_trt_llm_generation_tokens_total"));
    snap.prompt_tokens_total = doc
        .sum("trtllm_prompt_tokens_total")
        .or_else(|| doc.sum("nv_trt_llm_prompt_tokens_total"));
    snap.total_gen_tokens = snap.generation_tokens_total.map(|v| v.max(0.0) as u64);

    snap
}
