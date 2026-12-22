//! SGLang Prometheus `/metrics` parser.

use std::collections::HashSet;

use crate::models::ServerSnapshot;
use crate::prometheus::parse_prometheus;

fn worker_key(labels: &[(String, String)]) -> (String, String, String, String, String) {
    let get = |name: &str| {
        labels
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
            .unwrap_or_default()
    };
    (
        get("dp_rank"),
        get("tp_rank"),
        get("pp_rank"),
        get("moe_ep_rank"),
        get("engine_type"),
    )
}

pub fn parse_sglang_metrics(text: &str, url: &str) -> ServerSnapshot {
    let doc = parse_prometheus(text);
    let mut snap = ServerSnapshot::new("sglang", url);

    if let Some(m) = doc.first_label("model_name", None) {
        snap.model = m;
    }

    snap.running_requests = doc.sum("sglang:num_running_reqs").unwrap_or(0.0).max(0.0) as u64;
    snap.waiting_requests = doc.sum("sglang:num_queue_reqs").unwrap_or(0.0).max(0.0) as u64;

    // SGLang's `generation_tokens_total` only increments on request completion;
    // `realtime_tokens_total{mode="decode"|"prefill_compute"|"prefill_cache"}` updates live every step.
    let mut rt_decode: Option<f64> = None;
    let mut rt_prefill: Option<f64> = None;
    let mut rt_cache_hits: Option<f64> = None;
    let mut device_cache_hits: Option<f64> = None;
    let mut run_batch_secs: Option<f64> = None;
    let mut rt_decode_workers = HashSet::new();
    let mut run_batch_workers = HashSet::new();

    for s in &doc.samples {
        match s.name.as_str() {
            "sglang:realtime_tokens_total" => {
                for (k, v) in &s.labels {
                    if k == "mode" {
                        match v.as_str() {
                            "decode" => {
                                *rt_decode.get_or_insert(0.0) += s.value;
                                rt_decode_workers.insert(worker_key(&s.labels));
                            }
                            "prefill_compute" => *rt_prefill.get_or_insert(0.0) += s.value,
                            "prefill_cache" => *rt_cache_hits.get_or_insert(0.0) += s.value,
                            _ => {}
                        }
                    }
                }
            }
            "sglang:prefill_effective_tokens_total"
                if s.labels
                    .iter()
                    .any(|(k, v)| k == "mode" && (v == "device_hit" || v == "host_hit")) =>
            {
                *device_cache_hits.get_or_insert(0.0) += s.value;
            }
            "sglang:scheduler_stage_seconds_total"
                if s.labels
                    .iter()
                    .any(|(k, v)| k == "category" && v == "run_batch") =>
            {
                *run_batch_secs.get_or_insert(0.0) += s.value;
                run_batch_workers.insert(worker_key(&s.labels));
            }
            _ => {}
        }
    }

    snap.generation_tokens_total = rt_decode.or_else(|| doc.sum("sglang:generation_tokens_total"));
    snap.gen_counter_realtime = rt_decode.is_some();
    snap.prompt_tokens_total = rt_prefill.or_else(|| doc.sum("sglang:prompt_tokens_total"));
    // Only enable run_batch fallback timing when realtime decode tokens and run_batch seconds
    // come from the exact same single worker (prevents multi-DP or completion-counter spikes).
    if rt_decode.is_some()
        && rt_decode_workers.len() == 1
        && run_batch_workers.len() == 1
        && rt_decode_workers == run_batch_workers
    {
        snap.batch_seconds_total = run_batch_secs;
    }
    snap.total_gen_tokens = snap.generation_tokens_total.map(|v| v.max(0.0) as u64);
    snap.reported_decode_tps = doc.sum("sglang:gen_throughput").filter(|&v| v > 0.0);

    // Inter-token latency histogram updates live on every streaming token without run_batch lag
    // or prefill contamination; deltas measure burst decode speed, while lifetime ratio gives idle Avg.
    if let (Some(itl_cnt), Some(itl_sum)) = (
        doc.sum("sglang:inter_token_latency_seconds_count"),
        doc.sum("sglang:inter_token_latency_seconds_sum"),
    ) {
        snap.itl_count_total = Some(itl_cnt);
        snap.itl_seconds_total = Some(itl_sum);
        if itl_cnt > 0.0 && itl_sum > 0.0 {
            snap.median_decode_tps = Some(itl_cnt / itl_sum);
        }
    }

    snap.kv_cache_pct = doc.sum("sglang:token_usage").map(|v| (v * 100.0).clamp(0.0, 100.0));
    snap.prefix_cache_pct = doc.sum("sglang:cache_hit_rate").map(|v| (v * 100.0).clamp(0.0, 100.0));
    snap.prefix_cache_hits = rt_cache_hits
        .or(device_cache_hits)
        .map(|v| v.max(0.0) as u64);
    snap.spec_accept_pct = doc.sum("sglang:spec_accept_rate").map(|v| (v * 100.0).clamp(0.0, 100.0));
    snap.spec_tok_per_step = doc.sum("sglang:spec_accept_length");

    snap
}
