//! vLLM Prometheus `/metrics` parser.

use crate::models::ServerSnapshot;
use crate::prometheus::parse_prometheus;

fn fmt_compact_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", (n as f64) / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.0}K", (n as f64) / 1_000.0)
    } else {
        n.to_string()
    }
}

pub fn parse_vllm_metrics(text: &str, url: &str) -> ServerSnapshot {
    let doc = parse_prometheus(text);
    let mut snap = ServerSnapshot::new("vllm", url);

    if let Some(m) = doc.first_label("model_name", None) {
        snap.model = m;
    }

    snap.running_requests = doc.sum("vllm:num_requests_running").unwrap_or(0.0).max(0.0) as u64;
    snap.waiting_requests = doc.sum("vllm:num_requests_waiting").unwrap_or(0.0).max(0.0) as u64;

    snap.generation_tokens_total = doc.sum("vllm:generation_tokens_total");
    snap.prompt_tokens_total = doc.sum("vllm:prompt_tokens_total");
    snap.total_gen_tokens = snap.generation_tokens_total.map(|v| v.max(0.0) as u64);

    let kv_raw = doc
        .sum("vllm:kv_cache_usage_perc")
        .or_else(|| doc.sum("vllm:gpu_cache_usage_perc"));
    snap.kv_cache_pct = kv_raw.map(|v| (v * 100.0).clamp(0.0, 100.0));

    if let Some(pool_str) = doc.first_label("kv_cache_size_tokens", Some("vllm:cache_config_info")) {
        if let Ok(pool_n) = pool_str.parse::<u64>() {
            snap.kv_cache_detail = format!("({} Pool)", fmt_compact_tokens(pool_n));
        }
    }

    let pc_hits = doc
        .sum("vllm:prefix_cache_hits_total")
        .or_else(|| doc.sum("vllm:gpu_prefix_cache_hits_total"));
    let pc_queries = doc
        .sum("vllm:prefix_cache_queries_total")
        .or_else(|| doc.sum("vllm:gpu_prefix_cache_queries_total"));

    if let (Some(hits), Some(queries)) = (pc_hits, pc_queries) {
        snap.prefix_cache_pct = Some(if queries > 0.0 {
            (100.0 * hits / queries).clamp(0.0, 100.0)
        } else {
            0.0
        });
        snap.prefix_cache_hits = Some(hits.max(0.0) as u64);
    }

    let drafts = doc.sum("vllm:spec_decode_num_drafts_total");
    let draft_tok = doc.sum("vllm:spec_decode_num_draft_tokens_total");
    let acc_tok = doc.sum("vllm:spec_decode_num_accepted_tokens_total");

    if drafts.is_some() || draft_tok.is_some() {
        let positions =
            doc.distinct_label_values("vllm:spec_decode_num_accepted_tokens_per_pos_total", "position");
        if !positions.is_empty() {
            snap.spec_label = format!("MTP={} Accept", positions.len());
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

    snap
}
