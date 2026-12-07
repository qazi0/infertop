//! Hugging Face Text Generation Inference (TGI) Prometheus `/metrics` parser.

use crate::models::ServerSnapshot;
use crate::prometheus::parse_prometheus;

pub fn parse_tgi_metrics(text: &str, url: &str) -> ServerSnapshot {
    let doc = parse_prometheus(text);
    let mut snap = ServerSnapshot::new("tgi", url);

    if let Some(m) = doc
        .first_label("model_id", None)
        .or_else(|| doc.first_label("model_name", None))
    {
        snap.model = m;
    }

    snap.running_requests = doc.sum("tgi_batch_current_size").unwrap_or(0.0).max(0.0) as u64;
    snap.waiting_requests = doc.sum("tgi_queue_size").unwrap_or(0.0).max(0.0) as u64;

    snap.generation_tokens_total = doc.sum("tgi_request_generated_tokens_sum");
    snap.prompt_tokens_total = doc.sum("tgi_request_input_length_sum");
    snap.total_gen_tokens = snap.generation_tokens_total.map(|v| v.max(0.0) as u64);

    if let (Some(dur_sum), Some(dur_cnt)) = (
        doc.sum("tgi_request_mean_time_per_token_duration_sum"),
        doc.sum("tgi_request_mean_time_per_token_duration_count"),
    ) {
        if dur_cnt > 0.0 && dur_sum > 0.0 {
            snap.median_decode_tps = Some(dur_cnt / dur_sum);
        }
    }

    if let Some(max_tok) = doc.sum("tgi_batch_current_max_tokens") {
        if max_tok > 0.0 {
            snap.max_context_tokens = Some(max_tok as u64);
        }
    }

    snap
}
