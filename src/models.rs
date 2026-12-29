//! Normalized metrics models and per-server rolling rate tracking.

use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, PartialEq)]
pub struct ActiveRequest {
    pub request_id: String,
    pub phase: String,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub age_ms: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ServerSnapshot {
    pub backend: String,
    pub url: String,
    pub model: String,
    pub subtitle_extra: String,

    pub generation_tokens_total: Option<f64>,
    pub gen_counter_realtime: bool,
    pub prompt_tokens_total: Option<f64>,
    pub batch_seconds_total: Option<f64>,
    pub itl_count_total: Option<f64>,
    pub itl_seconds_total: Option<f64>,
    pub itl_samples: Option<u64>,

    pub reported_decode_tps: Option<f64>,
    pub reported_prefill_tps: Option<f64>,
    pub median_decode_tps: Option<f64>,

    pub running_requests: u64,
    pub waiting_requests: u64,
    pub active_requests: Vec<ActiveRequest>,

    pub kv_cache_pct: Option<f64>,
    pub kv_cache_detail: String,

    pub spec_label: String,
    pub spec_accept_pct: Option<f64>,
    pub spec_tok_per_step: Option<f64>,

    pub prefix_cache_pct: Option<f64>,
    pub prefix_cache_hits: Option<u64>,

    pub memory_used_bytes: Option<u64>,
    pub memory_limit_bytes: Option<u64>,
    pub memory_peak_bytes: Option<u64>,

    pub ttft_p50_ms: Option<f64>,
    pub thermal_state: Option<String>,
    pub memory_pressure: Option<String>,
    pub max_context_tokens: Option<u64>,

    pub total_gen_tokens: Option<u64>,
    pub notice: Option<String>,
    pub error: Option<String>,
}

impl ServerSnapshot {
    pub fn new(backend: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            backend: backend.into(),
            url: url.into(),
            model: "unknown".to_string(),
            subtitle_extra: String::new(),
            generation_tokens_total: None,
            gen_counter_realtime: false,
            prompt_tokens_total: None,
            batch_seconds_total: None,
            itl_count_total: None,
            itl_seconds_total: None,
            itl_samples: None,
            reported_decode_tps: None,
            reported_prefill_tps: None,
            median_decode_tps: None,
            running_requests: 0,
            waiting_requests: 0,
            active_requests: Vec::new(),
            kv_cache_pct: None,
            kv_cache_detail: String::new(),
            spec_label: "Spec Accept".to_string(),
            spec_accept_pct: None,
            spec_tok_per_step: None,
            prefix_cache_pct: None,
            prefix_cache_hits: None,
            memory_used_bytes: None,
            memory_limit_bytes: None,
            memory_peak_bytes: None,
            ttft_p50_ms: None,
            thermal_state: None,
            memory_pressure: None,
            max_context_tokens: None,
            total_gen_tokens: None,
            notice: None,
            error: None,
        }
    }

    pub fn with_error(backend: impl Into<String>, url: impl Into<String>, err: impl Into<String>) -> Self {
        let mut s = Self::new(backend, url);
        s.error = Some(err.into());
        s
    }
}

const MIN_AGE_DELTA_MS: f64 = 150.0;
const EMA_ALPHA: f64 = 0.35;
const MAX_HISTORY: usize = 60;

#[derive(Debug, Clone)]
pub struct TrackerState {
    pub url: String,
    pub backend: Option<String>,
    pub title: Option<String>,
    prev_t: Option<f64>,
    prev_gen_total: Option<f64>,
    prev_gen_realtime: Option<bool>,
    prev_prompt_total: Option<f64>,
    prev_batch_seconds: Option<f64>,
    prev_itl_count: Option<f64>,
    prev_itl_seconds: Option<f64>,
    prev_itl_samples: Option<u64>,
    consecutive_errors: u32,
    pub stale: bool,
    prev_req_state: HashMap<String, (u64, Option<f64>)>,
    pub session_gen_tokens: u64,
    pub live_decode_tps: f64,
    pub smoothed_decode_tps: f64,
    pub live_prefill_tps: f64,
    pub peak_decode_tps: f64,
    pub live_tok_per_step: Option<f64>,
    pub history: VecDeque<f64>,
    pub last_snapshot: Option<ServerSnapshot>,
    pub cached_model: Option<String>,
    pub cached_subtitle: Option<String>,
    pub cached_max_ctx: Option<u64>,
    pub metadata_fetched: bool,
}

impl TrackerState {
    pub fn new(url: impl Into<String>, title: Option<String>) -> Self {
        Self {
            url: url.into(),
            backend: None,
            title,
            prev_t: None,
            prev_gen_total: None,
            prev_gen_realtime: None,
            prev_prompt_total: None,
            prev_batch_seconds: None,
            prev_itl_count: None,
            prev_itl_seconds: None,
            prev_itl_samples: None,
            consecutive_errors: 0,
            stale: false,
            prev_req_state: HashMap::new(),
            session_gen_tokens: 0,
            live_decode_tps: 0.0,
            smoothed_decode_tps: 0.0,
            live_prefill_tps: 0.0,
            peak_decode_tps: 0.0,
            live_tok_per_step: None,
            history: VecDeque::with_capacity(MAX_HISTORY),
            last_snapshot: None,
            cached_model: None,
            cached_subtitle: None,
            cached_max_ctx: None,
            metadata_fetched: false,
        }
    }

    fn push_history(&mut self, val: f64) {
        if self.history.len() == MAX_HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(val);
    }

    pub fn update(&mut self, snap: ServerSnapshot, now: f64) {
        if snap.error.is_some() {
            self.consecutive_errors = self.consecutive_errors.saturating_add(1);
            // Tolerate a single transient HTTP 500/timeout tick without flashing OFFLINE,
            // while marking the displayed snapshot stale so the UI shows a retry indicator.
            if self.consecutive_errors == 1
                && self
                    .last_snapshot
                    .as_ref()
                    .is_some_and(|prev| prev.error.is_none())
            {
                self.stale = true;
                return;
            }
            self.stale = false;
            self.live_decode_tps = 0.0;
            self.smoothed_decode_tps = 0.0;
            self.live_prefill_tps = 0.0;
            self.push_history(0.0);
            let mut snap = snap;
            if snap.model == "unknown" {
                if let Some(ref m) = self.cached_model {
                    snap.model = m.clone();
                }
            }
            if snap.subtitle_extra.is_empty() {
                if let Some(ref sub) = self.cached_subtitle {
                    snap.subtitle_extra = sub.clone();
                }
            }
            if snap.max_context_tokens.is_none() {
                snap.max_context_tokens = self.cached_max_ctx;
            }
            self.last_snapshot = Some(snap);
            return;
        }
        self.consecutive_errors = 0;
        self.stale = false;

        // Keep backend_hint unset on notice-only (/v1/models) snapshots so we auto-upgrade if /metrics appears later
        if snap.notice.is_none() {
            self.backend = Some(snap.backend.clone());
        }
        let dt = self.prev_t.map(|pt| now - pt).unwrap_or(0.0);

        let mut curr_req: HashMap<String, (u64, Option<f64>)> =
            HashMap::with_capacity(snap.active_requests.len());
        let mut req_delta_tok: u64 = 0;
        let mut age_tps_sum: f64 = 0.0;
        let mut used_age_ms = false;
        let mut had_sub_guard_age = false;

        for req in &snap.active_requests {
            curr_req.insert(req.request_id.clone(), (req.generated_tokens, req.age_ms));
            if let Some(&(prev_gen, prev_age)) = self.prev_req_state.get(&req.request_id) {
                if req.generated_tokens > prev_gen {
                    let d_tok = req.generated_tokens - prev_gen;
                    req_delta_tok += d_tok;
                    self.session_gen_tokens += d_tok;
                    if let (Some(age), Some(p_age)) = (req.age_ms, prev_age) {
                        let d_age = age - p_age;
                        if d_age > MIN_AGE_DELTA_MS {
                            age_tps_sum += (d_tok as f64) / (d_age / 1000.0);
                            used_age_ms = true;
                        } else if d_age >= 0.0 {
                            had_sub_guard_age = true;
                        }
                    }
                }
            } else if req.generated_tokens > 0 && self.prev_t.is_some() {
                self.session_gen_tokens += req.generated_tokens;
            }
        }
        self.prev_req_state = curr_req;

        if let Some(samples) = snap.itl_samples {
            if let Some(prev_s) = self.prev_itl_samples {
                if samples > prev_s && req_delta_tok > 0 {
                    self.live_tok_per_step = Some((req_delta_tok as f64) / ((samples - prev_s) as f64));
                }
            }
            self.prev_itl_samples = Some(samples);
        }

        let same_gen_source = self
            .prev_gen_realtime
            .is_none_or(|prev_rt| prev_rt == snap.gen_counter_realtime);
        let d_gen_opt = if same_gen_source {
            match (snap.generation_tokens_total, self.prev_gen_total) {
                (Some(cur), Some(prev)) if cur >= prev => Some(cur - prev),
                _ => None,
            }
        } else {
            None
        };
        let d_prompt_opt = match (snap.prompt_tokens_total, self.prev_prompt_total) {
            (Some(cur), Some(prev)) if cur >= prev => Some(cur - prev),
            _ => None,
        };
        let d_batch_opt = match (snap.batch_seconds_total, self.prev_batch_seconds) {
            (Some(cur), Some(prev)) if cur >= prev => Some(cur - prev),
            _ => None,
        };
        enum ItlDelta {
            Absent,
            Insufficient,
            Rate { tps: f64, secs: f64 },
        }
        let itl_delta = match (
            snap.itl_count_total,
            self.prev_itl_count,
            snap.itl_seconds_total,
            self.prev_itl_seconds,
        ) {
            (Some(c), Some(pc), Some(s), Some(ps)) if c >= pc && s >= ps => {
                let dc = c - pc;
                let ds = s - ps;
                if dc == 0.0 {
                    ItlDelta::Absent
                } else if dc >= 5.0 && ds >= 0.02 {
                    // Require >= 5 ITL tokens and >= 20ms total ITL to avoid single-step noise
                    ItlDelta::Rate {
                        tps: dc / ds,
                        secs: ds,
                    }
                } else {
                    ItlDelta::Insufficient
                }
            }
            _ => ItlDelta::Absent,
        };
        let prompt_not_reset = snap
            .prompt_tokens_total
            .zip(self.prev_prompt_total)
            .is_none_or(|(cur, prev)| cur >= prev);

        let decode_tps = if snap.backend == "splash" && !snap.active_requests.is_empty() {
            if used_age_ms {
                age_tps_sum
            } else if had_sub_guard_age {
                self.live_decode_tps
            } else if self.prev_t.is_none() {
                snap.reported_decode_tps.unwrap_or(0.0).max(0.0)
            } else if dt > 0.0 && req_delta_tok > 0 {
                (req_delta_tok as f64) / dt
            } else {
                0.0
            }
        } else if snap.generation_tokens_total.is_some() {
            if let Some(d_gen) = d_gen_opt {
                if dt > 0.0 {
                    let wall_tps = d_gen / dt;
                    if snap.backend == "sglang" {
                        if d_gen > 0.0 {
                            // Prefer live ITL histogram deltas (zero flush lag, zero prefill
                            // contamination, multi-DP safe); keep aggregate wall_tps when higher
                            // (multi-stream concurrency > 1). Fall back to single-worker run_batch
                            // only when ITL did not advance at all (non-streaming bursts).
                            match itl_delta {
                                ItlDelta::Rate { tps, .. } => wall_tps.max(tps),
                                ItlDelta::Insufficient => wall_tps,
                                ItlDelta::Absent => {
                                    if prompt_not_reset {
                                        if let Some(d_batch) = d_batch_opt {
                                            if d_batch >= 0.05 && d_batch < dt * 0.90 {
                                                d_gen / d_batch
                                            } else {
                                                wall_tps
                                            }
                                        } else {
                                            wall_tps
                                        }
                                    } else {
                                        wall_tps
                                    }
                                }
                            }
                        } else if !snap.gen_counter_realtime && snap.running_requests > 0 {
                            // Older SGLang without realtime_tokens_total: stream live ITL speed while active
                            match itl_delta {
                                ItlDelta::Rate { tps, .. } => tps,
                                _ => 0.0,
                            }
                        } else {
                            wall_tps
                        }
                    } else if snap.backend == "tessera" && d_gen > 0.0 {
                        // On Tessera over SSH, use active spec draft+verify GPU seconds for
                        // partial-tick bursts (< 90% of dt); use end-to-end wall_tps when continuous.
                        match itl_delta {
                            ItlDelta::Rate { tps, secs } if secs < dt * 0.90 => wall_tps.max(tps),
                            _ => wall_tps,
                        }
                    } else {
                        wall_tps
                    }
                } else {
                    snap.reported_decode_tps.unwrap_or(0.0).max(0.0)
                }
            } else if self.prev_gen_total.is_some() {
                // Counter reset on server restart or counter provenance switch
                0.0
            } else {
                snap.reported_decode_tps.unwrap_or(0.0).max(0.0)
            }
        } else if !snap.active_requests.is_empty() {
            if dt > 0.0 && req_delta_tok > 0 {
                (req_delta_tok as f64) / dt
            } else {
                snap.reported_decode_tps.unwrap_or(0.0).max(0.0)
            }
        } else if snap.running_requests > 0 {
            snap.reported_decode_tps.unwrap_or(0.0).max(0.0)
        } else {
            0.0
        };

        let prefill_tps = if let Some(d_prompt) = d_prompt_opt {
            if dt > 0.0 {
                d_prompt / dt
            } else {
                snap.reported_prefill_tps.unwrap_or(0.0).max(0.0)
            }
        } else if snap.prompt_tokens_total.is_some() && self.prev_prompt_total.is_some() {
            // Counter reset on server restart
            0.0
        } else {
            snap.reported_prefill_tps.unwrap_or(0.0).max(0.0)
        };

        // Always sync counter baselines on healthy ticks so missing metrics clear stale baselines
        self.prev_gen_total = snap.generation_tokens_total;
        self.prev_gen_realtime = snap.generation_tokens_total.map(|_| snap.gen_counter_realtime);
        self.prev_batch_seconds = snap.batch_seconds_total;
        self.prev_prompt_total = snap.prompt_tokens_total;
        self.prev_itl_count = snap.itl_count_total;
        self.prev_itl_seconds = snap.itl_seconds_total;

        self.prev_t = Some(now);
        self.live_decode_tps = decode_tps;
        self.live_prefill_tps = prefill_tps;

        if decode_tps <= 0.1 && snap.running_requests == 0 {
            self.smoothed_decode_tps = 0.0;
        } else if self.smoothed_decode_tps <= 0.1 {
            self.smoothed_decode_tps = decode_tps;
        } else {
            self.smoothed_decode_tps =
                (EMA_ALPHA * decode_tps) + ((1.0 - EMA_ALPHA) * self.smoothed_decode_tps);
        }

        if self.smoothed_decode_tps > self.peak_decode_tps {
            self.peak_decode_tps = self.smoothed_decode_tps;
        }
        self.push_history(self.smoothed_decode_tps);
        // Apply one-time cached static metadata (e.g. SGLang /get_server_info or vLLM /v1/models Ctx)
        let mut snap = snap;
        if snap.model == "unknown" {
            if let Some(ref m) = self.cached_model {
                snap.model = m.clone();
            }
        }
        if snap.subtitle_extra.is_empty() {
            if let Some(ref sub) = self.cached_subtitle {
                snap.subtitle_extra = sub.clone();
            }
        }
        if snap.max_context_tokens.is_none() {
            snap.max_context_tokens = self.cached_max_ctx;
        }
        self.last_snapshot = Some(snap);
    }
}
