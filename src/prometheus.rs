//! Fast, zero-dependency Prometheus text exposition format parser.

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct PrometheusSample {
    pub name: String,
    pub labels: Vec<(String, String)>,
    pub value: f64,
}

#[derive(Debug, Default)]
pub struct PrometheusDocument {
    pub samples: Vec<PrometheusSample>,
    sums: HashMap<String, f64>,
}

impl PrometheusDocument {
    pub fn sum(&self, name: &str) -> Option<f64> {
        self.sums.get(name).copied()
    }

    pub fn first_label(&self, label_name: &str, metric_name: Option<&str>) -> Option<String> {
        for s in &self.samples {
            if let Some(mn) = metric_name {
                if s.name != mn {
                    continue;
                }
            }
            for (k, v) in &s.labels {
                if k == label_name && !v.is_empty() {
                    return Some(v.clone());
                }
            }
        }
        None
    }

    pub fn distinct_label_values(&self, metric_name: &str, label_name: &str) -> HashSet<String> {
        let mut out = HashSet::new();
        for s in &self.samples {
            if s.name != metric_name {
                continue;
            }
            for (k, v) in &s.labels {
                if k == label_name {
                    out.insert(v.clone());
                }
            }
        }
        out
    }
}

fn parse_labels(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b',' || bytes[i] == b' ' || bytes[i] == b'\t') {
            i += 1;
        }
        let k_start = i;
        while i < bytes.len() && bytes[i] != b'=' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key = raw[k_start..i].trim();
        i += 1; // skip '='
        while i < bytes.len() && bytes[i] != b'"' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        i += 1; // skip opening '"'
        let mut val = String::new();
        while i < bytes.len() {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 1;
                val.push(bytes[i] as char);
                i += 1;
            } else if bytes[i] == b'"' {
                i += 1;
                break;
            } else {
                let ch = raw[i..].chars().next().unwrap();
                val.push(ch);
                i += ch.len_utf8();
            }
        }
        if !key.is_empty() {
            out.push((key.to_string(), val));
        }
    }
    out
}

pub fn parse_prometheus(text: &str) -> PrometheusDocument {
    let mut doc = PrometheusDocument::default();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let (name, labels, rest) = if let Some(open) = line.find('{') {
            let Some(close) = line[open + 1..].find('}') else {
                continue;
            };
            let close_idx = open + 1 + close;
            let name = &line[..open];
            let labels = parse_labels(&line[open + 1..close_idx]);
            let rest = line[close_idx + 1..].trim();
            (name, labels, rest)
        } else {
            let mut parts = line.split_whitespace();
            let Some(name) = parts.next() else {
                continue;
            };
            let Some(val_str) = parts.next() else {
                continue;
            };
            (name, Vec::new(), val_str)
        };

        let val_token = match rest.split_whitespace().next() {
            Some(t) => t,
            None => continue,
        };
        let Ok(value) = val_token.parse::<f64>() else {
            continue;
        };
        if value.is_nan() {
            continue;
        }

        let has_position = labels.iter().any(|(k, _)| k == "position");
        if !has_position {
            *doc.sums.entry(name.to_string()).or_insert(0.0) += value;
        }
        doc.samples.push(PrometheusSample {
            name: name.to_string(),
            labels,
            value,
        });
    }

    doc
}
