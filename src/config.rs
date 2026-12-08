//! Optional TOML configuration loader (`~/.config/infertop/config.toml`).

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct UserConfig {
    pub theme: String,
    pub interval: f64,
    pub max_tps: Option<f64>,
    pub compact: bool,
    pub no_color: bool,
    pub layout: String,
    pub urls: Vec<String>,
    pub ports: Vec<u16>,
    pub titles: HashMap<String, String>,
    pub api_key: Option<String>,
    pub api_key_file: Option<String>,
}

impl Default for UserConfig {
    fn default() -> Self {
        Self {
            theme: "midnight".to_string(),
            interval: 0.5,
            max_tps: None,
            compact: false,
            no_color: false,
            layout: "auto".to_string(),
            urls: Vec::new(),
            ports: Vec::new(),
            titles: HashMap::new(),
            api_key: None,
            api_key_file: None,
        }
    }
}

pub fn default_config_path() -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("infertop").join("config.toml"));
        }
    }
    env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".config").join("infertop").join("config.toml"))
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quote = false;
    let mut quote_ch = b'"';
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if in_quote {
            if b == quote_ch {
                in_quote = false;
            }
        } else if b == b'"' || b == b'\'' {
            in_quote = true;
            quote_ch = b;
        } else if b == b'#' {
            return &line[..i];
        }
    }
    line
}

pub fn parse_config_toml(text: &str) -> UserConfig {
    let mut cfg = UserConfig::default();
    let mut section = String::new();

    for raw in text.lines() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = unquote(&line[1..line.len() - 1]);
            continue;
        }
        let Some((k_raw, v_raw)) = line.split_once('=') else {
            continue;
        };
        let key = unquote(k_raw);
        let val = v_raw.trim();

        if section == "titles" {
            cfg.titles.insert(key, unquote(val));
            continue;
        }
        if !section.is_empty() {
            continue;
        }

        match key.as_str() {
            "theme" => cfg.theme = unquote(val),
            "interval" => {
                if let Ok(v) = val.parse::<f64>() {
                    if v > 0.0 {
                        cfg.interval = v;
                    }
                }
            }
            "max_tps" => {
                if let Ok(v) = val.parse::<f64>() {
                    if v > 0.0 {
                        cfg.max_tps = Some(v);
                    }
                }
            }
            "compact" => {
                if let Ok(b) = val.parse::<bool>() {
                    cfg.compact = b;
                }
            }
            "no_color" => {
                if let Ok(b) = val.parse::<bool>() {
                    cfg.no_color = b;
                }
            }
            "layout" => {
                let l = unquote(val);
                if matches!(l.as_str(), "auto" | "stack" | "grid") {
                    cfg.layout = l;
                }
            }
            "urls" if val.starts_with('[') && val.ends_with(']') => {
                cfg.urls = val[1..val.len() - 1]
                    .split(',')
                    .map(unquote)
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "ports" if val.starts_with('[') && val.ends_with(']') => {
                cfg.ports = val[1..val.len() - 1]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u16>().ok())
                    .collect();
            }
            "api_key" => {
                let v = unquote(val);
                if !v.is_empty() {
                    cfg.api_key = Some(v);
                }
            }
            "api_key_file" => {
                let v = unquote(val);
                if !v.is_empty() {
                    cfg.api_key_file = Some(v);
                }
            }
            _ => {}
        }
    }

    cfg
}

pub fn load_config(path: Option<&Path>) -> UserConfig {
    let target = match path {
        Some(p) => Some(p.to_path_buf()),
        None => default_config_path(),
    };
    let Some(p) = target else {
        return UserConfig::default();
    };
    match fs::read_to_string(&p) {
        Ok(text) => parse_config_toml(&text),
        Err(_) => UserConfig::default(),
    }
}
