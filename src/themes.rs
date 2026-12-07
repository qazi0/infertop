//! Zero-allocation 24-bit truecolor theme presets and plain no-color palette.

#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub name: &'static str,
    pub reset: &'static str,
    pub bold: &'static str,
    pub border: &'static str,
    pub title: &'static str,
    pub muted: &'static str,
    pub text: &'static str,
    pub track: &'static str,
    pub ok: &'static str,
    pub accent: &'static str,
    pub warn: &'static str,
    pub danger: &'static str,
    pub speed_1: &'static str,
    pub speed_2: &'static str,
    pub speed_3: &'static str,
    pub speed_4: &'static str,
}

pub const MIDNIGHT: Theme = Theme {
    name: "midnight",
    reset: "\x1b[0m",
    bold: "\x1b[1m",
    border: "\x1b[38;2;71;85;105m",
    title: "\x1b[38;2;56;189;248m",
    muted: "\x1b[38;2;148;163;184m",
    text: "\x1b[38;2;241;245;249m",
    track: "\x1b[38;2;51;65;85m",
    ok: "\x1b[38;2;52;211;153m",
    accent: "\x1b[38;2;34;211;238m",
    warn: "\x1b[38;2;251;191;36m",
    danger: "\x1b[38;2;248;113;113m",
    speed_1: "\x1b[38;2;34;211;238m",
    speed_2: "\x1b[38;2;52;211;153m",
    speed_3: "\x1b[38;2;251;191;36m",
    speed_4: "\x1b[38;2;244;114;182m",
};

pub const EMERALD: Theme = Theme {
    name: "emerald",
    reset: "\x1b[0m",
    bold: "\x1b[1m",
    border: "\x1b[38;2;52;84;74m",
    title: "\x1b[38;2;52;211;153m",
    muted: "\x1b[38;2;134;168;156m",
    text: "\x1b[38;2;236;253;245m",
    track: "\x1b[38;2;38;63;56m",
    ok: "\x1b[38;2;74;222;128m",
    accent: "\x1b[38;2;45;212;191m",
    warn: "\x1b[38;2;250;204;21m",
    danger: "\x1b[38;2;248;113;113m",
    speed_1: "\x1b[38;2;20;184;166m",
    speed_2: "\x1b[38;2;52;211;153m",
    speed_3: "\x1b[38;2;163;230;53m",
    speed_4: "\x1b[38;2;250;204;21m",
};

pub const AMBER: Theme = Theme {
    name: "amber",
    reset: "\x1b[0m",
    bold: "\x1b[1m",
    border: "\x1b[38;2;107;83;62m",
    title: "\x1b[38;2;251;191;36m",
    muted: "\x1b[38;2;180;158;138m",
    text: "\x1b[38;2;254;243;199m",
    track: "\x1b[38;2;74;58;45m",
    ok: "\x1b[38;2;251;191;36m",
    accent: "\x1b[38;2;251;146;60m",
    warn: "\x1b[38;2;245;158;11m",
    danger: "\x1b[38;2;248;113;113m",
    speed_1: "\x1b[38;2;253;224;71m",
    speed_2: "\x1b[38;2;251;191;36m",
    speed_3: "\x1b[38;2;251;146;60m",
    speed_4: "\x1b[38;2;244;63;94m",
};

pub const MONO: Theme = Theme {
    name: "mono",
    reset: "\x1b[0m",
    bold: "\x1b[1m",
    border: "\x1b[38;2;96;102;112m",
    title: "\x1b[38;2;248;250;252m",
    muted: "\x1b[38;2;148;154;164m",
    text: "\x1b[38;2;226;232;240m",
    track: "\x1b[38;2;60;65;74m",
    ok: "\x1b[38;2;241;245;249m",
    accent: "\x1b[38;2;248;250;252m",
    warn: "\x1b[38;2;203;213;225m",
    danger: "\x1b[38;2;226;232;240m",
    speed_1: "\x1b[38;2;148;154;164m",
    speed_2: "\x1b[38;2;190;198;208m",
    speed_3: "\x1b[38;2;226;232;240m",
    speed_4: "\x1b[38;2;255;255;255m",
};

pub const PLAIN: Theme = Theme {
    name: "plain",
    reset: "",
    bold: "",
    border: "",
    title: "",
    muted: "",
    text: "",
    track: "",
    ok: "",
    accent: "",
    warn: "",
    danger: "",
    speed_1: "",
    speed_2: "",
    speed_3: "",
    speed_4: "",
};

pub const ALL_THEMES: &[Theme] = &[MIDNIGHT, EMERALD, AMBER, MONO];

pub fn get_theme(name: &str, no_color: bool) -> Result<Theme, String> {
    if no_color {
        return Ok(PLAIN);
    }
    match name.trim().to_ascii_lowercase().as_str() {
        "midnight" => Ok(MIDNIGHT),
        "emerald" => Ok(EMERALD),
        "amber" => Ok(AMBER),
        "mono" => Ok(MONO),
        other => Err(format!(
            "Unknown theme '{other}'. Choose from: midnight, emerald, amber, mono"
        )),
    }
}

pub fn next_theme(current: Theme) -> Theme {
    let idx = ALL_THEMES
        .iter()
        .position(|t| t.name == current.name)
        .unwrap_or(0);
    ALL_THEMES[(idx + 1) % ALL_THEMES.len()]
}
