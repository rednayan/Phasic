//! Declarative `# phasic:param` header parser for auto-rendered script controls.
//!
//! Syntax (valid Python comments anywhere in the first 120 lines):
//! ```python
//! # phasic:param threshold float 2.5 min=0.5 max=10.0 label="RMS multiplier"
//! # phasic:param min_count int 1 min=0 max=100 label="Min count"
//! # phasic:param zscore bool false label="Z-score first"
//! # phasic:param mode choice "rms" options=rms,peak,line_length label="Detector"
//! # phasic:param channel channel 0 label="Target channel"
//! # phasic:param run_model model "" label="Run model"
//! # phasic:param tag str "burst" label="Annotation label"
//! ```

use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub enum ParamKind {
    Float   { min: Option<f64>, max: Option<f64> },
    Int     { min: Option<i64>, max: Option<i64> },
    Bool,
    Str,
    Choice  { options: Vec<String> },
    Channel,
    Model,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    Float(f64),
    Int(i64),
    Bool(bool),
    Str(String),
    Channel(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParamSpec {
    pub key:     String,
    pub label:   String,
    pub kind:    ParamKind,
    pub default: ParamValue,
}

/// Tokenize a directive line preserving double- or single-quoted strings (including `""`).
fn tokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut had_quote = false;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == '\\' {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            } else if c == q {
                quote = None;
            } else {
                cur.push(c);
            }
        } else if c == '"' || c == '\'' {
            quote = Some(c);
            had_quote = true;
        } else if c.is_whitespace() {
            if !cur.is_empty() || had_quote {
                out.push(std::mem::take(&mut cur));
                had_quote = false;
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() || had_quote {
        out.push(cur);
    }
    out
}

/// Parse all valid `# phasic:param ...` directives from the top of a Python script.
pub fn parse_script_params(code: &str) -> Vec<ParamSpec> {
    let mut specs = Vec::new();
    let mut seen = std::collections::HashSet::<String>::new();

    for line in code.lines().take(120) {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("# phasic:param").or_else(|| trimmed.strip_prefix("#phasic:param")) else {
            continue;
        };
        let tokens = tokenize(rest.trim());
        if tokens.len() < 3 {
            continue;
        }
        let key = tokens[0].trim().to_string();
        if key.is_empty() || !seen.insert(key.clone()) {
            continue;
        }
        let ty = tokens[1].to_ascii_lowercase();
        let raw_default = &tokens[2];

        let mut min_s: Option<String> = None;
        let mut max_s: Option<String> = None;
        let mut opts_s: Option<String> = None;
        let mut label: Option<String> = None;

        for tok in &tokens[3..] {
            if let Some((k, v)) = tok.split_once('=') {
                match k.to_ascii_lowercase().as_str() {
                    "min"     => min_s = Some(v.to_string()),
                    "max"     => max_s = Some(v.to_string()),
                    "options" => opts_s = Some(v.to_string()),
                    "label"   => label = Some(v.to_string()),
                    _         => {}
                }
            }
        }

        let (kind, default) = match ty.as_str() {
            "float" => {
                let Ok(v) = raw_default.parse::<f64>() else { continue };
                if !v.is_finite() { continue; }
                let min = min_s.as_deref().and_then(|s| s.parse::<f64>().ok()).filter(|x| x.is_finite());
                let max = max_s.as_deref().and_then(|s| s.parse::<f64>().ok()).filter(|x| x.is_finite());
                (ParamKind::Float { min, max }, ParamValue::Float(v))
            }
            "int" => {
                let Ok(v) = raw_default.parse::<i64>() else { continue };
                let min = min_s.as_deref().and_then(|s| s.parse::<i64>().ok());
                let max = max_s.as_deref().and_then(|s| s.parse::<i64>().ok());
                (ParamKind::Int { min, max }, ParamValue::Int(v))
            }
            "bool" => {
                let v = match raw_default.to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" => true,
                    "false" | "0" | "no" => false,
                    _ => continue,
                };
                (ParamKind::Bool, ParamValue::Bool(v))
            }
            "str" | "string" => (ParamKind::Str, ParamValue::Str(raw_default.clone())),
            "choice" => {
                let options: Vec<String> = opts_s
                    .unwrap_or_default()
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if options.is_empty() {
                    continue;
                }
                let def = if options.contains(raw_default) {
                    raw_default.clone()
                } else {
                    options[0].clone()
                };
                (ParamKind::Choice { options }, ParamValue::Str(def))
            }
            "channel" => {
                let idx = raw_default.parse::<usize>().unwrap_or(0);
                (ParamKind::Channel, ParamValue::Channel(idx))
            }
            "model" => (ParamKind::Model, ParamValue::Str(raw_default.clone())),
            _ => continue,
        };

        let display = label.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| key.clone());
        specs.push(ParamSpec {
            key,
            label: display,
            kind,
            default,
        });
    }
    specs
}

pub fn default_param_values(specs: &[ParamSpec]) -> BTreeMap<String, ParamValue> {
    specs.iter().map(|s| (s.key.clone(), s.default.clone())).collect()
}

pub fn params_to_json(
    specs:  &[ParamSpec],
    values: &BTreeMap<String, ParamValue>,
) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    for s in specs {
        let v = values.get(&s.key).unwrap_or(&s.default);
        let jv = match v {
            ParamValue::Float(x)   => serde_json::json!(x),
            ParamValue::Int(x)     => serde_json::json!(x),
            ParamValue::Bool(b)    => serde_json::json!(b),
            ParamValue::Str(st)    => serde_json::json!(st),
            ParamValue::Channel(i) => serde_json::json!(i),
        };
        map.insert(s.key.clone(), jv);
    }
    serde_json::Value::Object(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_param_kinds_and_emits_json() {
        let code = r#"
# phasic:param threshold float 2.5 min=0.5 max=10.0 label="RMS multiplier"
# phasic:param min_count int 3 min=1 max=50 label="Min count"
# phasic:param zscore bool true label="Z-score"
# phasic:param mode choice rms options=rms,peak,line_length label="Mode"
# phasic:param ch channel 1 label="Channel"
# phasic:param run_model model "" label="Run model"
# phasic:param tag str "my burst" label="Tag"
# phasic:param broken float not_a_number
# phasic:param missing_args
import phasic
"#;
        let specs = parse_script_params(code);
        assert_eq!(specs.len(), 7);
        assert_eq!(specs[0].label, "RMS multiplier");
        assert_eq!(specs[0].kind, ParamKind::Float { min: Some(0.5), max: Some(10.0) });
        assert_eq!(specs[3].kind, ParamKind::Choice {
            options: vec!["rms".into(), "peak".into(), "line_length".into()],
        });
        assert_eq!(specs[5].kind, ParamKind::Model);
        assert_eq!(specs[5].default, ParamValue::Str(String::new()));
        assert_eq!(specs[6].default, ParamValue::Str("my burst".into()));

        let vals = default_param_values(&specs);
        let j = params_to_json(&specs, &vals);
        assert_eq!(j["threshold"], 2.5);
        assert_eq!(j["min_count"], 3);
        assert_eq!(j["zscore"], true);
        assert_eq!(j["mode"], "rms");
        assert_eq!(j["ch"], 1);
        assert_eq!(j["run_model"], "");
        assert_eq!(j["tag"], "my burst");
    }
}
