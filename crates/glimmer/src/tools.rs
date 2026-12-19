//! Translate Glimmer recipient messages to OpenAI function calls. The client
//! owns tool execution. Only a complete call to a declared function is emitted.
use super::{Result, Value, json};

pub fn definitions(v: &Value) -> Result<Value> {
    if v["tool_choice"] == "none" {
        return Ok(Value::Null);
    }
    if !v["tool_choice"].is_null() && v["tool_choice"] != "auto" {
        return Err("tool_choice must be auto or none".into());
    }
    if v["tools"].is_null() {
        return Ok(Value::Null);
    }
    let tools = v["tools"].as_array().ok_or("tools must be an array")?;
    for tool in tools {
        let name = tool["function"]["name"].as_str().unwrap_or("");
        if tool["type"] != "function"
            || name.is_empty()
            || matches!(name, "self" | "user" | "commentary")
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
        {
            return Err("expected named OpenAI function tools".into());
        }
    }
    Ok(template::normalize_tools(&v["tools"]))
}

// Limit only the recipient header. The model can select a channel or a
// declared function, but cannot spend a turn inventing an unavailable tool.
pub struct Headers {
    paths: Vec<Vec<u32>>,
    prefix: Vec<u32>,
    active: bool,
}

impl Headers {
    pub fn new(defs: &Value, tok: &tokenizer::Tokenizer) -> Self {
        let mut paths = Vec::new();
        if let Some(tools) = defs.as_array() {
            let names = tools.iter().filter_map(|t| t["function"]["name"].as_str());
            for name in ["user", "self", "commentary"].into_iter().chain(names) {
                paths.push(tok.encode(&format!(" to={name}<|message|>"), true));
            }
        }
        Self {
            active: !paths.is_empty(),
            paths,
            prefix: Vec::new(),
        }
    }
    pub fn restart(&mut self) {
        self.prefix.clear();
        self.active = !self.paths.is_empty();
    }
    pub fn sample(&mut self, logits: &[f32], params: &engine::sample::SampleParams) -> u32 {
        if !self.active {
            // Decoder logits are finite. With no penalties, greedy selection
            // needs only the first maximum, even when top-k or top-p is set.
            if params.temp <= 0. && params.n_hist == 0 {
                let mut best = 0;
                for (i, value) in logits.iter().enumerate().skip(1) {
                    if value.total_cmp(&logits[best]).is_gt() {
                        best = i;
                    }
                }
                return best as u32;
            }
            return engine::sample::reference(logits, params).token;
        }
        let mut choices: Vec<_> = self
            .paths
            .iter()
            .filter(|p| p.starts_with(&self.prefix))
            .filter_map(|p| p.get(self.prefix.len()).copied())
            .collect();
        choices.sort_unstable();
        choices.dedup();
        let scores: Vec<_> = choices.iter().map(|&id| logits[id as usize]).collect();
        let id = choices[engine::sample::reference(&scores, params).token as usize];
        self.prefix.push(id);
        self.active = !self.paths.contains(&self.prefix);
        id
    }
}

enum Channel {
    Header(String),
    Private,
    Text,
    Call(String, String),
}
pub struct Reply {
    defs: Value,
    channel: Channel,
    pub call: Option<Value>,
}
impl Reply {
    pub fn new(defs: Value) -> Self {
        let channel = if defs.is_null() {
            Channel::Text
        } else {
            Channel::Header(String::new())
        };
        Self {
            defs,
            channel,
            call: None,
        }
    }
    pub fn text(&mut self, s: &str, emit: &mut impl FnMut(&str) -> Result<()>) -> Result<()> {
        match &mut self.channel {
            Channel::Header(h) => h.push_str(s),
            Channel::Private => {}
            Channel::Text => emit(s)?,
            Channel::Call(_, body) => body.push_str(s),
        }
        Ok(())
    }
    // Once Glimmer has selected a declared tool, the template fixes this
    // entire prefix. Feed it back verbatim instead of sampling a second name.
    pub fn invocation_prefix(&self) -> Option<String> {
        match &self.channel {
            Channel::Call(name, body) if body.is_empty() => Some(format!(
                "<atem:function_calls>\n<atem:invoke name=\"{name}\">\n"
            )),
            _ => None,
        }
    }
    pub fn control(&mut self, token: &str) -> Result<bool> {
        if self.defs.is_null() {
            return Ok(true);
        }
        match token {
            "<|start|>" if matches!(self.channel, Channel::Header(_)) => Ok(false),
            "<|message|>" => {
                let Channel::Header(h) = &self.channel else {
                    return Err("unexpected Glimmer message delimiter".into());
                };
                let h = h
                    .trim()
                    .strip_prefix("assistant")
                    .unwrap_or(h.trim())
                    .trim();
                self.channel = match h {
                    "" | "to=user" | "to=commentary" => Channel::Text,
                    "to=self" => Channel::Private,
                    _ => {
                        let name = h.strip_prefix("to=").ok_or("invalid Glimmer recipient")?;
                        self.function(name)?;
                        Channel::Call(name.to_owned(), String::new())
                    }
                };
                Ok(false)
            }
            _ => {
                if let Channel::Call(name, body) = &self.channel {
                    let f = self.function(name)?;
                    let args = arguments(name, body, &f["parameters"]["properties"])?;
                    self.call = Some(
                        json!({"type":"function","function":{"name":name,"arguments":args.to_string()}}),
                    );
                    return Ok(true);
                }
                if token == "<|eom|>" {
                    self.channel = Channel::Header(String::new());
                    return Ok(false);
                }
                Ok(true)
            }
        }
    }
    fn function(&self, name: &str) -> Result<&Value> {
        self.defs
            .as_array()
            .into_iter()
            .flatten()
            .map(|t| &t["function"])
            .find(|f| f["name"] == name)
            .ok_or_else(|| "model requested an undeclared tool".into())
    }
}

// ATEM strings are literal text (including whitespace). Nested objects,
// numbers and booleans use JSON. Do not interpret strings like "001" as numbers.
fn arguments(name: &str, body: &str, properties: &Value) -> Result<Value> {
    let body = body
        .trim()
        .strip_prefix("<atem:function_calls>")
        .and_then(|s| s.strip_suffix("</atem:function_calls>"))
        .ok_or("incomplete tool call")?;
    let tag = format!("<atem:invoke name=\"{name}\">");
    let mut rest = body
        .trim()
        .strip_prefix(&tag)
        .and_then(|s| s.strip_suffix("</atem:invoke>"))
        .ok_or("tool recipient and invocation disagree")?
        .trim();
    let mut args = serde_json::Map::new();
    while !rest.is_empty() {
        let (k, tail) = rest
            .strip_prefix("<atem:parameter name=\"")
            .and_then(|s| s.split_once("\">"))
            .ok_or("invalid parameter name")?;
        let (raw, tail) = tail
            .split_once("</atem:parameter>")
            .ok_or("incomplete tool argument")?;
        let value = match properties[k]["type"].as_str() {
            Some("string") => json!(raw),
            Some("integer" | "number" | "boolean" | "array" | "object" | "null") => {
                serde_json::from_str(raw)?
            }
            _ => serde_json::from_str(raw).unwrap_or_else(|_| json!(raw)),
        };
        if args.insert(k.into(), value).is_some() {
            return Err("duplicate tool argument".into());
        }
        rest = tail.trim_start();
    }
    Ok(Value::Object(args))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn header_restricts_only_recipient() {
        let mut h = Headers {
            paths: vec![vec![1, 2, 0], vec![1, 3, 0]],
            prefix: vec![],
            active: true,
        };
        let scores = [0., 1., 2., 3., 100.];
        let params = engine::sample::SampleParams::greedy();
        let ids: Vec<_> = (0..4).map(|_| h.sample(&scores, &params)).collect();
        assert_eq!(ids, [1, 3, 0, 4]);
        assert_eq!(h.sample(&[0., 2., 2.], &params), 1);
        h.restart();
        assert_eq!(h.sample(&scores, &params), 1);
    }
    #[test]
    fn rejects_incomplete_or_misdirected_calls() {
        assert!(arguments("read",r#"<atem:function_calls><atem:invoke name="write"></atem:invoke></atem:function_calls>"#,&Value::Null).is_err());
        assert!(
            arguments(
                "read",
                r#"<atem:function_calls><atem:invoke name="read">"#,
                &Value::Null
            )
            .is_err()
        );
        assert!(definitions(&json!({"tools":[] })).unwrap().is_null());
    }
    #[test]
    fn mage_function_call() -> Result<()> {
        let defs = json!([{"type":"function","function":{"name":"read","parameters":{"properties":{"path":{"type":"string"},"limit":{"type":"integer"}}}}}]);
        let mut r = Reply::new(defs);
        let mut reject = |_: &str| -> Result<()> { panic!("non-user output") };
        r.text(" to=self", &mut reject)?;
        assert!(!r.control("<|message|>")?);
        r.text("internal", &mut reject)?;
        assert!(!r.control("<|eom|>")?);
        assert!(!r.control("<|start|>")?);
        r.text("assistant to=read", &mut reject)?;
        assert!(!r.control("<|message|>")?);
        let prefix = r.invocation_prefix().unwrap();
        assert_eq!(
            prefix,
            "<atem:function_calls>\n<atem:invoke name=\"read\">\n"
        );
        r.text(&prefix, &mut reject)?;
        r.text(
            r#"<atem:parameter name="path">123</atem:parameter>
<atem:parameter name="limit">2</atem:parameter>
</atem:invoke>
</atem:function_calls>"#,
            &mut reject,
        )?;
        assert!(r.control("<|eot|>")?);
        let call = r.call.unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap())?,
            json!({"path":"123","limit":2})
        );
        Ok(())
    }
}
