use std::io::Write;

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use ureq::Agent;

use super::{ChatMessage, ChatReply, ModelClient, ToolCall, ToolSpec};
use crate::helpers::truncate_bytes;

const RAW_LOG_LIMIT: usize = 4096;

/// Writes one `--raw` log line straight to stderr and flushes immediately --
/// no buffering, so the line is visible even if the process is killed right
/// after (e.g. a hung request under QEMU). Truncated to `RAW_LOG_LIMIT`
/// bytes so a huge payload can't blow up log volume.
fn log_raw(label: &str, text: &str) {
    eprintln!("[raw:{label}] {}", truncate_bytes(text, RAW_LOG_LIMIT));
    let _ = std::io::stderr().flush();
}

/// Talks to any model available through [OpenRouter](https://openrouter.ai)'s
/// OpenAI-compatible `/chat/completions` endpoint over HTTPS.
///
/// The agent's whole prompt (rules, workspace context, transcript, request)
/// is sent as a single user message, matching how `OllamaModelClient` sends
/// it as a single raw completion prompt -- callers don't need to know which
/// backend they're talking to.
pub struct OpenRouterModelClient {
    model: String,
    base_url: String,
    api_key: String,
    temperature: f64,
    top_p: f64,
    agent: Agent,
    /// Logs serialized request messages and raw response bodies to stderr
    /// before parsing. Set by the CLI's `--raw` flag, deliberately not an
    /// env var -- `std::env`-based config has a sharp edge on Twizzler's
    /// std pal (e.g. `std::env::split_paths` just panics), so new config
    /// surface in this crate goes through clap flags instead.
    raw: bool,
    /// Whether `model` accepts native `tools` on OpenRouter; see
    /// `probe_native_tools`. Drives `supports_chat()`.
    native_tools: bool,
}

impl OpenRouterModelClient {
    pub fn new(
        model: String,
        base_url: String,
        api_key: String,
        temperature: f64,
        top_p: f64,
        // Twizzler's socket layer doesn't implement read/write timeouts yet
        // (SocketKind::set_config only handles IO_REGISTER_SOCKET_FLAGS; any
        // other register, including the one set_read/write_timeout use,
        // fails with ArgumentError::InvalidArgument) -- so ureq's
        // `timeout_global` can't be wired up without every request failing
        // before it's even sent. Accepted for CLI/API compatibility but
        // currently unused.
        _timeout_seconds: u64,
        raw: bool,
    ) -> Self {
        let config = Agent::config_builder()
            .http_status_as_error(false)
            // Twizzler's smoltcp-backed socket layer breaks when
            // TCP_NODELAY is enabled (ureq's default); net-test found the
            // same thing. Keep Nagle's algorithm on.
            .no_delay(false)
            .build();
        let agent: Agent = config.into();
        let base_url = base_url.trim_end_matches('/').to_string();
        let native_tools = probe_native_tools(&agent, &base_url, &model);
        Self {
            model,
            base_url,
            api_key,
            temperature,
            top_p,
            agent,
            raw,
            native_tools,
        }
    }
}

/// Asks OpenRouter's public endpoints listing whether any provider serving
/// `model` accepts `tools`. Some models (e.g. Venice's Dolphin) don't, and
/// OpenRouter 404s any request that includes tools for them -- those fall
/// back to the legacy `<tool>`/`<final>` XML loop instead. Anything that
/// can't be resolved (presets, network errors, unexpected JSON) keeps the
/// native path, which was the unconditional behavior before this check.
fn probe_native_tools(agent: &Agent, base_url: &str, model: &str) -> bool {
    let body = agent
        .get(format!("{base_url}/models/{model}/endpoints"))
        .call()
        .ok()
        .filter(|response| response.status().is_success())
        .and_then(|mut response| response.body_mut().read_to_string().ok());
    let endpoints = body
        .and_then(|body| serde_json::from_str::<Value>(&body).ok())
        .and_then(|value| value.pointer("/data/endpoints").cloned());
    let Some(Value::Array(endpoints)) = endpoints else {
        return true;
    };
    endpoints.is_empty()
        || endpoints.iter().any(|endpoint| {
            endpoint
                .get("supported_parameters")
                .and_then(Value::as_array)
                .is_some_and(|params| params.iter().any(|param| param == "tools"))
        })
}

impl ModelClient for OpenRouterModelClient {
    fn complete(&self, prompt: &str, max_new_tokens: usize) -> Result<String> {
        let payload = json!({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            // Mirrors OllamaModelClient's `"think": false`: this agent's
            // reasoning already happens across tool-call turns, so an
            // internal chain-of-thought just eats into `max_tokens` and can
            // leave nothing for the actual <tool>/<final> reply. Some
            // models (e.g. Kimi's coder endpoint) reject `enabled: false`
            // outright with "reasoning is mandatory", so only turn it down
            // via `effort`, and drop the trace from the response since we
            // never read it.
            "reasoning": {"effort": "low", "exclude": true},
        });

        if self.raw {
            log_raw("request", &serde_json::to_string(&payload).unwrap_or_default());
        }

        let mut response = self
            .agent
            .post(format!("{}/chat/completions", self.base_url))
            .header("Authorization", &format!("Bearer {}", self.api_key))
            // Recommended by OpenRouter for request attribution; harmless if ignored.
            .header("X-Title", "twizbox")
            .send_json(&payload)
            .with_context(|| {
                format!(
                    "Could not reach OpenRouter.\nBase URL: {}\nModel: {}",
                    self.base_url, self.model
                )
            })?;

        let status = response.status();
        let raw_body = response.body_mut().read_to_string().with_context(|| {
            format!("OpenRouter request failed with unreadable response body, HTTP {status}")
        })?;
        if self.raw {
            log_raw("response", &raw_body);
        }
        let value: Value = serde_json::from_str(&raw_body).with_context(|| {
            format!("OpenRouter request failed with invalid JSON response, HTTP {status}")
        })?;

        if let Some(error) = value.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            bail!("OpenRouter error: {message}");
        }
        if !status.is_success() {
            bail!("OpenRouter request failed with HTTP {status}: {value}");
        }

        let choice = value.get("choices").and_then(|choices| choices.get(0));
        let content = choice
            .and_then(|choice| choice.get("message"))
            .and_then(|message| message.get("content"))
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty());
        if let Some(content) = content {
            return Ok(content.to_string());
        }

        let finish_reason = choice
            .and_then(|choice| choice.get("finish_reason"))
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        if finish_reason == "length" {
            bail!(
                "OpenRouter model {} used its whole token budget ({max_new_tokens} max_tokens) without producing a reply (finish_reason=length). Try a higher --max-new-tokens, or a less reasoning-heavy model.",
                self.model
            );
        }
        bail!("OpenRouter response did not contain a completion (finish_reason={finish_reason}): {value}");
    }

    fn supports_chat(&self) -> bool {
        self.native_tools
    }

    fn chat(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        max_new_tokens: usize,
    ) -> Result<ChatReply> {
        let payload = json!({
            "model": self.model,
            "messages": messages.iter().map(message_to_json).collect::<Vec<_>>(),
            "tools": tools.iter().map(tool_spec_to_json).collect::<Vec<_>>(),
            "max_tokens": max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            // Unlike `complete()`'s legacy path, we *want* the reasoning
            // trace back here: K2.7 always runs in thinking mode (some Kimi
            // endpoints reject `enabled: false` outright with "reasoning is
            // mandatory"), and `agent::chat` round-trips it across the
            // in-progress tool-call chain, so ask OpenRouter not to strip it.
            "reasoning": {"exclude": false},
        });

        if self.raw {
            log_raw("request", &serde_json::to_string(&payload).unwrap_or_default());
        }

        let mut response = self
            .agent
            .post(format!("{}/chat/completions", self.base_url))
            .header("Authorization", &format!("Bearer {}", self.api_key))
            .header("X-Title", "twizbox")
            .send_json(&payload)
            .with_context(|| {
                format!(
                    "Could not reach OpenRouter.\nBase URL: {}\nModel: {}",
                    self.base_url, self.model
                )
            })?;

        let status = response.status();
        let raw_body = response.body_mut().read_to_string().with_context(|| {
            format!("OpenRouter request failed with unreadable response body, HTTP {status}")
        })?;
        if self.raw {
            log_raw("response", &raw_body);
        }
        let value: Value = serde_json::from_str(&raw_body).with_context(|| {
            format!("OpenRouter request failed with invalid JSON response, HTTP {status}")
        })?;

        if let Some(error) = value.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            bail!("OpenRouter error: {message}");
        }
        if !status.is_success() {
            bail!("OpenRouter request failed with HTTP {status}: {value}");
        }

        let choice = value.get("choices").and_then(|choices| choices.get(0));
        let message = choice.and_then(|choice| choice.get("message"));

        let content = message
            .and_then(|message| message.get("content"))
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_string);

        // OpenRouter's own field is `reasoning`; some providers it proxies
        // send `reasoning_content` instead. Accept either.
        let reasoning = message
            .and_then(|message| message.get("reasoning"))
            .and_then(Value::as_str)
            .or_else(|| {
                message
                    .and_then(|message| message.get("reasoning_content"))
                    .and_then(Value::as_str)
            })
            .filter(|text| !text.is_empty())
            .map(str::to_string);

        // Never dropped for being malformed: a tool_calls entry missing an
        // id/name/parseable arguments still becomes a `ToolCall` (with a
        // synthesized id and/or `arguments: None`) so `Agent` can surface
        // an explicit error back to the model instead of the call just
        // vanishing.
        let tool_calls: Vec<ToolCall> = message
            .and_then(|message| message.get("tool_calls"))
            .and_then(Value::as_array)
            .map(|calls| calls.iter().enumerate().map(parse_tool_call).collect())
            .unwrap_or_default();

        let finish_reason = choice
            .and_then(|choice| choice.get("finish_reason"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();

        // Mirrors `complete()`'s length check: a genuine ran-out-of-budget
        // failure (no content, no tool call, nothing left to act on) should
        // still hard-abort the turn. Anything else -- including plain empty
        // content with a normal finish_reason -- is handed back as a normal
        // `ChatReply` and left to `agent::chat`'s loop, which already knows
        // how to nudge an empty/non-committal reply without treating it as
        // fatal.
        if finish_reason == "length" && content.is_none() && tool_calls.is_empty() {
            bail!(
                "OpenRouter model {} used its whole token budget ({max_new_tokens} max_tokens) without producing a reply or a tool call (finish_reason=length). Try a higher --max-new-tokens, or a less reasoning-heavy model.",
                self.model
            );
        }

        Ok(ChatReply { content, reasoning, tool_calls, finish_reason })
    }
}

fn message_to_json(message: &ChatMessage) -> Value {
    let mut object = Map::new();
    object.insert("role".to_string(), Value::String(message.role.as_str().to_string()));
    object.insert("content".to_string(), Value::String(message.content.clone()));
    if let Some(reasoning) = &message.reasoning {
        object.insert("reasoning".to_string(), Value::String(reasoning.clone()));
    }
    if let Some(tool_call_id) = &message.tool_call_id {
        object.insert("tool_call_id".to_string(), Value::String(tool_call_id.clone()));
    }
    if !message.tool_calls.is_empty() {
        let calls = message
            .tool_calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        // Re-emit the exact text the model sent, not a
                        // re-serialization of the parsed args, so a
                        // round-tripped assistant message matches what the
                        // model actually said, byte for byte.
                        "arguments": call.raw_arguments,
                    },
                })
            })
            .collect::<Vec<_>>();
        object.insert("tool_calls".to_string(), Value::Array(calls));
    }
    Value::Object(object)
}

fn tool_spec_to_json(spec: &ToolSpec) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        },
    })
}

/// Builds a `ToolCall` from one `tool_calls[i]` response entry. Never
/// fails/drops the entry -- a missing `id` gets a synthesized placeholder,
/// a missing/malformed `function.name` or `function.arguments` becomes an
/// empty name / `arguments: None`, and it's up to the caller (`Agent`) to
/// turn that into an explicit error fed back to the model.
fn parse_tool_call((index, raw): (usize, &Value)) -> ToolCall {
    let id = raw
        .get("id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("missing-id-{index}"));
    let name = raw
        .get("function")
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let raw_arguments = raw
        .get("function")
        .and_then(|function| function.get("arguments"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let arguments = serde_json::from_str::<Value>(&raw_arguments)
        .ok()
        .and_then(|value| value.as_object().cloned());
    ToolCall { id, name, arguments, raw_arguments }
}
