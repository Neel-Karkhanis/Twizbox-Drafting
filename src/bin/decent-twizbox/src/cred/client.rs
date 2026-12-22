//! The agent's side of the broker protocol.
//!
//! The agent holds no keys and decides nothing: it asks the broker for the
//! next prompt (the broker owns the terminal, so the agent can't invent one)
//! and for credentials, and gets back context ids to attach and object ids to
//! open. Whatever it does with them is checked by the kernel.

use anyhow::{Result, anyhow};
use serde_json::{Value, json};

use super::caveats::Tool;
use super::channel::{AgentEnd, ChannelIds};

pub struct BrokerClient {
    end: AgentEnd,
}

impl BrokerClient {
    pub fn connect(ids: ChannelIds) -> Result<Self> {
        Ok(Self { end: AgentEnd::open(ids)? })
    }

    /// The next prompt the user typed, or `None` when they asked to exit.
    /// Asking for it ends the previous task, which revokes everything granted
    /// for it.
    pub fn next_prompt(&mut self) -> Result<Option<String>> {
        let reply = self.end.call(&json!({"op": "next_prompt"}))?;
        if reply.get("exit").and_then(Value::as_bool) == Some(true) {
            return Ok(None);
        }
        reply
            .get("prompt")
            .and_then(Value::as_str)
            .map(|prompt| Some(prompt.to_string()))
            .ok_or_else(|| anyhow!("broker reply has no prompt"))
    }

    /// Ask for credentials for `tools` in the current task. The reply is
    /// `{"granted": {tool: grant}, "declined": {tool: reason}}`; a read grant
    /// is `{"context": hex, "files": {path: hex objid}, "visible": [path]}`.
    pub fn request_credentials(&mut self, tools: &[Tool]) -> Result<Value> {
        let names: Vec<&str> = tools.iter().map(|tool| tool.as_str()).collect();
        self.end.call(&json!({"op": "request_credentials", "tools": names}))
    }

    /// Ask for one file permission: `intent` is `"write"` (the broker picks
    /// write or make, depending on whether the file exists) or `"delete"`.
    /// The reply is `{"tool": .., "declined": reason}` or `{"tool", "routine",
    /// "context", "entry_offset", "entry", "target"}`: where to call the
    /// task's caveat routine, and which entry to use.
    pub fn prepare(&mut self, intent: &str, path: &str) -> Result<Value> {
        self.end.call(&json!({"op": "prepare", "intent": intent, "path": path}))
    }

    /// Every object id in play (negative-test mode only; an error otherwise).
    pub fn attack_targets(&mut self) -> Result<Value> {
        self.end.call(&json!({"op": "attack_targets"}))
    }
}
