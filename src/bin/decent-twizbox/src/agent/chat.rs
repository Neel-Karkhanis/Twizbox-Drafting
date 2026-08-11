//! Native chat/tool-calling loop, used when `ModelClient::supports_chat()`
//! is true (currently only `OpenRouterModelClient`, talking to Kimi K2.7).
//!
//! Kept fully separate from the legacy flat-prompt `<tool>`/`<final>` XML
//! loop in `mod.rs` and its `parse.rs`/`prompt.rs` machinery: `Ollama` and
//! `Fake` never override `chat()`, so they keep running through that
//! unmodified path exactly as before. `Agent::ask()` picks one loop or the
//! other up front, per `self.model_client.supports_chat()`.
//!
//! Reasoning round-trip: K2.7 always runs in thinking mode and expects its
//! prior reasoning echoed back verbatim while a tool-call chain is still in
//! progress. That happens here via the `reasoning` field on the
//! `ChatMessage`s held in this function's local `messages: Vec<_>` --
//! deliberately a local, not written into `session.history`/`HistoryItem`
//! or persisted to `session.json`. So reasoning survives exactly the
//! current in-progress tool-call chain (already bounded by `--max-steps`)
//! and no longer; a long-running CLI session never accumulates reasoning
//! blobs from turns that have already finished. The seed message (memory +
//! prior history) is also built once per `ask_native()` call rather than
//! rebuilt on every step the way the legacy path's `prompt()` is, so
//! per-step cost only grows with the calls made in *this* chain, not with
//! total session history.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::Result;
use serde_json::Map;

use super::Agent;
use super::parse;
use crate::helpers::{clip, now};
use crate::model::{ChatMessage, ChatReply, ToolCall, ToolSpec};
use crate::session::HistoryItem;

const SESSION_NATIVE_TOOL_READ_BUDGET_BYTES: usize = 256 * 1024 * 1024;

impl Agent {
    pub(super) fn ask_native(&mut self, _user_message: &str) -> Result<String> {
        let tool_specs = self.tool_specs();
        let mut messages = vec![
            ChatMessage::system(self.native_system_prompt()),
            ChatMessage::user(format!("{}\n\n{}", self.memory_text(), self.history_text())),
        ];

        let mut tool_steps = 0usize;
        let mut attempts = 0usize;
        let max_attempts = std::cmp::max(self.max_steps * 3, self.max_steps + 4);
        // Same one-shot-per-call nudge budget as the legacy loop's
        // `nudged_untagged_reply` -- see mod.rs.
        let mut nudged_reply_without_tool_call = false;

        while tool_steps < self.max_steps && attempts < max_attempts {
            attempts += 1;
            let reply = self.chat_with_spinner(&messages, &tool_specs)?;

            if reply.tool_calls.is_empty() {
                let content = reply.content.unwrap_or_default();
                let trimmed = content.trim();

                if trimmed.is_empty() {
                    messages.push(ChatMessage::system(
                        "Runtime notice: empty response with no tool call and no content. Reply \
                         with a tool call, or your final answer as plain text.",
                    ));
                    continue;
                }

                if !nudged_reply_without_tool_call && parse::claims_file_action(trimmed) {
                    nudged_reply_without_tool_call = true;
                    messages.push(ChatMessage::assistant(trimmed.to_string()));
                    messages.push(ChatMessage::system(
                        "Runtime notice: that reply claimed a file was created, written, patched, \
                         or otherwise modified, but no tool call was made -- nothing was actually \
                         changed. Repeating that claim will not make it true. Make the actual tool \
                         call that performs the change, or say plainly that no file change is \
                         needed.",
                    ));
                    continue;
                }

                let mut final_answer = trimmed.to_string();
                if self.mutated_paths.is_empty() {
                    final_answer
                        .push_str("\n\n[harness: no files were created or modified this turn]");
                }
                self.record(HistoryItem {
                    role: "assistant".to_string(),
                    name: None,
                    args: Map::new(),
                    content: final_answer.clone(),
                    created_at: now(),
                })?;
                Self::remember(&mut self.session.memory.notes, clip(&final_answer, 220), 5);
                return Ok(final_answer);
            }

            let tool_calls = reply.tool_calls;
            messages.push(ChatMessage::assistant_tool_calls(
                reply.content,
                tool_calls.clone(),
                reply.reasoning,
            ));

            let mut seen: BTreeMap<(String, String), String> = BTreeMap::new();
            for call in &tool_calls {
                let key = (call.name.clone(), call.raw_arguments.clone());
                let result = match seen.get(&key) {
                    Some(cached) => cached.clone(),
                    None => {
                        tool_steps += 1;
                        let r = self.run_native_tool_call(call)?;
                        seen.insert(key, r.clone());
                        r
                    }
                };
                messages.push(ChatMessage::tool_result(call.id.clone(), result));
            }
        }

        let final_answer = if attempts >= max_attempts && tool_steps < self.max_steps {
            "Stopped after too many malformed model responses without a valid tool call or final answer."
        } else {
            "Stopped after reaching the step limit without a final answer."
        }
        .to_string();
        self.record(HistoryItem {
            role: "assistant".to_string(),
            name: None,
            args: Map::new(),
            content: final_answer.clone(),
            created_at: now(),
        })?;
        Ok(final_answer)
    }

    /// Dispatches one native tool call, echoing `[tool] ->`/`[tool] <-` to
    /// stderr the same as the legacy path's `run_tool`, and persists a
    /// `HistoryItem` so `/session` resume and `history_text()` render it
    /// identically regardless of which loop produced it.
    ///
    /// Malformed `function.arguments` JSON (i.e. `call.arguments == None`)
    /// is turned into an explicit error tool-result here rather than being
    /// routed through `run_tool` -- there's no valid args map to hand it,
    /// but the failure still surfaces to the model as a normal tool result,
    /// never silently dropped.
    fn run_native_tool_call(&mut self, call: &ToolCall) -> Result<String> {
        if self.bytes_read >= SESSION_NATIVE_TOOL_READ_BUDGET_BYTES {
            let message = format!(
                "error: session tool read budget exhausted after {} bytes; narrow the query or reduce tool result size.",
                self.bytes_read,
            );
            let args_for_history = call.arguments.clone().unwrap_or_default();
            self.record(HistoryItem {
                role: "tool".to_string(),
                name: Some(call.name.clone()),
                args: args_for_history.clone(),
                content: message.clone(),
                created_at: now(),
            })?;
            self.note_tool(&call.name, &args_for_history, &message);
            return Ok(message);
        }

        let result = match &call.arguments {
            Some(args) => self.run_tool(&call.name, args),
            None => {
                eprintln!("[tool] -> {} <unparsed arguments>", call.name);
                let message = format!(
                    "error: malformed tool call: could not parse arguments for {} as a JSON object: {}",
                    call.name,
                    clip(&call.raw_arguments, 300)
                );
                eprintln!("[tool] <- {} error", call.name);
                message
            }
        };

        let result_bytes = result.as_bytes().len();
        self.bytes_read = self.bytes_read.saturating_add(result_bytes);

        let args_for_history = call.arguments.clone().unwrap_or_default();
        self.record(HistoryItem {
            role: "tool".to_string(),
            name: Some(call.name.clone()),
            args: args_for_history.clone(),
            content: result.clone(),
            created_at: now(),
        })?;
        self.note_tool(&call.name, &args_for_history, &result);
        Ok(result)
    }

    fn chat_with_spinner(&self, messages: &[ChatMessage], tools: &[ToolSpec]) -> Result<ChatReply> {
        let client = Arc::clone(&self.model_client);
        let messages = messages.to_vec();
        let tools = tools.to_vec();
        let max_new_tokens = self.max_new_tokens;
        self.run_with_spinner(move || client.chat(&messages, &tools, max_new_tokens))
    }
}
