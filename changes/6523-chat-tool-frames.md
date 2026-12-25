---
issue: 6523
summary: "Show tool calls, results and one-use approval prompts in the shared chat dock using the canonical Sidekick action chip."
next_step: "Wire the bounded runner in #6522 to yield display-safe tool events and check the explicit approval decision."
branch: "astra-tools-labs/6523-chat-tool-frames"
---

Services yield tool_call, tool_result or approval_request dictionaries
with call_id, name and a display-safe summary. A tool_result also needs
a boolean success field. No raw arguments or result objects are accepted.

For approval, the server generates a fresh request_id and waits up to
120 seconds for approval_response on that connection. Services must
check the boolean returned from the approval yield before acting.
Malformed or mismatched replies terminate the stream. No tool executes
in the chat dock. The separate bounded runner is tracked in #6522.
