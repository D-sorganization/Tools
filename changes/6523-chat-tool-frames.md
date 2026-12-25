---
issue: 6523
summary: "Show tool calls, results and one-use approval prompts in the shared chat dock using the canonical Sidekick action chip."
next_step: "Wire the bounded runner in #6522 to yield display-safe tool events and check the explicit approval decision."
branch: "astra-tools-labs/6523-chat-tool-frames"
---

The Qt client consumes #6530 wire v1 tool_call, tool_result and approval frames.
Decisions include the session, turn and call ID. History restores pending
calls on reconnect. Stop and disconnect invalidate prior controls.
The authenticated service owns authorization and execution.
