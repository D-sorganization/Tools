# Chat approval wire v1 (Tools 6522a)

Expert Panel th_39415f505c61. 6522b owns execution, policy revalidation, audit and
runtime budgets. Hosts retain a WireStore across reconnects; authorize_fn must return
a stable nonempty authenticated principal string. Cross-owner replay fails closed.
Boolean authorization supports legacy text only. Restart persistence is out of scope.

Frames carry version=1, session_id, turn_id and call_id. tool_call uses running;
approval uses locked, then ready/error after a decision; tool_result requires result
and completed/error. Tool/approval frames require tool and arguments. ActionChipState
supplies states; redact_secrets also masks mappings in lists. Missing internal envelope
identifiers are stamped; conflicting ones fail. approval_response requires every ID and
a boolean approved. Decisions are consumed before callback delivery; duplicates acknowledge
without repeating callbacks, including after results. Callbacks return frames through the
protocol, never raw sockets. Runner-owned arguments must remain separate from redacted wire data.
session_info/history replay redacted pending_calls. Pending calls are stored before delivery;
complete, new sends and session changes wait for terminal results. When a stream ends,
fails or disconnects, and when a decision's callback yields no result, the protocol ends
the orphaned call with an error tool_result; undecided approvals stay pending. The shipped
router_factory passes no wire_store, so tool frames through it fail with an error. Storage caps (128 sessions,
64 calls/turn) bound memory, not the 6522b runtime budget. Golden fixture:
tests/shared/python/chat/fixtures/approval_wire.v1.json.
