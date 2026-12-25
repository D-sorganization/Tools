# Chat approval wire v1 (Tools 6522a)

Expert Panel th_39415f505c61. 6522b owns execution, policy revalidation, audit and
runtime budgets. Hosts retain a WireStore across reconnects; authorize_fn must return
a stable nonempty authenticated principal string. Cross-owner replay fails closed.
Boolean authorization supports legacy text only. Restart persistence is out of scope.

Frames carry version=1, session_id, turn_id and call_id. tool_call uses running;
approval uses locked, then ready/error after a decision; tool_result requires result
and completed/error. Tool/approval frames require tool and arguments. A frame without a
string type is refused as "Frame type is required". ActionChipState
supplies states. Wire redaction reuses the shared token-based redact_secrets helper, so a
key is masked when any token of its compound or camel-cased name is credential-ish
(X-API-Key, x-auth-token, Authorization, access_token, client_secret, private_key), and
mappings, lists, tuples and sets are recursed into. Bearer and Basic values are masked
under any key. Missing internal envelope
identifiers are stamped; conflicting ones fail. approval_response requires every ID and
a boolean approved. Decisions are consumed before callback delivery; duplicates acknowledge
without repeating callbacks, including after results. Callbacks return frames through the
protocol, never raw sockets, and receive an isolated ApprovalContext (session id, turn id,
chat service, session, redacted pending_calls); they cannot reach the live wire, and a
returned complete frame is refused as "Approval callback cannot complete a turn".
Runner-owned arguments must remain separate from redacted wire data.
session_info/history replay redacted pending_calls. Pending calls are stored before delivery;
complete, new sends and session changes wait for terminal results. When a stream ends,
fails or disconnects, and when a decision's callback yields no result, the protocol ends
the orphaned call with an error tool_result; undecided approvals stay pending. The shipped
router_factory passes no wire_store, so tool frames through it fail with an error. Storage caps (128 sessions,
64 calls/turn) bound memory, not the 6522b runtime budget. Golden fixture:
tests/shared/python/chat/fixtures/approval_wire.v1.json; it holds pre-ingest inputs (no
envelope ids, plaintext test values), while emitted frames carry version/session/turn and
redacted values.
