---
issue: 6279
summary: "Anchor every AI memory read and write on the canonical storage root and refuse symlinked or escaping paths in `ai/memory_manager.py` (RM#3193 Phase 0)."
dl_state: "in_review"
next_step: "Independent exact-head review of the symlink guards, then arm via automerge_guard.py."
title: "Harden AI Memory Manager Against Symlink Escapes"
owner: "qwen-desk-4"
branch: "qwen-desk-4/tools-memory-symlink-hardening"
paths: "`src/shared/python/ai/memory_manager.py`, `tests/shared/python/chat/test_ai_memory_manager.py`, `manuals/tools/manifests/module-inventory/entries-src-shared-python-ai.json`, `manuals/tools/manifests/module-inventory.json`"
---
