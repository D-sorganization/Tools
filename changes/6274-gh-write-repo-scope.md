---
issue: 6274
summary: "GitHubCliProvider now resolves an owner/repo for gh issue/pr create, issue close and pr merge and appends --repo; a write with no resolvable repository starts no process. Adds the provider repository= default and rejects a malformed scope at construction."
dl_state: "in_review"
next_step: "Independent exact-head review, then merge queue."
title: "GitHub CLI Writes Carry an Explicit Repository"
branch: "qwen-desk-4/tools-6274-gh-repo-scope"
paths: "src/shared/python/ai/adapters/github_cli_provider.py,tests/unit/ai/adapters/test_github_cli_provider.py"
---
