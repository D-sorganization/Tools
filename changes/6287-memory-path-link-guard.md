---
issue: 6287
summary: "Refuse non-regular AI memory paths on Windows and export the guard error"
dl_state: "in_review"
next_step: "Independent exact-head review, then arm through the merge queue."
branch: "qwen/desk3-rm3193-memory-symlink"
---

Tools follow-up slice of the RM#3193 Phase 0 memory-path item closed by #6280.
Independent review of that head found two gaps, both reproduced locally.

`Path.is_symlink` reports a Windows directory junction as an ordinary directory
and `os.O_NOFOLLOW` does not exist there, so the link rejection shipped in #6280
is a no-op on Windows: a junction or a plain directory planted at
`user_memory.json` passes `_secure_target` whenever its target stays inside the
storage root, and the resulting `PermissionError` is swallowed into default
memory, reporting "no memories" instead of a refusal. The guard now requires an
absent target or a regular file from the `lstat` mode, which rejects symlinks,
junctions, directories and fifos on every platform while still accepting cloud
placeholder files, which keep `S_IFREG`. `os.O_NOFOLLOW` stays as the POSIX
check-to-open backstop.

`MemoryPathError` is the error `MemoryManager.__init__` and `save()` raise, but it
was missing from the `shared.python.ai` lazy-export map and `__all__`, so hosts
cannot catch it through the package API; it is now wired like the five sibling
names of that module.

The new junction regressions need no symlink privilege, so unlike the existing
`is_symlink` fixtures they execute on Windows instead of skipping, and all four
tests also pass under real POSIX symlink semantics.
