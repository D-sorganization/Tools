---
issue: 5684
summary: "ci(ai-backend): pin the Linux wheel platform tag to manylinux_2_28"
next_step: "native Windows/macOS capacity remains open in #5684"
branch: "e2e-tools-wheel-glibc-1224"
---

Linux wheel qualify failed on glibc 2.35/2.36 runners because maturin tagged the wheel with the build host's glibc (manylinux_2_38, via __isoc23_sscanf/__isoc23_strtol from the bundled SQLite C source). Builds now use maturin --zig --compatibility manylinux_2_28 and the new floor oracle refuses any tag above the pinned ceiling.

The workflow also runs pip, maturin and auditwheel through `python -m`: a tool cache seeded from another runner slot kept that slot's console-script shebangs, so bare `maturin` exited 127 on main.
