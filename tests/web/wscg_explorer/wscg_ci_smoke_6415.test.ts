import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

// Tools#6415 canary: proves the WSCG Explorer Vitest suite runs in CI on a
// supported Node and that node:crypto is available to the SHA-pinned tests.
describe("Tools#6415 WSCG Explorer CI smoke", () => {
  it("runs on Node 20 or newer", () => {
    const major = Number(process.versions.node.split(".")[0]);
    expect(major).toBeGreaterThanOrEqual(20);
  });

  it("computes a 64-hex-character SHA-256 digest", () => {
    const digest = createHash("sha256").update("wscg-ci-6415", "utf8").digest("hex");
    expect(digest).toMatch(/^[0-9a-f]{64}$/);
  });

  // The phase-1 test resolves its fixture against the working directory, so
  // the CI gate must run this suite from the repository root.
  it("runs from the repository root so root-relative fixtures resolve", () => {
    expect(existsSync(resolve("tests/web/wscg_explorer"))).toBe(true);
    expect(existsSync(resolve("tests/fixtures/wscg_explorer"))).toBe(true);
  });
});
