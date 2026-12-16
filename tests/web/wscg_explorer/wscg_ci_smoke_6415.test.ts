import { createHash } from "node:crypto";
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
});
