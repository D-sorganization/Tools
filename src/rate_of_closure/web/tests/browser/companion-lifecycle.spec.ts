import { expect, test } from "@playwright/test";

import { startCompanionHarness } from "./support/companionHarness";
import { auditSameOriginNetwork } from "./support/networkAudit";

test("authority hard loss replaces private identity behind the stable gateway", async ({ page }) => {
  const companion = await startCompanionHarness("fast");
  const audit = auditSameOriginNetwork(page, companion.origin);
  try {
    await page.goto(`${companion.origin}/`);
    await expect(page.getByRole("heading", { name: "Rate of Closure Impact Explorer" }))
      .toBeVisible();
    const initialCapability = await page.evaluate(async () => {
      const response = await fetch("/api/rate-of-closure/v1/capabilities");
      return { status: response.status, body: await response.json() as unknown };
    });
    expect(initialCapability).toMatchObject({ status: 200,
      body: { regional_ground_execution: true } });
    const stopped = await companion.command("authority_hard_loss");
    expect(stopped).toMatchObject({ event: "authority_stopped", authority_stopped: true });
    const replaced = await companion.command("observe_replacement");
    expect(replaced).toMatchObject({
      event: "authority_replaced", authority_replaced: true,
      authority_running: true, token_changed: true, port_changed: true,
    });
    const capability = await page.evaluate(async () => {
      const response = await fetch("/api/rate-of-closure/v1/capabilities");
      return { status: response.status, body: await response.json() as unknown };
    });
    expect(capability).toMatchObject({ status: 200,
      body: { regional_ground_execution: true } });
    expect(new URL(page.url()).origin).toBe(companion.origin);
    expect(await companion.command("inspect_public_exposure")).toMatchObject({
      event: "public_exposure_inspected",
      token_absent: true,
      child_port_absent: true,
      public_identity_safe: true,
    });
    audit.assertClean();
  } finally {
    await companion.close();
  }
});

test("gateway hard loss fails closed without publishing private identity", async ({ page }) => {
  const companion = await startCompanionHarness("fast");
  const audit = auditSameOriginNetwork(page, companion.origin, {
    allowedRuntimeError: /^console error: (?:Failed to load resource|Fetch API cannot load)/,
    maxRuntimeErrors: 2,
    maxTransportFailures: 2,
  });
  try {
    // The gateway-loss contract needs the app shell, not every font and
    // asset: wait for the document and the heading, not the load event,
    // which exceeded the 15 s navigation bound once on a loaded Firefox
    // runner (#6393 CI). The same-origin audit still records every request.
    await page.goto(`${companion.origin}/`, { waitUntil: "domcontentloaded" });
    await expect(page.getByRole("heading", { name: "Rate of Closure Impact Explorer" }))
      .toBeVisible();
    expect(await companion.command("gateway_hard_loss")).toMatchObject({
      event: "gateway_stopped", gateway_stopped: true,
    });
    const outcome = await page.evaluate(async () => {
      try {
        await fetch("/api/rate-of-closure/v1/capabilities");
        return "unexpected-response";
      } catch {
        return "gateway-unreachable";
      }
    });
    expect(outcome).toBe("gateway-unreachable");
    expect(new URL(page.url()).origin).toBe(companion.origin);
    audit.assertClean();
  } finally {
    await companion.close();
  }
});
