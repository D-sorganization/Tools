/* Asteroid Jump Lab physics core (Tools#6405). SI units, float64.
 * Mirrors src/asteroid_jumper/jump_lab_model.py (parity is tested). */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.JumpLab = factory();
})(this, function () {
  "use strict";
  var G = 6.6743e-11;

  function check(name, v, low, strict) {
    if (typeof v !== "number" || !isFinite(v) || v < low || (strict && v === low)) {
      throw new RangeError(name + " out of range: " + v);
    }
    return v;
  }

  /* Bound apoapsis from energy and angular momentum h = vRel * d: the force
   * line offset d launches at asin(d / R) from radial (mirrors _apoapsis_m). */
  function apoapsis(vRel, d, r, vEsc) {
    var mu = 0.5 * vEsc * vEsc * r;
    var eps = 0.5 * vRel * vRel - mu / r;
    var h = vRel * d;
    /* Analytically 0 for a circular launch; clamp float64 round-off. */
    var disc = Math.max(0, mu * mu + 2 * eps * h * h);
    return Math.max(r, (mu + Math.sqrt(disc)) / (-2 * eps));
  }

  function commonInputs(p) {
    if (p === null || typeof p !== "object") {
      throw new RangeError("params must be an object: " + p);
    }
    var ratio = check("mass_ratio", p.mass_ratio, 0, true);
    if (ratio > 1) throw new RangeError("mass_ratio must be <= 1");
    return {
      ratio: ratio,
      j: check("impulse_ns", p.impulse_ns, 0, false),
      r: check("radius_m", p.radius_m, 0, true),
      rho: check("density_kg_m3", p.density_kg_m3, 0, true),
    };
  }

  /* Closed-form scalars; mirrors _kinematics in jump_lab_model.py. */
  function kinematics(ratio, j, d, r, rho) {
    var mAst = (4 / 3) * Math.PI * Math.pow(r, 3) * rho;
    var mJmp = ratio * mAst;
    var vJmp = j / mJmp;
    var vAst = j / mAst;
    var vRel = vJmp + vAst;
    var vEsc = Math.sqrt((2 * G * (mAst + mJmp)) / r);
    var inertia = 0.4 * mAst * Math.pow(r, 2);
    /* Adding +0 turns an IEEE -0 (from d = -0 or J = 0) into +0. */
    var spin = (j * d) / inertia + 0;
    return {
      jumper_mass_kg: mJmp,
      asteroid_mass_kg: mAst,
      v_jumper: vJmp,
      v_asteroid: vAst,
      v_rel: vRel,
      omega_asteroid: spin,
      ke_translational: 0.5 * mJmp * Math.pow(vJmp, 2) + 0.5 * mAst * Math.pow(vAst, 2),
      ke_rotational: 0.5 * inertia * Math.pow(spin, 2),
      v_escape: vEsc,
      escaped: vRel >= vEsc,
    };
  }

  /* Signed force line offset |d| <= R; never clamped (mirrors jump_kinematics). */
  function jumpKinematics(p) {
    var c = commonInputs(p);
    var d = check("force_line_offset_m", p.force_line_offset_m, -Infinity, false);
    if (Math.abs(d) > c.r) {
      throw new RangeError("|force_line_offset_m| must not exceed radius_m");
    }
    return kinematics(c.ratio, c.j, d, c.r, c.rho);
  }

  function solveJump(p) {
    var c = commonInputs(p);
    var d = check("force_line_offset_m", p.force_line_offset_m, 0, false);
    if (d > c.r) throw new RangeError("force_line_offset_m must not exceed radius_m");
    var k = kinematics(c.ratio, c.j, d, c.r, c.rho);
    return {
      jumper_mass_kg: k.jumper_mass_kg,
      asteroid_mass_kg: k.asteroid_mass_kg,
      jumper_speed_mps: k.v_jumper,
      asteroid_recoil_mps: k.v_asteroid,
      relative_speed_mps: k.v_rel,
      escape_relative_speed_mps: k.v_escape,
      asteroid_angular_impulse_nms: c.j * d,
      asteroid_spin_radps: k.omega_asteroid,
      outcome: k.escaped ? "escapes" : "re-lands",
      apex_radius_m: k.escaped ? Infinity : apoapsis(k.v_rel, d, c.r, k.v_escape),
    };
  }

  /* Planar relative flight under the pair's mutual attraction (velocity
   * Verlet). The launch leans asin(d / R) off radial, so the offset changes
   * the path, not only the spin. The step tracks the local orbital time scale
   * r / sqrt(v^2 + mu / r), which stays small at launch and near escape.
   * After each step the velocity is rebuilt from the exact energy and angular
   * momentum (keeping the integrated radial sign), so near-escape launches
   * reach the analytic apex instead of drifting. Returns [{t, r}] until
   * re-landing, escape past 8 R, one full revolution (a bound orbit whose
   * periapsis is at or above R, e.g. a super-circular tangential launch,
   * never re-lands), or maxSteps. */
  function trajectory(p, maxSteps) {
    var limit = maxSteps === undefined ? 200000 : maxSteps;
    if (!Number.isInteger(limit) || limit <= 0) {
      throw new RangeError("maxSteps must be a positive integer: " + maxSteps);
    }
    var s = solveJump(p);
    var R = p.radius_m;
    var mu = G * (s.asteroid_mass_kg + s.jumper_mass_kg);
    var sinT = p.force_line_offset_m / R;
    var cosT = Math.sqrt(Math.max(0, 1 - sinT * sinT));
    var x = 0, y = R, vx = s.relative_speed_mps * sinT, vy = s.relative_speed_mps * cosT;
    var t = 0, r = R, swept = 0;
    var out = [{ t: 0, r: R }];
    if (s.relative_speed_mps === 0) return out;
    var eps = 0.5 * s.relative_speed_mps * s.relative_speed_mps - mu / R;
    var h = x * vy - y * vx;
    var k = -mu / (r * r * r), ax = k * x, ay = k * y;
    for (var i = 0; i < limit; i++) {
      var dt = 1e-3 * r / Math.sqrt(vx * vx + vy * vy + mu / r);
      x += vx * dt + 0.5 * ax * dt * dt;
      y += vy * dt + 0.5 * ay * dt * dt;
      r = Math.sqrt(x * x + y * y);
      k = -mu / (r * r * r);
      var nx = k * x, ny = k * y;
      vx += 0.5 * (ax + nx) * dt;
      vy += 0.5 * (ay + ny) * dt;
      ax = nx; ay = ny;
      var ux = x / r, uy = y / r, vt = h / r;
      var vr = Math.sqrt(Math.max(0, 2 * (eps + mu / r) - vt * vt));
      if (vx * ux + vy * uy < 0) vr = -vr;
      vx = vr * ux - vt * uy;
      vy = vr * uy + vt * ux;
      t += dt;
      swept += (h / (r * r)) * dt;
      out.push({ t: t, r: r });
      if (r <= R) break;
      if (Math.abs(swept) >= 2 * Math.PI) break;
      if (s.outcome === "escapes" && r > 8 * R) break;
    }
    return out;
  }

  return {
    G: G, solveJump: solveJump, jumpKinematics: jumpKinematics, trajectory: trajectory,
  };
});
