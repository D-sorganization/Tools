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

  function solveJump(p) {
    var ratio = check("mass_ratio", p.mass_ratio, 0, true);
    if (ratio > 1) throw new RangeError("mass_ratio must be <= 1");
    var j = check("impulse_ns", p.impulse_ns, 0, false);
    var r = check("radius_m", p.radius_m, 0, true);
    var rho = check("density_kg_m3", p.density_kg_m3, 0, true);
    var d = check("force_line_offset_m", p.force_line_offset_m, 0, false);
    if (d > r) throw new RangeError("force_line_offset_m must not exceed radius_m");
    var mAst = (4 / 3) * Math.PI * Math.pow(r, 3) * rho;
    var mJmp = ratio * mAst;
    var vJmp = j / mJmp;
    var vAst = j / mAst;
    var vRel = vJmp + vAst;
    var vEsc = Math.sqrt((2 * G * (mAst + mJmp)) / r);
    var angular = j * d;
    var escapes = vRel >= vEsc;
    return {
      jumper_mass_kg: mJmp,
      asteroid_mass_kg: mAst,
      jumper_speed_mps: vJmp,
      asteroid_recoil_mps: vAst,
      relative_speed_mps: vRel,
      escape_relative_speed_mps: vEsc,
      asteroid_angular_impulse_nms: angular,
      asteroid_spin_radps: angular / (0.4 * mAst * r * r),
      outcome: escapes ? "escapes" : "re-lands",
      apex_radius_m: escapes ? Infinity : r / (1 - Math.pow(vRel / vEsc, 2)),
    };
  }

  /* Radial flight under the pair's mutual attraction (velocity Verlet).
   * Returns [{t, r}] until re-landing, escape, or maxSteps. */
  function trajectory(p, maxSteps) {
    var s = solveJump(p);
    var mu = G * (s.asteroid_mass_kg + s.jumper_mass_kg);
    var r = p.radius_m, v = s.relative_speed_mps, t = 0;
    var dt = (s.apex_radius_m < Infinity ? s.apex_radius_m - r : p.radius_m) / (s.relative_speed_mps * 200 || 1);
    var out = [{ t: 0, r: r }];
    for (var i = 0; i < (maxSteps || 4000); i++) {
      var a0 = -mu / (r * r);
      r += v * dt + 0.5 * a0 * dt * dt;
      v += 0.5 * (a0 - mu / (r * r)) * dt;
      t += dt;
      out.push({ t: t, r: r });
      if (r <= p.radius_m) break;
      if (s.outcome === "escapes" && r > 8 * p.radius_m) break;
    }
    return out;
  }

  return { G: G, solveJump: solveJump, trajectory: trajectory };
});
