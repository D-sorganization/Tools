/* Astronaut Yoyo Lab physics core (Tools#6406). SI units, planar x-y frame.
 * Mirrors src/astronaut_yoyo/yoyo_lab_model.py (parity is tested): fixed-step
 * RK4 here, SciPy DOP853 there, so each checks the other's integration.
 * The step is sized from the fastest spin the ideal solution reaches
 * (omega_max = omega0 (L0 / min(L0, L1))^2) so omega_max * dt stays small, and
 * every run reports whether its residuals met the declared tolerances; a run
 * that did not is flagged `reliable: false` and must not be shown as physics. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.YoyoLab = factory();
})(this, function () {
  "use strict";
  var M_STATION = 1000, DRIFT = [0.05, 0], REEL_T = 4, DURATION = 6, K = 5, DT = 3e-5;
  // Largest omega * dt the RK4 step may take, and the step budget that bounds run time.
  var OMEGA_DT = 0.004, MAX_STEPS = 2400000, SAMPLES = 300;
  // Declared residual tolerances (mirrored by the Python tests): linear momentum relative to
  // M_total * max speed, angular momentum relative to |H0|, energy ledger relative to KE0.
  var TOLERANCES = { linear: 1e-10, angular: 1e-8, energy: 1e-7 };

  function check(name, v, high) {
    if (typeof v !== "number" || !isFinite(v) || v <= 0 || v > high) {
      throw new RangeError(name + " must be in (0, " + high + "], got " + v);
    }
    return v;
  }

  function reel(t, l0, l1) {
    var s = Math.min(Math.max(t / REEL_T, 0), 1), on = s > 0 && s < 1 ? 1 : 0, d = l1 - l0;
    return [l0 + d * s * s * (3 - 2 * s), on * d * 6 * s * (1 - s) / REEL_T,
      on * d * (6 - 12 * s) / (REEL_T * REEL_T)];
  }

  function simulate(p) {
    var l0 = check("initial_length_m", p.initial_length_m, 100);
    var l1 = check("final_length_m", p.final_length_m, 100);
    var q = check("mass_ratio", p.mass_ratio, 1);
    var w0 = check("initial_spin_radps", p.initial_spin_radps, 10);
    var ms = M_STATION, ma = q * ms, mt = ma + ms, mu = (ma * ms) / mt;

    function tension(t, y) {
      var rx = y[0] - y[2], ry = y[1] - y[3], vx = y[4] - y[6], vy = y[5] - y[7];
      var r = Math.hypot(rx, ry), ex = rx / r, ey = ry / r, vr = ex * vx + ey * vy;
      var L = reel(t, l0, l1), vperp2 = vx * vx + vy * vy - vr * vr;
      var tn = mu * (vperp2 / r - L[2] + 2 * K * (vr - L[1]) + K * K * (r - L[0]));
      return [tn, ex, ey, vr];
    }
    function rhs(t, y) {
      var f = tension(t, y), tn = f[0], pw = -tn * f[3];
      return [y[4], y[5], y[6], y[7], -tn / ma * f[1], -tn / ma * f[2],
        tn / ms * f[1], tn / ms * f[2], Math.max(pw, 0), Math.max(-pw, 0)];
    }
    function axpy(y, h, k) { return y.map(function (v, i) { return v + h * k[i]; }); }

    var y = [ms * l0 / mt, 0, -ma * l0 / mt, 0, DRIFT[0], DRIFT[1] + ms / mt * w0 * l0,
      DRIFT[0], DRIFT[1] - ma / mt * w0 * l0, 0, 0];
    var ke = function (s) { return 0.5 * (ma * (s[4] * s[4] + s[5] * s[5]) + ms * (s[6] * s[6] + s[7] * s[7])); };
    var mom = function (s) { return [ma * s[4] + ms * s[6], ma * s[5] + ms * s[7]]; };
    var ang = function (s) { return ma * (s[0] * s[5] - s[1] * s[4]) + ms * (s[2] * s[7] - s[3] * s[6]); };
    var ke0 = ke(y), p0 = mom(y), h0 = ang(y);
    // Step from the ideal spin-up; round the count up to a multiple of SAMPLES so path samples
    // fall on a fixed time grid whatever the step.
    var omegaMax = w0 * Math.pow(l0 / Math.min(l0, l1), 2);
    var steps = Math.max(Math.ceil(DURATION / Math.min(DT, OMEGA_DT / omegaMax)), SAMPLES);
    steps = Math.min(Math.ceil(steps / SAMPLES) * SAMPLES, MAX_STEPS);
    var dt = DURATION / steps;
    var stride = steps / SAMPLES;
    var res = { linear: 0, angular: 0, energy: 0 }, maxSpeed = 0, slack = false, minT = Infinity, path = [];
    for (var i = 0; i <= steps; i++) {
      var t = i * dt, tn = tension(t, y)[0], p = mom(y);
      slack = slack || tn < 0;
      minT = Math.min(minT, tn);
      maxSpeed = Math.max(maxSpeed, Math.hypot(y[4], y[5]), Math.hypot(y[6], y[7]));
      res.linear = Math.max(res.linear, Math.hypot(p[0] - p0[0], p[1] - p0[1]));
      res.angular = Math.max(res.angular, Math.abs(ang(y) - h0) / Math.abs(h0));
      res.energy = Math.max(res.energy, Math.abs(ke(y) - ke0 - (y[8] - y[9])) / ke0);
      if (i % stride === 0) path.push({ t: t, a: [y[0], y[1]], s: [y[2], y[3]], tension: tn });
      if (i === steps) break;
      var k1 = rhs(t, y), k2 = rhs(t + dt / 2, axpy(y, dt / 2, k1));
      var k3 = rhs(t + dt / 2, axpy(y, dt / 2, k2)), k4 = rhs(t + dt, axpy(y, dt, k3));
      y = y.map(function (v, j) { return v + (dt / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]); });
    }
    res.linear /= mt * maxSpeed;
    var rx = y[0] - y[2], ry = y[1] - y[3];
    return {
      path: path,
      summary: {
        final_spin_radps: (rx * (y[5] - y[7]) - ry * (y[4] - y[6])) / (rx * rx + ry * ry),
        tension_final_n: tension(DURATION, y)[0],
        delta_ke_j: ke(y) - ke0,
        reel_work_in_j: y[8],
        brake_dissipation_j: y[9],
        tether_slack: slack,
        min_tension_n: minT,
        residuals: res,
        reliable: res.linear <= TOLERANCES.linear && res.angular <= TOLERANCES.angular &&
          res.energy <= TOLERANCES.energy,
        step_s: dt,
        omega_max_radps: omegaMax,
      },
    };
  }

  return { simulate: simulate, REEL_TIME_S: REEL_T, DURATION_S: DURATION, TOLERANCES: TOLERANCES };
});
