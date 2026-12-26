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

  // --- Axle-winding dynamics & elastic central turnaround (Tools#6558) -------
  // Mirrors simulate_axle_yoyo() in yoyo_lab_model.py: same nondimensional
  // state, no-slip taut dynamics, Mechanism A turnaround, directional events
  // and conservation report, parity-bound to 1e-7 scaled by the #6558 tests.
  // Integrator: adaptive Dormand-Prince 5(4), cubic Hermite dense output.
  var AXLE = { CLEAR_RADII: 2, RTOL: 1e-10, ATOL: 1e-12, MAX_STEP_ND: 0.5,
    SLACK_SCALE: 1e-10, CONS_TOL: 1e-9, JUMP_RATIO: 1e-12, BISECT_ITERS: 80,
    PARITY: 1e-7 };

  var axFinite = function (name, v) {
    if (typeof v !== "number" || !isFinite(v)) throw new RangeError(name + " must be a finite real number, got " + v);
    return v;
  };
  var axWrap = function (v, spin) {
    if (v === null || v === undefined) return spin >= 0 ? -1 : 1;
    if (v !== -1 && v !== 1) throw new RangeError("wrap_side must be -1 or +1, got " + v);
    return v;
  };

  // Dormand-Prince 5(4) pair (scipy RK45 tableau); stage 7 is the update row.
  var A5 = [[1 / 5], [3 / 40, 9 / 40], [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]];
  var B5 = A5[5];  // 5th-order weights double as stage 7 (FSAL)
  var EB = [-71 / 57600, 0, 71 / 16695, -71 / 1920, 17253 / 339200, -22 / 525, 1 / 40];

  function simulateAxleYoyo(raw) {
    var src = raw || {};
    ["max_length_m", "axle_radius_m", "axle_inertia_kgm2", "mass_hand_kg",
      "mass_axle_kg", "max_duration_s"].forEach(function (k) { check(k, src[k], Infinity); });
    var lm = src.max_length_m, a = src.axle_radius_m, iner = src.axle_inertia_kgm2;
    var mh = src.mass_hand_kg, ma = src.mass_axle_kg, dur = src.max_duration_s;
    var l0 = axFinite("initial_length_m", src.initial_length_m), lmin = AXLE.CLEAR_RADII * a;
    if (lm <= lmin) throw new RangeError("max_length_m must exceed 2*a, got " + lm);
    if (l0 < lmin || l0 > lm) throw new RangeError("l0 outside [" + lmin + ", " + lm + "]");
    var w0 = axFinite("initial_spin_radps", src.initial_spin_radps);
    var td0 = axFinite("initial_angular_rate_radps", src.initial_angular_rate_radps === undefined ? 0 : src.initial_angular_rate_radps);
    var th0 = axFinite("initial_angle_rad", src.initial_angle_rad === undefined ? 0 : src.initial_angle_rad);
    var s0 = axWrap(src.wrap_side === undefined ? null : src.wrap_side, w0);
    var drift = src.drift_mps === undefined ? [0, 0] : src.drift_mps;
    if (!Array.isArray(drift) || drift.length !== 2) throw new RangeError("drift_mps must be a 2-tuple");
    axFinite("drift_mps[0]", drift[0]); axFinite("drift_mps[1]", drift[1]);
    var ns = src.samples_per_segment === undefined ? 121 : src.samples_per_segment;
    if (!Number.isInteger(ns) || ns < 2) throw new RangeError("samples_per_segment must be int >= 2, got " + ns);
    var mt = mh + ma, mu = (mh * ma) / mt, tSc = 0, vSc = 0, epsT = 0;

    // [ph, pa, vh, va, T] in SI at time t for state [l, theta, theta_dot, omega].
    function kinRow(t, st, wrap) {
      var l = st[0], th = st[1], td = st[2], w = st[3];
      var cn = Math.cos(th), sn = Math.sin(th);
      var rx = l * cn - wrap * a * sn, ry = l * sn + wrap * a * cn;
      var vx = -wrap * a * w * cn - l * td * sn, vy = -wrap * a * w * sn + l * td * cn;
      var fh = ma / mt, fa = mh / mt;
      return [[drift[0] * t + fh * rx, drift[1] * t + fh * ry],
        [drift[0] * t - fa * rx, drift[1] * t - fa * ry],
        [drift[0] + fh * vx, drift[1] + fh * vy],
        [drift[0] - fa * vx, drift[1] - fa * vy],
        (l * td * td) / (1 / mu + (a * a) / iner)];
    }

    function turnaround(tTurn, stB, wrapB) {
      var k = kinRow(tTurn, stB, wrapB);
      var rx = k[0][0] - k[1][0], ry = k[0][1] - k[1][1];
      var nrm = Math.hypot(rx, ry), rhx = rx / nrm, rhy = ry / nrm;
      var vrx = k[2][0] - k[3][0], vry = k[2][1] - k[3][1];
      var vr = rhx * vrx + rhy * vry;
      if (vr <= 0) throw new RangeError("turnaround requires outward v_r > 0, got " + vr);
      var vax = vrx - 2 * vr * rhx, vay = vry - 2 * vr * rhy;
      var thB = stB[1], w = stB[3], thA = thB + 2 * wrapB * Math.atan2(a, lm);
      var stA = [lm, thA, (-Math.sin(thA) * vax + Math.cos(thA) * vay) / lm, w];
      var ka = kinRow(tTurn, stA, -wrapB);
      return [stA, -wrapB, {
        time_s: tTurn, wrap_sides: [wrapB, -wrapB],
        radial_vel_mps: [vr, rhx * vax + rhy * vay],
        tangential_vel_mps: [rhx * vry - rhy * vrx, rhx * vay - rhy * vax],
        angles_rad: [thB, thA], spins_radps: [w, w],
        jump_disp_m: [Math.hypot(ka[0][0] - k[0][0], ka[0][1] - k[0][1]), Math.hypot(ka[1][0] - k[1][0], ka[1][1] - k[1][1])],
      }];
    }

    function integrateBranch(tCur, st, wrap) {
      var aNd = a / lm, muNd = mu / mt, iNd = iner / (mt * a * a);
      var sDen = iNd / muNd + 1, DIRS = [1, -1, -1], segs = [];
      var tc = (mt * vSc * vSc / lm) / (1 / muNd + 1 / iNd);
      function rhs(u) {
        var l = u[0], td = u[2], w = u[3];
        return [-wrap * (w - aNd * td), td, wrap * (2 * w - aNd * td) * td / l,
          -wrap * l * td * td / sDen];
      }
      function evAt(i, u) { return i === 0 ? u[0] - 1 : i === 1 ? u[0] - 2 * aNd : tc * u[0] * u[2] * u[2] + epsT; }
      function tryStep(uu, du0, hh) {
        var ks = [du0], i, j, m, s;
        for (i = 0; i < 6; i++) {
          var row = A5[i], ui = [0, 0, 0, 0];
          for (j = 0; j < 4; j++) {
            for (s = uu[j], m = 0; m < row.length; m++) s += hh * row[m] * ks[m][j];
            ui[j] = s;
          }
          ks.push(rhs(ui));
        }
        var un = [0, 0, 0, 0], e = 0;
        for (j = 0; j < 4; j++) {
          var up = uu[j], de = 0;
          for (m = 0; m < 6; m++) up += hh * B5[m] * ks[m][j];
          for (m = 0; m < 7; m++) de += hh * EB[m] * ks[m][j];
          un[j] = up;
          e = Math.max(e, Math.abs(de) / (AXLE.ATOL + AXLE.RTOL * Math.max(Math.abs(uu[j]), Math.abs(up))));
        }
        return { un: un, e: e };
      }
      // Cubic Hermite over accepted steps [t0, y0, d0, t1, y1, d1].
      function yOf(tau) {
        if (!segs.length) return u;
        for (var i = 0, s = segs[segs.length - 1]; i < segs.length; i++) if (tau <= segs[i][3] + 1e-15) { s = segs[i]; break; }
        var span = s[3] - s[0];
        var x = span <= 0 ? 0 : Math.min(1, Math.max(0, (tau - s[0]) / span));
        var h00 = (1 + 2 * x) * (1 - x) * (1 - x), h10 = x * (1 - x) * (1 - x);
        var h01 = x * x * (3 - 2 * x), h11 = x * x * (x - 1), out = [0, 0, 0, 0];
        for (var j = 0; j < 4; j++) {
          out[j] = h00 * s[1][j] + span * h10 * s[2][j] + h01 * s[4][j] + span * h11 * s[5][j];
        }
        return out;
      }
      function bisectRoot(i, lo, hi) {
        var flo = evAt(i, yOf(lo));
        if (flo === 0) return lo;
        for (var it = 0; it < AXLE.BISECT_ITERS; it++) {
          if (hi - lo <= 8 * Number.EPSILON * Math.max(1, Math.abs(hi))) break;
          var mid = 0.5 * (lo + hi), fm = evAt(i, yOf(mid));
          if (fm === 0) return mid;
          if (flo < 0 === fm < 0) { flo = fm; lo = mid; } else { hi = mid; }
        }
        return 0.5 * (lo + hi);
      }
      function cross(i, f0, f1) { return DIRS[i] > 0 ? f0 <= 0 && f1 >= 0 : f0 >= 0 && f1 <= 0; }
      function earliestRoot(seg) {
        var best = null;
        for (var i = 0; i < 3; i++) {
          var f0 = evAt(i, seg[1]), f1 = evAt(i, seg[4]);
          if (!cross(i, f0, f1)) continue;
          var tp = seg[0], fp = f0;
          for (var s = 1; s <= 8; s++) {
            var tq = seg[0] + ((seg[3] - seg[0]) * s) / 8, fq = evAt(i, yOf(tq));
            if (cross(i, fp, fq)) {
              var r = bisectRoot(i, tp, tq);
              if (best === null || r < best.tau) best = { i: i, tau: r };
              break;
            }
            tp = tq; fp = fq;
          }
        }
        return best;
      }
      var tau0 = tCur / tSc, tauEnd = dur / tSc, t = tau0, HZ = 1e-3;
      var u = [st[0] / lm, st[1], st[2] * tSc, st[3] * a / vSc];
      var du = rhs(u), h = Math.min(1e-6, tauEnd - tau0), stop = -1, tau = tau0;
      // Cubic Hermite degrades as (h*f)^4/384 at rate f: cap steps well below
      // the fastest angular rate so sampled conservation stays under 1e-9.
      while (t < tauEnd) {
        var fR = Math.max(Math.abs(u[2]), Math.abs(u[3]), 1e-3);
        var hh = Math.min(h, tauEnd - t, HZ / fR, AXLE.MAX_STEP_ND);
        var step = tryStep(u, du, hh);
        if (step.e > 1) {
          h = hh * Math.max(0.9 * Math.pow(step.e, -0.2), 0.2);
          if (h <= 0) throw new RangeError("axle integration failed: step underflow");
          continue;
        }
        var t1 = t + hh, d1 = rhs(step.un);
        segs.push([t, u, du, t1, step.un, d1]);
        var root = earliestRoot(segs[segs.length - 1]);
        if (root !== null) {
          stop = root.i; tau = root.tau; t = tau; u = yOf(tau);
          break;
        }
        t = t1; u = step.un; du = d1;
        h = hh * Math.min(5, Math.max(0.2, 0.9 * Math.pow(step.e, -0.2)));
      }
      if (stop < 0) tau = t;
      var reason = stop === 2 ? "slack" : stop === 0 ? "turnaround" : stop === 1 ? "hand_clearance" : "horizon";
      var sl = null, rows = [];
      // T = l*theta'^2/(1/mu + a^2/I) >= 0 makes compression unreachable; a
      // fired slack event reports its root (Python owns T=0 refinement).
      if (reason === "slack") sl = tau * tSc;
      for (var i = 0; i < ns; i++) {
        var ts = tCur + (tau * tSc - tCur) * (i / (ns - 1)), uu = yOf(ts / tSc);
        rows.push([ts, uu[0] * lm, uu[1], uu[2] / tSc, uu[3] * vSc / a]);
      }
      return { rows: rows, reason: reason, slack: sl, tEnd: tau * tSc, st: rows[ns - 1].slice(1) };
    }

    function buildRun(allSegs, turn, out) {
      var pArr = [], hArr = [], keArr = [], path = [];
      allSegs.forEach(function (sg) {
        sg.rows.forEach(function (r) {
          var k = kinRow(r[0], r.slice(1), sg.wrap);
          var rvx = k[2][0] - k[3][0], rvy = k[2][1] - k[3][1];
          var rrx = k[0][0] - k[1][0], rry = k[0][1] - k[1][1];
          path.push([r[0], r[1], r[2], r[3], r[4], sg.wrap, k[4]]);
          pArr.push([mh * k[2][0] + ma * k[3][0], mh * k[2][1] + ma * k[3][1]]);
          hArr.push(mu * (rrx * rvy - rry * rvx) + iner * r[4]);
          keArr.push(0.5 * (mu * (rvx * rvx + rvy * rvy) + iner * r[4] * r[4]));
        });
      });
      var jump = turn ? Math.max(turn.jump_disp_m[0], turn.jump_disp_m[1]) : 0;
      var pe = 0, he = 0, ee = 0, ke0 = keArr[0], i;
      if (ke0 > 0) {
        var mv = mt * Math.sqrt(2 * ke0 / mt), p0 = pArr[0], h0 = hArr[0];
        for (i = 0; i < pArr.length; i++) {
          pe = Math.max(pe, Math.hypot(pArr[i][0] - p0[0], pArr[i][1] - p0[1]));
          he = Math.max(he, Math.abs(hArr[i] - h0));
          ee = Math.max(ee, Math.abs(keArr[i] - ke0));
        }
        pe /= mv; he /= mv * lm; ee /= ke0;
      }
      return {
        termination_reason: out[2], tether_slack: out[1] !== null,
        slack_time_s: out[1], hand_clearance_time_s: out[0],
        spin_crossed_zero: w0 !== 0 && path.some(function (r) { return r[4] * w0 <= 0; }),
        turnaround: turn,
        conservation: { linear_momentum_error: pe, angular_momentum_error: he,
          energy_error: ee, max_jump_displacement_m: jump,
          within_tolerances: Math.max(pe, he, ee) <= AXLE.CONS_TOL &&
            jump <= AXLE.JUMP_RATIO * lm },
        // Renderer frames [t_s, l_m, theta_rad, theta_dot_radps, omega_radps,
        // wrap_side, tension_N]; wrap_side flips sign across the turnaround.
        path: path,
      };
    }

    var st = [l0, th0, td0, w0];
    var e0 = 0.5 * (mu * (Math.pow(a * w0, 2) + Math.pow(l0 * td0, 2)) + iner * w0 * w0);
    if (e0 === 0) {
      var rest = [];
      for (var ri = 0; ri < ns; ri++) rest.push([(dur * ri) / (ns - 1), l0, th0, td0, w0]);
      return buildRun([{ rows: rest, wrap: s0 }], null, [null, null, "stationary"]);
    }
    vSc = Math.sqrt((2 * e0) / mt);
    tSc = lm / vSc;
    epsT = AXLE.SLACK_SCALE * Math.max(mu * (vSc * vSc) / lm, mu * a * w0 * w0);
    var segsOut = [], tCur = 0, wrap = s0, turn = null, ta;
    var out = [null, null, "horizon"];  // [hand_clearance_t, slack_t, reason]
    for (var it = 0; it < 2; it++) {
      if (kinRow(tCur, st, wrap)[4] < -epsT) {
        segsOut.push({ rows: [[tCur].concat(st)], wrap: wrap });
        out = [null, tCur, "slack"];
        break;
      }
      if (turn === null && Math.abs(st[0] - lm) <= 1e-12 * lm && -wrap * a * (st[3] - st[2]) > 0) {
        segsOut.push({ rows: [[tCur].concat(st)], wrap: wrap });
        ta = turnaround(tCur, st, wrap);
        st = ta[0]; wrap = ta[1]; turn = ta[2];
        continue;
      }
      var br = integrateBranch(tCur, st, wrap);
      segsOut.push({ rows: br.rows, wrap: wrap });
      tCur = br.tEnd; st = br.st;
      if (br.reason === "turnaround" && turn === null) {
        ta = turnaround(tCur, st, wrap);
        st = ta[0]; wrap = ta[1]; turn = ta[2];
        continue;
      }
      out = br.reason === "hand_clearance"
        ? [tCur, null, "hand_clearance"] : [null, br.slack, br.reason];
      break;
    }
    return buildRun(segsOut, turn, out);
  }

  return {
    simulate: simulate, REEL_TIME_S: REEL_T, DURATION_S: DURATION, TOLERANCES: TOLERANCES,
    simulateAxleYoyo: simulateAxleYoyo, AXLE: AXLE,
  };});
