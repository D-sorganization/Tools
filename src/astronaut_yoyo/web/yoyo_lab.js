/* Astronaut Yoyo Lab browser core (Tools#6558). SI units, planar x-y frame.
 * Mirrors src/astronaut_yoyo/yoyo_lab_model.py (parity is tested): an adaptive
 * Dormand-Prince 5(4) step with cubic Hermite dense output and bisected event
 * roots here, SciPy DOP853 there, so each checks the other's integration.
 * State: [theta, theta', l, omega] with wrap side s in {-1, +1}; the exact
 * rotating-frame no-slip law is l' = -s a (omega - theta') and the taut branch
 * tension is T = l theta'^2 / (1/mu + a^2/I) >= 0. At l = L_max the elastic
 * central attachment flips s, copies omega, keeps both body positions and
 * reverses the radial relative velocity. Every run reports its conservation
 * residuals against the declared tolerances and is flagged `reliable: false`
 * when they are not met, so it is never shown as physics. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.YoyoLab = factory();
})(this, function () {
  "use strict";
  var STATION_MASS = 1000, DRIFT = [0.05, 0];
  var TOLERANCES = { linear: 1e-9, angular: 1e-9, energy: 1e-9 };
  var RTOL = 1e-12, ATOL = 1e-14, MAX_TURNAROUNDS = 64;
  var MAX_STEPS = 200000, PATH_SAMPLES = 300, ROOT_ITERATIONS = 80;
  // Dormand-Prince 5(4) tableau (a rows, 5th-order weights b, error weights e = b - b*).
  var A = [
    [], [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]
  ];
  var B = [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0];
  var E = [71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40];

  function check(name, v, high) {
    if (typeof v !== "number" || !isFinite(v) || v <= 0 || v > high) {
      throw new RangeError(name + " must be in (0, " + high + "], got " + v);
    }
    return v;
  }

  function finite(name, v) {
    if (typeof v !== "number" || !isFinite(v)) {
      throw new RangeError(name + " must be a finite number, got " + v);
    }
    return v;
  }

  function reducedMass(q) {
    var astronaut = q * STATION_MASS;
    return astronaut * STATION_MASS / (astronaut + STATION_MASS);
  }

  function tension(length, rate, mu, a, inertia) {
    return length * rate * rate / (1 / mu + a * a / inertia);
  }

  function derivatives(y, side, mu, a, inertia) {
    var rate = y[1], length = y[2], spin = y[3];
    var load = tension(length, rate, mu, a, inertia);
    return [rate, side * a * (2 * spin - rate) * rate / length,
      -side * a * (spin - rate), -side * a * load / inertia];
  }

  function step(y, h, side, mu, a, inertia) {
    var stages = [derivatives(y, side, mu, a, inertia)], stage, j, i, probe;
    for (stage = 1; stage <= 6; stage++) {
      probe = y.slice();
      for (j = 0; j < stage; j++) {
        for (i = 0; i < 4; i++) probe[i] += h * A[stage][j] * stages[j][i];
      }
      stages.push(derivatives(probe, side, mu, a, inertia));
    }
    var y5 = y.map(function (v, index) {
      var sum = 0;
      for (var s = 0; s < 7; s++) sum += B[s] * stages[s][index];
      return v + h * sum;
    });
    var error = 0;
    for (i = 0; i < 4; i++) {
      var estimate = 0;
      for (j = 0; j < 7; j++) estimate += E[j] * stages[j][i];
      var scale = ATOL + RTOL * Math.max(Math.abs(y[i]), Math.abs(y5[i]));
      error = Math.max(error, Math.abs(h * estimate) / scale);
    }
    return { y: y5, error: error, k0: stages[0], k1: derivatives(y5, side, mu, a, inertia) };
  }

  // Cubic Hermite dense output on one accepted step, tau in [0, 1].
  function hermite(y0, y1, k0, k1, h, tau) {
    return y0.map(function (v, i) {
      var delta = y1[i] - v, f0 = h * k0[i], f1 = h * k1[i];
      var c1 = 3 * delta - 2 * f0 - f1, c2 = -2 * delta + f0 + f1;
      return v + tau * (f0 + tau * (c1 + tau * c2));
    });
  }

  // Bisected root of length(tau) - level inside the step, or -1 when no crossing
  // with the requested direction (+1 outward, -1 inward) exists.
  function locate(y, attempt, h, level, direction) {
    var g0 = y[2] - level, g1 = attempt.y[2] - level;
    if (direction > 0 ? !(g0 <= 0 && g1 > 0) : !(g0 >= 0 && g1 < 0)) return -1;
    var lo = 0, hi = 1;
    for (var iteration = 0; iteration < ROOT_ITERATIONS; iteration++) {
      var mid = 0.5 * (lo + hi);
      var value = hermite(y, attempt.y, attempt.k0, attempt.k1, h, mid)[2] - level;
      if (direction > 0 ? value > 0 : value < 0) hi = mid; else lo = mid;
    }
    return 0.5 * (lo + hi);
  }

  function relativePair(y, side, a) {
    var theta = y[0], rate = y[1], length = y[2], spin = y[3];
    var n = [Math.cos(theta), Math.sin(theta)], jn = [-n[1], n[0]];
    return {
      r: [length * n[0] + side * a * jn[0], length * n[1] + side * a * jn[1]],
      rDot: [-side * a * spin * n[0] + length * rate * jn[0],
        -side * a * spin * n[1] + length * rate * jn[1]]
    };
  }

  function turnaround(y, side, a) {
    var pair = relativePair(y, side, a), r = pair.r, rDot = pair.rDot;
    var distance = Math.hypot(r[0], r[1]), dir = [r[0] / distance, r[1] / distance];
    var radial = rDot[0] * dir[0] + rDot[1] * dir[1];
    var rDotNew = [rDot[0] - 2 * radial * dir[0], rDot[1] - 2 * radial * dir[1]];
    var sideAfter = -side, denom = y[2] * y[2] + a * a;
    var nNew = [(y[2] * r[0] + sideAfter * a * r[1]) / denom,
      (y[2] * r[1] - sideAfter * a * r[0]) / denom];
    var jNew = [-nNew[1], nNew[0]];
    var rateNew = (rDotNew[0] * jNew[0] + rDotNew[1] * jNew[1]) / y[2];
    var rebuilt = [y[2] * nNew[0] + sideAfter * a * jNew[0],
      y[2] * nNew[1] + sideAfter * a * jNew[1]];
    return {
      y: [Math.atan2(nNew[1], nNew[0]), rateNew, y[2], y[3]],
      side: sideAfter,
      event: {
        time_s: 0,
        wrap_side_before: side,
        wrap_side_after: sideAfter,
        length_m: y[2],
        spin_radps: y[3],
        radial_velocity_before_mps: radial,
        radial_velocity_after_mps: rDotNew[0] * dir[0] + rDotNew[1] * dir[1],
        relative_speed_before_mps: Math.hypot(rDot[0], rDot[1]),
        relative_speed_after_mps: Math.hypot(rDotNew[0], rDotNew[1]),
        max_body_jump_m: Math.hypot(rebuilt[0] - r[0], rebuilt[1] - r[1])
      }
    };
  }

  function simulate(p) {
    var l0 = check("initial_length_m", p.initial_length_m, 1e4);
    var lMax = check("max_length_m", p.max_length_m, 1e4);
    var a = check("axle_radius_m", p.axle_radius_m, 1e3);
    var inertia = check("axle_inertia_kgm2", p.axle_inertia_kgm2, Infinity);
    var q = check("mass_ratio", p.mass_ratio, 1);
    var spin0 = finite("initial_spin_radps", p.initial_spin_radps);
    var rate0 = finite("initial_orbital_rate_radps", p.initial_orbital_rate_radps || 0);
    var duration = check("duration_s", p.duration_s === undefined ? 8 : p.duration_s, 1e5);
    var side = p.wrap_side === undefined ? 1 : p.wrap_side;
    if (side !== -1 && side !== 1) throw new RangeError("wrap_side must be -1 or +1, got " + side);
    if (lMax <= l0) throw new RangeError("max_length_m must exceed initial_length_m");
    if (l0 <= 2 * a) throw new RangeError("initial_length_m must exceed the 2 a hand clearance");
    var mu = reducedMass(q), astronaut = q * STATION_MASS, total = astronaut + STATION_MASS;
    var handClearance = 2 * a, y = [0, rate0, l0, spin0];

    var energy0 = 0.5 * mu * (a * a * spin0 * spin0 + l0 * l0 * rate0 * rate0) +
      0.5 * inertia * spin0 * spin0;
    var speed = energy0 > 0 ? Math.sqrt(2 * energy0 / total) : 0;
    var angular0 = mu * l0 * l0 * rate0 + (mu * a * a + inertia) * spin0;
    var stride = duration / PATH_SAMPLES, nextPath = 0, path = [];
    var h = Math.min(duration / 100, 0.01 * Math.min(l0, lMax) / Math.max(Math.abs(spin0) * a, 1e-6));
    var t = 0, events = [], handContact = -1, steps = 0, failed = false;

    while (t < duration) {
      if (steps++ >= MAX_STEPS) { failed = true; break; }
      h = Math.min(h, duration - t);
      var attempt = step(y, h, side, mu, a, inertia);
      if (attempt.error > 1) {
        h *= Math.max(0.2, Math.min(0.9 * Math.pow(attempt.error, -0.2), 0.9));
        if (h < 1e-14 * duration) { failed = true; break; }
        continue;
      }
      var tauTurn = locate(y, attempt, h, lMax, 1);
      var tauContact = locate(y, attempt, h, handClearance, -1);
      var tau = -1, contact = false;
      if (tauTurn >= 0 && (tauContact < 0 || tauTurn <= tauContact)) tau = tauTurn;
      else if (tauContact >= 0) { tau = tauContact; contact = true; }
      var reach = tau >= 0 ? t + tau * h : t + h;

      while (nextPath <= reach) {
        var sample = nextPath <= t ? y : hermite(y, attempt.y, attempt.k0, attempt.k1, h, (nextPath - t) / h);
        path.push({ t: nextPath, theta: sample[0], length: sample[2], spin: sample[3], side: side });
        nextPath += stride;
      }
      if (tau >= 0) {
        var at = hermite(y, attempt.y, attempt.k0, attempt.k1, h, tau), eventTime = t + tau * h;
        if (contact) { handContact = eventTime; y = at; t = eventTime; break; }
        var turned = turnaround(at, side, a);
        turned.event.time_s = eventTime;
        events.push(turned.event);
        y = turned.y; side = turned.side; t = eventTime;
        if (events.length > MAX_TURNAROUNDS) { failed = true; break; }
      } else { y = attempt.y; t += h; }
      h = Math.min(h * Math.max(0.2, Math.min(0.9 * Math.pow(Math.max(attempt.error, 1e-16), -0.2), 5)),
        duration / 20);
    }

    var pair = relativePair(y, side, a), rDot = pair.rDot;
    var energy = 0.5 * mu * (rDot[0] * rDot[0] + rDot[1] * rDot[1]) + 0.5 * inertia * y[3] * y[3];
    var angular = mu * y[2] * y[2] * y[1] + (mu * a * a + inertia) * y[3];
    var momentum = [astronaut * (DRIFT[0] + STATION_MASS / total * rDot[0]) +
      STATION_MASS * (DRIFT[0] - astronaut / total * rDot[0]),
    astronaut * (DRIFT[1] + STATION_MASS / total * rDot[1]) +
      STATION_MASS * (DRIFT[1] - astronaut / total * rDot[1])];
    var residuals = speed > 0 ? {
      linear: Math.hypot(momentum[0] - total * DRIFT[0], momentum[1] - total * DRIFT[1]) /
        (total * speed),
      angular: Math.abs(angular - angular0) / (total * lMax * speed),
      energy: Math.abs(energy - energy0) / energy0
    } : { linear: 0, angular: 0, energy: 0 };
    var reliable = !failed && residuals.linear <= TOLERANCES.linear &&
      residuals.angular <= TOLERANCES.angular && residuals.energy <= TOLERANCES.energy;
    return {
      path: path,
      events: events,
      hand_contact_s: handContact,
      summary: {
        final_spin_radps: y[3],
        final_length_m: y[2],
        final_wrap_side: side,
        tension_final_n: tension(y[2], y[1], mu, a, inertia),
        tether_slack: false,
        residuals: residuals,
        reliable: reliable,
        step_s: h,
        accepted_steps: steps
      }
    };
  }

  return { simulate: simulate, TOLERANCES: TOLERANCES };
});
