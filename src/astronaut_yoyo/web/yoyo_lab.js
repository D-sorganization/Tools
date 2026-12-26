/* Astronaut Yoyo Lab browser core & canvas renderer (Tools#6558). SI units.
 * Mirrors src/astronaut_yoyo/yoyo_lab_model.py (parity is tested): adaptive
 * Dormand-Prince 5(4) with cubic Hermite dense output and bisected event roots
 * here, SciPy DOP853 there. State [theta, theta', l, omega] with wrap side s
 * in {-1, +1}; no-slip law l' = -s a (omega - theta'), taut tension
 * T = l theta'^2 / (1/mu + a^2/I) >= 0. At l = L_max the elastic central
 * attachment flips s, copies omega, keeps both body positions and reverses
 * radial relative velocity; render() draws the axle, string and wrap-side
 * tangent switch. Inbound motion stops at l = 2 a; out-of-range orbital loads
 * stop at omega = 0 so spin never reverses mid-flight. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.YoyoLab = factory();
})(this, function () {
  "use strict";
  var STATION_MASS = 1000, DRIFT = [0.05, 0];
  var TOLERANCES = { linear: 1e-9, angular: 1e-9, energy: 1e-9 };
  var ADVERTISED_LAUNCH_RANGE = {
    initial_length_m: [1.5, 4.0],
    max_length_m: [2.5, 6.0],
    axle_radius_m: [0.2, 0.5],
    axle_inertia_kgm2: [20.0, 100.0],
    mass_ratio: [0.02, 0.25],
    initial_spin_radps: [-5.0, 5.0],
    initial_orbital_rate_radps: 0.002
  };
  var RTOL = 1e-12, ATOL = 1e-14, MAX_TURNAROUNDS = 64;
  var MAX_STEPS = 200000, PATH_SAMPLES = 300, ROOT_ITERATIONS = 80;
  var SIDE_COLORS = { "1": "#22c55e", "-1": "#e879f9" };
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

  function hermite(y0, y1, k0, k1, h, tau) {
    return y0.map(function (v, i) {
      var delta = y1[i] - v, f0 = h * k0[i], f1 = h * k1[i];
      var c1 = 3 * delta - 2 * f0 - f1, c2 = -2 * delta + f0 + f1;
      return v + tau * (f0 + tau * (c1 + tau * c2));
    });
  }

  // Bisected directional root of y[index](tau) - level inside one accepted step.
  function locate(y, attempt, h, index, level, direction) {
    var g0 = y[index] - level, g1 = attempt.y[index] - level;
    if (direction > 0 ? !(g0 <= 0 && g1 > 0) : !(g0 >= 0 && g1 < 0)) return -1;
    var lo = 0, hi = 1;
    for (var iteration = 0; iteration < ROOT_ITERATIONS; iteration++) {
      var mid = 0.5 * (lo + hi);
      var value = hermite(y, attempt.y, attempt.k0, attempt.k1, h, mid)[index] - level;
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
    var thetaNew = Math.atan2(nNew[1], nNew[0]);
    var rateNew = (rDotNew[0] * jNew[0] + rDotNew[1] * jNew[1]) / y[2];
    var rebuilt = [y[2] * nNew[0] + sideAfter * a * jNew[0],
      y[2] * nNew[1] + sideAfter * a * jNew[1]];
    return {
      y: [thetaNew, rateNew, y[2], y[3]],
      side: sideAfter,
      event: {
        time_s: 0,
        wrap_side_before: side,
        wrap_side_after: sideAfter,
        theta_before: y[0],
        theta_after: thetaNew,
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

  function earliestEvent(y, attempt, h, lMax, handClearance, spin0) {
    var candidates = [
      { kind: "turn", tau: locate(y, attempt, h, 2, lMax, 1) },
      { kind: "contact", tau: locate(y, attempt, h, 2, handClearance, -1) }
    ];
    if (spin0 !== 0) {
      candidates.push({ kind: "stall", tau: locate(y, attempt, h, 3, 0, spin0 > 0 ? -1 : 1) });
    }
    var best = null;
    for (var i = 0; i < candidates.length; i++) {
      if (candidates[i].tau >= 0 && (!best || candidates[i].tau < best.tau)) best = candidates[i];
    }
    return best;
  }

  function simulate(p) {
    var l0 = check("initial_length_m", p.initial_length_m, 1e4);
    var lMax = check("max_length_m", p.max_length_m, 1e4);
    var a = check("axle_radius_m", p.axle_radius_m, 1e3);
    var inertia = check("axle_inertia_kgm2", p.axle_inertia_kgm2, Infinity);
    var q = check("mass_ratio", p.mass_ratio, 1);
    var spin0 = finite("initial_spin_radps", p.initial_spin_radps);
    var rate0 = finite("initial_orbital_rate_radps",
      p.initial_orbital_rate_radps === undefined ? 0 : p.initial_orbital_rate_radps);
    var duration = check("duration_s", p.duration_s === undefined ? 20 : p.duration_s, 1e5);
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
    var estFlight = Math.abs(spin0) > 1e-6 ? (2 * lMax - l0) / (Math.abs(spin0) * a) : duration;
    var stride = Math.max(duration / 2000, Math.min(duration / PATH_SAMPLES, estFlight / 120));
    var nextPath = 0, path = [];
    var h = Math.min(duration / 100, 0.01 * Math.min(l0, lMax) / Math.max(Math.abs(spin0) * a, 1e-6));
    var t = 0, events = [], handContact = -1, spinStall = -1, steps = 0, failed = false;

    while (t < duration) {
      if (steps++ >= MAX_STEPS) { failed = true; break; }
      h = Math.min(h, duration - t);
      var attempt = step(y, h, side, mu, a, inertia);
      if (attempt.error > 1) {
        h *= Math.max(0.2, Math.min(0.9 * Math.pow(attempt.error, -0.2), 0.9));
        if (h < 1e-14 * duration) { failed = true; break; }
        continue;
      }
      var hit = earliestEvent(y, attempt, h, lMax, handClearance, spin0);
      var reach = hit ? t + hit.tau * h : t + h;

      while (nextPath <= reach) {
        var sample = nextPath <= t ? y : hermite(y, attempt.y, attempt.k0, attempt.k1, h, (nextPath - t) / h);
        path.push({ t: nextPath, theta: sample[0], length: sample[2], spin: sample[3], side: side });
        nextPath += stride;
      }
      if (hit) {
        var at = hermite(y, attempt.y, attempt.k0, attempt.k1, h, hit.tau), eventTime = t + hit.tau * h;
        path.push({ t: eventTime, theta: at[0], length: at[2], spin: at[3], side: side });
        if (hit.kind === "contact") { handContact = eventTime; y = at; t = eventTime; break; }
        if (hit.kind === "stall") { spinStall = eventTime; y = at; t = eventTime; break; }
        var turned = turnaround(at, side, a);
        turned.event.time_s = eventTime;
        events.push(turned.event);
        y = turned.y; side = turned.side; t = eventTime;
        path.push({ t: eventTime, theta: y[0], length: y[2], spin: y[3], side: side });
        if (events.length > MAX_TURNAROUNDS) { failed = true; break; }
      } else { y = attempt.y; t += h; }
      h = Math.min(h * Math.max(0.2, Math.min(0.9 * Math.pow(Math.max(attempt.error, 1e-16), -0.2), 5)),
        duration / 20);
    }
    if (!path.length || path[path.length - 1].t < t) {
      path.push({ t: t, theta: y[0], length: y[2], spin: y[3], side: side });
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
      spin_stall_s: spinStall,
      summary: {
        final_spin_radps: y[3],
        final_length_m: y[2],
        final_wrap_side: side,
        tension_final_n: tension(y[2], y[1], mu, a, inertia),
        tether_slack: false,
        spin_stalled: spinStall >= 0,
        residuals: residuals,
        reliable: reliable,
        step_s: h,
        accepted_steps: steps
      }
    };
  }

  // Exact axle centre, tangency point on axle radius a, and hand position.
  function geometryAt(sample, axleRadius, massRatio) {
    var n = [Math.cos(sample.theta), Math.sin(sample.theta)], jn = [-n[1], n[0]];
    var offset = [sample.side * axleRadius * jn[0], sample.side * axleRadius * jn[1]];
    var r = [sample.length * n[0] + offset[0], sample.length * n[1] + offset[1]];
    var total = STATION_MASS * (1 + massRatio), ma = massRatio * STATION_MASS;
    var axle = [-ma / total * r[0], -ma / total * r[1]];
    var hand = [STATION_MASS / total * r[0], STATION_MASS / total * r[1]];
    return {
      axle: axle,
      tangent: [axle[0] + offset[0], axle[1] + offset[1]],
      hand: hand,
      side: sample.side,
      length: sample.length,
      axle_radius: axleRadius
    };
  }

  function render(ctx, result, params) {
    var w = ctx.canvas.width, h = ctx.canvas.height, path = result.path || [];
    var a = params.axle_radius_m, q = params.mass_ratio;
    if (!path.length) return { scale: 1, wrap_switches: [] };
    var geometries = path.map(function (s) { return geometryAt(s, a, q); });
    var xs = [], ys = [];
    geometries.forEach(function (g) {
      xs.push(g.hand[0], g.axle[0] - a, g.axle[0] + a, g.tangent[0]);
      ys.push(g.hand[1], g.axle[1] - a, g.axle[1] + a, g.tangent[1]);
    });
    var x0 = Math.min.apply(null, xs), y0 = Math.min.apply(null, ys);
    var span = Math.max(Math.max.apply(null, xs) - x0, Math.max.apply(null, ys) - y0) || 1;
    var k = (Math.min(w, h) - 40) / span;
    var px = function (pt) { return [20 + (pt[0] - x0) * k, h - 20 - (pt[1] - y0) * k]; };

    ctx.clearRect(0, 0, w, h);
    function drawPath(key, color) {
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash([]); ctx.beginPath();
      geometries.forEach(function (g, i) {
        var pt = px(g[key]);
        if (i) ctx.lineTo(pt[0], pt[1]); else ctx.moveTo(pt[0], pt[1]);
      });
      ctx.stroke();
    }
    function drawAxleAndString(geom, dashed) {
      var ax = px(geom.axle), tg = px(geom.tangent), hd = px(geom.hand);
      var color = SIDE_COLORS[String(geom.side)] || "#94a3b8";
      ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1.5; ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(ax[0], ax[1], Math.max(a * k, 3), 0, 2 * Math.PI); ctx.stroke();
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash(dashed ? [5, 4] : []);
      ctx.beginPath(); ctx.moveTo(tg[0], tg[1]); ctx.lineTo(hd[0], hd[1]); ctx.stroke();
      ctx.setLineDash([]); ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(tg[0], tg[1], 4, 0, 2 * Math.PI); ctx.fill();
    }

    drawPath("hand", "#38bdf8");
    drawPath("axle", "#f59e0b");
    var switches = (result.events || []).map(function (ev) {
      var before = geometryAt({ theta: ev.theta_before, length: ev.length_m, side: ev.wrap_side_before }, a, q);
      var after = geometryAt({ theta: ev.theta_after, length: ev.length_m, side: ev.wrap_side_after }, a, q);
      drawAxleAndString(before, true);
      drawAxleAndString(after, false);
      var tb = px(before.tangent), ta = px(after.tangent);
      ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 1.5; ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.moveTo(tb[0], tb[1]); ctx.lineTo(ta[0], ta[1]); ctx.stroke();
      ctx.setLineDash([]);
      return { before: before, after: after, side_before: ev.wrap_side_before, side_after: ev.wrap_side_after };
    });
    var end = geometries[geometries.length - 1];
    drawAxleAndString(end, false);
    var endHand = px(end.hand), endAxle = px(end.axle);
    ctx.fillStyle = "#38bdf8"; ctx.beginPath(); ctx.arc(endHand[0], endHand[1], 4, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = "#f59e0b"; ctx.beginPath(); ctx.arc(endAxle[0], endAxle[1], 3, 0, 2 * Math.PI); ctx.fill();
    return { scale: k, wrap_switches: switches };
  }

  return {
    simulate: simulate,
    geometryAt: geometryAt,
    render: render,
    TOLERANCES: TOLERANCES,
    ADVERTISED_LAUNCH_RANGE: ADVERTISED_LAUNCH_RANGE
  };
});
