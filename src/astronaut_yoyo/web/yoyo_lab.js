/* Astronaut Yoyo Lab browser core (Tools#6558). SI units, planar x-y frame.
 * Mirrors src/astronaut_yoyo/yoyo_lab_model.py (parity is tested): adaptive
 * Dormand-Prince 5(4) with cubic Hermite dense output and bisected event roots
 * here, SciPy DOP853 there. State [l, theta, theta', omega] with wrap side
 * s in {-1, +1}; the rotating-frame no-slip law is l' = -s a (omega - theta'),
 * the taut tension T = l theta'^2 / (1/mu + a^2/I) >= 0. At l = L_max an ideal
 * elastic central attachment flips s, copies omega, keeps both body positions
 * and reverses the radial relative velocity. Inbound motion stops at l = 2 a.
 * Drawing lives in yoyo_lab_view.js. Panel spec th_2db7a57432f0 for issue
 * #6558; the superseded #6406 smoothstep reel profile is retired. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.YoyoLab = factory();
})(this, function () {
  "use strict";
  // Dormand-Prince 5(4) tableau: A rows for stages 2..7, the 5th-order weights,
  // and the embedded 4th-order weights expressed as error coefficients.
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
  var STAGE_COUNT = 7, STATE_DIM = 4;
  // Declared tolerances, mirrored by tests/astronaut_yoyo/test_yoyo_lab_6558_web.py.
  var TOLERANCES = {
    rtol: 1e-12, atol: 1e-14, root: 1e-11,
    linear: 1e-9, angular: 1e-9, energy: 1e-9, jump: 1e-12, slack: 1e-10
  };
  var CLEAR_RADII = 2.0, MAX_STEP_ND = 0.05, MAX_STEPS = 400000;
  var BISECT_ITERS = 80, MIN_FACTOR = 0.2, MAX_FACTOR = 5.0, SAFETY = 0.9;
  const ERROR_ORDER = 0.2, MAX_BRANCHES = 2;
  var EVENT_KINDS = ["turnaround", "hand_clearance", "slack"];
  var DIRECTION = { turnaround: 1, hand_clearance: -1, slack: -1 };

  function positive(name, value) {
    if (typeof value !== "number" || !isFinite(value) || value <= 0) {
      throw new RangeError(name + " must be a finite number > 0, got " + value);
    }
    return value;
  }

  function finite(name, value) {
    if (typeof value !== "number" || !isFinite(value)) {
      throw new RangeError(name + " must be a finite number, got " + value);
    }
    return value;
  }

  function integer(name, value) {
    if (typeof value !== "number" || value % 1 !== 0 || value < 2) {
      throw new RangeError(name + " must be an integer >= 2, got " + value);
    }
    return value;
  }

  function optional(source, key, fallback) {
    return source[key] === undefined || source[key] === null ? fallback : source[key];
  }

  function driftOf(value) {
    var drift = value === undefined ? [0, 0] : value;
    if (!Array.isArray(drift) || drift.length !== 2) {
      throw new RangeError("drift_mps must be a 2-array, got " + drift);
    }
    return [finite("drift_mps[0]", drift[0]), finite("drift_mps[1]", drift[1])];
  }

  function wrapOf(side, spin) {
    if (side === undefined || side === null) return spin >= 0 ? -1 : 1;
    if (side !== -1 && side !== 1) {
      throw new RangeError("wrap_side must be -1 or +1, got " + side);
    }
    return side;
  }

  function axleRadiusOf(params) {
    return positive("axle_radius_m", params ? params.axle_radius_m : undefined);
  }

  function config(p) {
    if (!p || typeof p !== "object") throw new RangeError("params must be an object");
    var cfg = {
      maxLength: positive("max_length_m", p.max_length_m),
      axleRadius: axleRadiusOf(p),
      inertia: positive("axle_inertia_kgm2", p.axle_inertia_kgm2),
      massHand: positive("mass_hand_kg", p.mass_hand_kg),
      massAxle: positive("mass_axle_kg", p.mass_axle_kg),
      duration: positive("max_duration_s", optional(p, "max_duration_s", 30)),
      samples: integer("samples_per_segment", optional(p, "samples_per_segment", 121)),
      initialLength: finite("initial_length_m", p.initial_length_m),
      spin: finite("initial_spin_radps", p.initial_spin_radps),
      rate: finite("initial_angular_rate_radps", optional(p, "initial_angular_rate_radps", 0)),
      angle: finite("initial_angle_rad", optional(p, "initial_angle_rad", 0)),
      drift: driftOf(p.drift_mps)
    };
    cfg.side = wrapOf(p.wrap_side, cfg.spin);
    cfg.handClearance = CLEAR_RADII * cfg.axleRadius;
    if (!(cfg.maxLength > cfg.handClearance)) {
      throw new RangeError("max_length_m must exceed 2 * axle_radius_m");
    }
    if (cfg.initialLength < cfg.handClearance || cfg.initialLength > cfg.maxLength) {
      throw new RangeError("initial_length_m must lie in [2 * axle_radius_m, max_length_m]");
    }
    // At equal rates l' = 0, but l'' = a²(T/I + rate²/l) is positive unless at rest.
    if (cfg.initialLength === cfg.maxLength && cfg.spin === cfg.rate && cfg.spin !== 0) {
      throw new RangeError("At full extension, use unequal rates or start at rest.");
    }
    cfg.total = cfg.massHand + cfg.massAxle;
    cfg.mu = cfg.massHand * cfg.massAxle / cfg.total;
    return cfg;
  }

  function tensionOf(length, rate, cfg) {
    var a = cfg.axleRadius;
    return length * rate * rate / (1 / cfg.mu + a * a / cfg.inertia);
  }

  function restEnergy(cfg, length, rate, spin) {
    var a = cfg.axleRadius;
    return 0.5 * (cfg.mu * (a * a * spin * spin + length * length * rate * rate) +
      cfg.inertia * spin * spin);
  }

  // Nondimensionalisation: length /L, time /(L/v_s), spin a/v_s, as in the
  // Python reference's _integrate_branch scales.
  function scales(cfg, energy) {
    var a = cfg.axleRadius, speed = Math.sqrt(2 * energy / cfg.total);
    var muNd = cfg.mu / cfg.total, iNd = cfg.inertia / (cfg.total * a * a);
    return {
      speed: speed,
      time: cfg.maxLength / speed,
      aNd: a / cfg.maxLength,
      sDen: iNd / muNd + 1,
      epsT: TOLERANCES.slack * Math.max(cfg.mu * speed * speed / cfg.maxLength,
        cfg.mu * a * cfg.spin * cfg.spin),
      tensionScale: (cfg.total * speed * speed / cfg.maxLength) / (1 / muNd + 1 / iNd)
    };
  }

  function toNd(cfg, g, state) {
    return [state[0] / cfg.maxLength, state[1], state[2] * g.time,
      state[3] * cfg.axleRadius / g.speed];
  }

  function toDimensional(cfg, g, nd) {
    return [nd[0] * cfg.maxLength, nd[1], nd[2] / g.time,
      nd[3] * g.speed / cfg.axleRadius];
  }

  function rhs(nd, side, g) {
    var length = nd[0], rate = nd[2], spin = nd[3];
    return [-side * (spin - g.aNd * rate), rate,
      side * (2 * spin - g.aNd * rate) * rate / length,
      -side * length * rate * rate / g.sDen];
  }

  function rkStep(nd, h, side, g) {
    var stages = [rhs(nd, side, g)], stage, index, column, probe, sum, estimate, scale;
    for (stage = 1; stage < STAGE_COUNT; stage++) {
      probe = nd.slice();
      for (column = 0; column < stage; column++) {
        for (index = 0; index < STATE_DIM; index++) {
          probe[index] += h * A[stage][column] * stages[column][index];
        }
      }
      stages.push(rhs(probe, side, g));
    }
    var next = nd.slice(), error = 0;
    for (index = 0; index < STATE_DIM; index++) {
      sum = 0;
      estimate = 0;
      for (column = 0; column < STAGE_COUNT; column++) {
        sum += B[column] * stages[column][index];
        estimate += E[column] * stages[column][index];
      }
      next[index] = nd[index] + h * sum;
      scale = TOLERANCES.atol + TOLERANCES.rtol *
        Math.max(Math.abs(nd[index]), Math.abs(next[index]));
      error = Math.max(error, Math.abs(h * estimate) / scale);
    }
    return {
      next: next, error: error, k0: stages[0], k1: rhs(next, side, g), h: h, start: nd
    };
  }

  function hermite(step, tau) {
    var h = step.h;
    return step.start.map(function (value, index) {
      var delta = step.next[index] - value;
      var f0 = h * step.k0[index], f1 = h * step.k1[index];
      var c1 = 3 * delta - 2 * f0 - f1, c2 = -2 * delta + f0 + f1;
      return value + tau * (f0 + tau * (c1 + tau * c2));
    });
  }

  function eventValue(kind, nd, g) {
    if (kind === "turnaround") return nd[0] - 1;
    if (kind === "hand_clearance") return nd[0] - CLEAR_RADII * g.aNd;
    return g.tensionScale * nd[0] * nd[2] * nd[2] + g.epsT;
  }

  function crossed(kind, before, after) {
    if (DIRECTION[kind] > 0) return before <= 0 && after >= 0;
    return before >= 0 && after <= 0;
  }

  function reached(kind, value) {
    return DIRECTION[kind] > 0 ? value >= 0 : value <= 0;
  }

  // Order simultaneous candidates by bisecting the dense interpolant in [0, 1].
  function bisect(step, kind, g) {
    var lo = 0, hi = 1, mid;
    for (var iteration = 0; iteration < BISECT_ITERS && hi - lo > TOLERANCES.root;
      iteration++) {
      mid = 0.5 * (lo + hi);
      if (reached(kind, eventValue(kind, hermite(step, mid), g))) hi = mid;
      else lo = mid;
    }
    return 0.5 * (lo + hi);
  }

  function firstEvent(step, g, departingClearance) {
    var best = null;
    EVENT_KINDS.forEach(function (kind) {
      // Every zero of the nonstationary payout speed is a strict minimum.
      if (departingClearance && kind === "hand_clearance") return;
      if (!crossed(kind, eventValue(kind, step.start, g), eventValue(kind, step.next, g))) {
        return;
      }
      var tau = bisect(step, kind, g);
      if (!best || tau < best.tau) best = { kind: kind, tau: tau };
    });
    return best;
  }

  // Re-take the step with the landing time bisected on the integrator itself, so
  // the event state carries the 5th-order accuracy of the step rather than the
  // cubic dense output's.
  function landOnEvent(nd, h, side, g, kind) {
    // The allowed root error can exceed the entire trip from a near-boundary
    // launch. Refine the final time bracket to machine precision in L/V units.
    let lo = 0, hi = h;
    for (let iteration = 0; iteration < BISECT_ITERS &&
      hi - lo > Number.EPSILON; iteration++) {
      const mid = 0.5 * (lo + hi);
      if (reached(kind, eventValue(kind, rkStep(nd, mid, side, g).next, g))) hi = mid;
      else lo = mid;
    }
    return rkStep(nd, hi, side, g);
  }

  function stepSizeAfter(h, error) {
    return Math.min(h * Math.max(MIN_FACTOR,
      Math.min(SAFETY * Math.pow(Math.max(error, 1e-16), -ERROR_ORDER), MAX_FACTOR)),
    MAX_STEP_ND);
  }

  // With zero tangent rate the tension vanishes. The initial spin is
  // constant, even across the wrap change. Compare times in SI units.
  function neutralStop(cfg, tStart, length, side) {
    const speed = -side * cfg.axleRadius * cfg.spin;
    const boundary = speed > 0 ? cfg.maxLength : cfg.handClearance;
    if (speed === 0 || (boundary - length) * speed < 0) {
      throw new RangeError("neutral motion must approach its boundary");
    }
    const arrival = tStart + (boundary - length) / speed;
    if (arrival > cfg.duration) return { end: cfg.duration, reason: "horizon" };
    return { end: arrival, reason: speed > 0 ? "turnaround" : "hand_clearance" };
  }

  // Integrate one smooth taut branch to its first terminal event, then resample
  // it on a uniform grid through cubic Hermite dense output.
  function integrateBranch(cfg, g, tStart, start, side) {
    const stop = cfg.rate === 0 ? neutralStop(cfg, tStart, start[0], side) : null;
    const span = ((stop ? stop.end : cfg.duration) - tStart) / g.time;
    const steps = [];
    let nd = toNd(cfg, g, start);
    var local = 0, h = Math.min(0.01, span / 100, MAX_STEP_ND), reason = "horizon";
    var slack = null, guard = 0, attempt, hit, landed;
    const atClearance = start[0] === cfg.handClearance;
    if (atClearance && side * start[3] > side * start[2]) {
      reason = "hand_clearance";
    }
    while (local < span && reason === "horizon") {
      if (guard++ >= MAX_STEPS) throw new RangeError("integration did not converge");
      h = Math.min(h, span - local);
      attempt = rkStep(nd, h, side, g);
      if (!(attempt.error <= 1)) {
        h = stepSizeAfter(h, attempt.error);
        if (!(h > 0)) throw new RangeError("integration stalled");
        continue;
      }
      attempt.t0 = local;
      hit = stop ? null : firstEvent(attempt, g, atClearance);
      if (!hit) {
        steps.push(attempt);
        nd = attempt.next;
        local += h;
        h = stepSizeAfter(h, attempt.error);
        continue;
      }
      landed = landOnEvent(nd, h, side, g, hit.kind);
      landed.t0 = local;
      steps.push(landed);
      nd = landed.next;
      local += landed.h;
      reason = hit.kind;
      if (hit.kind === "slack") slack = tStart + local * g.time;
      break;
    }
    const end = stop ? stop.end : tStart + local * g.time;
    return {
      times: resampleTimes(cfg, tStart, end),
      states: resampleStates(cfg.samples, steps, { end: local, final: nd }, { side, g }),
      end, final: nd, reason: stop ? stop.reason : reason, slackTime: slack
    };
  }

  function resampleTimes(cfg, tStart, end) {
    var times = [];
    for (var index = 0; index < cfg.samples; index++) {
      const fraction = index / (cfg.samples - 1);
      times.push(fraction === 1 ? end : tStart + (end - tStart) * fraction);
    }
    return times;
  }

  // Interpolation error is fourth order in interval width. Split a sampled
  // step at a DP5 midpoint, retaining the accepted endpoint and its derivative
  // so refinement cannot move an event or feed back into the next step.
  function sampleStep(step, tau, branch) {
    if (tau <= 0) return step.start.slice();
    if (tau >= 1) return step.next.slice();
    if (step.start[2] === 0) return hermite(step, tau);
    if (!step.halves) {
      const left = rkStep(step.start, step.h / 2, branch.side, branch.g);
      const right = {
        h: left.h, start: left.next, k0: left.k1, next: step.next, k1: step.k1
      };
      step.halves = [left, right];
    }
    const half = tau < 0.5 ? 0 : 1;
    return hermite(step.halves[half], 2 * tau - half);
  }

  function resampleStates(count, steps, { end, final }, branch) {
    const states = [];
    let cursor = 0;
    for (let index = 0; index < count; index++) {
      const moment = end * (index / (count - 1));
      if (!steps.length || moment >= end) {
        states.push(final.slice());
        continue;
      }
      // Ordered samples let the step cursor advance without rescanning.
      while (cursor + 1 < steps.length && moment > steps[cursor + 1].t0) cursor++;
      const step = steps[cursor];
      states.push(sampleStep(step, (moment - step.t0) / step.h, branch));
    }
    return states;
  }

  function cross(a, b) {
    return a[0] * b[1] - a[1] * b[0];
  }

  function kinematics(time, state, side, cfg) {
    var length = state[0], angle = state[1], rate = state[2], spin = state[3], a = cfg.axleRadius;
    var n = [Math.cos(angle), Math.sin(angle)], tangent = [-n[1], n[0]];
    var rel = [length * n[0] + side * a * tangent[0], length * n[1] + side * a * tangent[1]];
    var relVel = [-side * a * spin * n[0] + length * rate * tangent[0],
      -side * a * spin * n[1] + length * rate * tangent[1]];
    var handShare = cfg.massAxle / cfg.total, axleShare = cfg.massHand / cfg.total;
    var centre = [time * cfg.drift[0], time * cfg.drift[1]];
    return {
      rel: rel,
      relVel: relVel,
      posHand: [centre[0] + handShare * rel[0], centre[1] + handShare * rel[1]],
      posAxle: [centre[0] - axleShare * rel[0], centre[1] - axleShare * rel[1]],
      velHand: [cfg.drift[0] + handShare * relVel[0], cfg.drift[1] + handShare * relVel[1]],
      velAxle: [cfg.drift[0] - axleShare * relVel[0], cfg.drift[1] - axleShare * relVel[1]],
      tension: tensionOf(length, rate, cfg)
    };
  }

  function impactComponents(cfg, state, side) {
    // In the tangent frame r = (L, s a), v = (-s a ω, L θ'). Subtract
    // rates before rotating or scaling them into integrator coordinates.
    const [length, , rate, spin] = state;
    const radius = cfg.axleRadius;
    // Clamp because log2 can round up to 1024 for finite binary64 lengths.
    const scale = 2 ** Math.min(1023, Math.floor(Math.log2(length)));
    const along = length / scale, across = radius / scale;
    const distance = Math.hypot(along, across);
    const radial = side * radius * (rate - spin) * along / distance;
    const tangent = finite("tangential velocity",
      (along * (length * rate) + across * (radius * spin)) / distance);
    return { radial, tangent };
  }

  // Mechanism A: ideal elastic central attachment at l = L_max. Reflects the
  // relative radial velocity, preserves the tangential one, flips the wrap side
  // and rotates the tangent so both body positions stay continuous.
  function turnaround(cfg, time, incoming, side) {
    const state = incoming.slice();
    state[0] = cfg.maxLength;
    const near = kinematics(time, state, side, cfg);
    const before = impactComponents(cfg, state, side);
    positive("outward v_r", before.radial);
    const sideAfter = -side, angleAfter = state[1] + 2 * side * Math.atan2(cfg.axleRadius, cfg.maxLength);
    // The central impulse preserves r × v = L² theta' + a² omega and spin.
    // Reprojecting Cartesian velocity can introduce rotation into a neutral rewind.
    const after = [cfg.maxLength, angleAfter, state[2], state[3]];
    const far = kinematics(time, after, sideAfter, cfg);
    const outgoing = impactComponents(cfg, after, sideAfter);
    return {
      state: after,
      side: sideAfter,
      event: {
        time_s: time,
        length_m: cfg.maxLength,
        wrap_sides: [side, sideAfter],
        radial_vel_mps: [before.radial, outgoing.radial],
        tangential_vel_mps: [before.tangent, outgoing.tangent],
        angles_rad: [state[1], angleAfter],
        spins_radps: [state[3], after[3]],
        jump_disp_m: [
          Math.hypot(far.posHand[0] - near.posHand[0], far.posHand[1] - near.posHand[1]),
          Math.hypot(far.posAxle[0] - near.posAxle[0], far.posAxle[1] - near.posAxle[1])
        ]
      }
    };
  }

  function momentumOf(cfg, near) {
    return [cfg.massHand * near.velHand[0] + cfg.massAxle * near.velAxle[0],
      cfg.massHand * near.velHand[1] + cfg.massAxle * near.velAxle[1]];
  }

  function angularOf(cfg, near, spin) {
    return cfg.mu * cross(near.rel, near.relVel) + cfg.inertia * spin;
  }

  function kineticOf(cfg, near, spin) {
    var speedSquared = near.relVel[0] * near.relVel[0] + near.relVel[1] * near.relVel[1];
    return 0.5 * (cfg.mu * speedSquared + cfg.inertia * spin * spin);
  }

  function simulateAxle(p) {
    var cfg = config(p);
    var start = [cfg.initialLength, cfg.angle, cfg.rate, cfg.spin];
    var energy = restEnergy(cfg, cfg.initialLength, cfg.rate, cfg.spin);
    if (energy === 0) return stationaryRun(cfg, start);
    var g = scales(cfg, energy), segments = [], turn = null;
    var outcome = { reason: "horizon", time: null, slack: null };
    var current = start, side = cfg.side, time = 0, pass;
    for (pass = 0; pass < MAX_BRANCHES; pass++) {
      var tension = tensionOf(current[0], current[2], cfg);
      if (tension < -g.epsT) {
        segments.push(point(cfg, g, time, current, side));
        outcome = { reason: "slack", time: null, slack: time };
        break;
      }
      const atMax = current[0] === cfg.maxLength;
      if (turn === null && atMax && -side * cfg.axleRadius * (current[3] - current[2]) > 0) {
        segments.push(point(cfg, g, time, current, side));
        const early = turnaround(cfg, time, current, side);
        current = early.state;
        side = early.side;
        turn = early.event;
        continue;
      }
      var branch = integrateBranch(cfg, g, time, current, side);
      segments.push({ times: branch.times, states: branch.states, sides: side });
      time = branch.end;
      current = toDimensional(cfg, g, branch.final);
      if (branch.reason === "turnaround" && turn === null) {
        const flip = turnaround(cfg, time, current, side);
        current = flip.state;
        side = flip.side;
        turn = flip.event;
        continue;
      }
      outcome = {
        reason: branch.reason,
        time: branch.reason === "hand_clearance" ? time : null,
        slack: branch.reason === "slack" ? branch.slackTime : null
      };
      break;
    }
    return buildRun(cfg, g, segments, turn, outcome);
  }

  function point(cfg, g, time, state, side) {
    return { times: [time], states: [toNd(cfg, g, state)], sides: side };
  }

  function buildRun(cfg, g, segments, turn, outcome) {
    var rows = flatten(segments), run = emptyRun(rows.length);
    var near = [], e0 = null, first = null;
    rows.forEach(function (row, index) {
      var state = toDimensional(cfg, g, row.nd), shape = kinematics(row.time, state, row.side, cfg);
      near.push(shape);
      run.time_s[index] = row.time;
      run.length_m[index] = state[0];
      run.angle_rad[index] = state[1];
      run.angular_rate_radps[index] = state[2];
      run.spin_radps[index] = state[3];
      run.wrap_side[index] = row.side;
      run.tension_n[index] = shape.tension;
      run.pos_hand[index] = shape.posHand;
      run.pos_axle[index] = shape.posAxle;
      run.vel_hand[index] = shape.velHand;
      run.vel_axle[index] = shape.velAxle;
      run.angular_momentum_com_nms[index] = angularOf(cfg, shape, state[3]);
      if (index === 0) {
        e0 = kineticOf(cfg, shape, state[3]);
        first = { momentum: momentumOf(cfg, shape), angular: run.angular_momentum_com_nms[0] };
      }
    });
    run.turnaround = turn;
    run.hand_clearance_time_s = outcome.reason === "hand_clearance" ? outcome.time : null;
    run.tether_slack = outcome.reason === "slack";
    run.slack_time_s = outcome.slack;
    // The product of two same-sign spins can underflow to zero.
    run.spin_crossed_zero = cfg.spin !== 0 &&
      run.spin_radps.some((spin) => Math.sign(spin) !== Math.sign(cfg.spin));
    run.termination_reason = outcome.reason;
    run.conservation = conservation(cfg, run.spin_radps, near, turn, e0, first);
    return run;
  }

  function flatten(segments) {
    var rows = [];
    segments.forEach(function (segment) {
      segment.times.forEach(function (time, index) {
        rows.push({ time: time, nd: segment.states[index], side: segment.sides });
      });
    });
    return rows;
  }

  function emptyRun(size) {
    var empty = function () {
      var values = [];
      for (var index = 0; index < size; index++) values.push(null);
      return values;
    };
    return {
      time_s: empty(), length_m: empty(), angle_rad: empty(), angular_rate_radps: empty(),
      spin_radps: empty(), wrap_side: empty(), tension_n: empty(), pos_hand: empty(),
      pos_axle: empty(), vel_hand: empty(), vel_axle: empty(), angular_momentum_com_nms: empty()
    };
  }

  function conservation(cfg, spins, near, turn, e0, first) {
    var residual = { linear: 0, angular: 0, energy: 0 }, distance = 0, speed = 0, index;
    if (e0 > 0) {
      speed = cfg.total * Math.sqrt(2 * e0 / cfg.total);
      for (index = 1; index < near.length; index++) {
        var momentum = momentumOf(cfg, near[index]);
        distance = Math.max(distance, Math.hypot(momentum[0] - first.momentum[0],
          momentum[1] - first.momentum[1]));
        residual.angular = Math.max(residual.angular,
          Math.abs(angularOf(cfg, near[index], spins[index]) - first.angular) /
          (speed * cfg.maxLength));
        residual.energy = Math.max(residual.energy,
          Math.abs(kineticOf(cfg, near[index], spins[index]) - e0) / e0);
      }
      residual.linear = distance / speed;
    }
    var jump = turn ? Math.max(turn.jump_disp_m[0], turn.jump_disp_m[1]) : 0;
    return {
      linear_momentum_error: residual.linear,
      angular_momentum_error: residual.angular,
      energy_error: residual.energy,
      max_jump_displacement_m: jump,
      within_tolerances: residual.linear <= TOLERANCES.linear &&
        residual.angular <= TOLERANCES.angular &&
        residual.energy <= TOLERANCES.energy &&
        jump <= TOLERANCES.jump * cfg.maxLength,
      energy_j: e0
    };
  }

  // Exact rest: E0 == 0, so nothing moves and every residual is zero.
  function stationaryRun(cfg, start) {
    var run;
    var rows = [];
    for (var index = 0; index < cfg.samples; index++) {
      rows.push({
        time: cfg.duration * index / (cfg.samples - 1), side: cfg.side, state: start
      });
    }
    run = emptyRun(rows.length);
    rows.forEach(function (row, cursor) {
      var shape = kinematics(row.time, row.state, row.side, cfg);
      run.time_s[cursor] = row.time;
      run.length_m[cursor] = row.state[0];
      run.angle_rad[cursor] = row.state[1];
      run.angular_rate_radps[cursor] = row.state[2];
      run.spin_radps[cursor] = row.state[3];
      run.wrap_side[cursor] = row.side;
      run.tension_n[cursor] = shape.tension;
      run.pos_hand[cursor] = shape.posHand;
      run.pos_axle[cursor] = shape.posAxle;
      run.vel_hand[cursor] = shape.velHand;
      run.vel_axle[cursor] = shape.velAxle;
      run.angular_momentum_com_nms[cursor] = angularOf(cfg, shape, row.state[3]);
    });
    run.turnaround = null;
    run.hand_clearance_time_s = null;
    run.tether_slack = false;
    run.slack_time_s = null;
    run.spin_crossed_zero = false;
    run.termination_reason = "stationary";
    run.conservation = {
      linear_momentum_error: 0, angular_momentum_error: 0, energy_error: 0,
      max_jump_displacement_m: 0, within_tolerances: true, energy_j: 0
    };
    return run;
  }

  // Axle centre, tangency point on the axle radius, and the hand, for one sample.
  function axleGeometry(sample, axleRadius) {
    var n = [Math.cos(sample.angle), Math.sin(sample.angle)], tangent = [-n[1], n[0]];
    var offset = [sample.side * axleRadius * tangent[0], sample.side * axleRadius * tangent[1]];
    var axle = sample.axle.slice();
    return {
      axle: axle,
      tangent: [axle[0] + offset[0], axle[1] + offset[1]],
      hand: [axle[0] + sample.length * n[0] + offset[0], axle[1] + sample.length * n[1] + offset[1]],
      side: sample.side,
      length: sample.length,
      axle_radius: axleRadius
    };
  }

  return {
    simulateAxle: simulateAxle,
    axleGeometry: axleGeometry,
    axleRadiusOf: axleRadiusOf,
    TOLERANCES: TOLERANCES
  };
});
