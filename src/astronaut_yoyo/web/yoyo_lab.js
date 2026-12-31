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
  var CLEAR_RADII = 2.0, MAX_STEP_ND = 0.05, MAX_STEPS = 400000, MAX_SAMPLES = 1000000;
  var BISECT_ITERS = 80, MIN_FACTOR = 0.2, MAX_FACTOR = 5.0, SAFETY = 0.9;
  const ERROR_ORDER = 0.2, MAX_BRANCHES = 2;
  var EVENT_KINDS = ["turnaround", "slack"];
  var DIRECTION = { turnaround: 1, slack: -1 };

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
    if (typeof value !== "number" || !isFinite(value) || value % 1 !== 0 || value < 2 || value > MAX_SAMPLES) {
      throw new RangeError(name + " must be an integer in [2, " + MAX_SAMPLES + "], got " + value);
    }
    return value;
  }

  function optional(source, key, fallback) {
    // JSON can encode a nonfinite number as null. Let the numeric validator reject it.
    return source[key] === undefined ? fallback : source[key];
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
    cfg.total = positive("total mass", cfg.massHand + cfg.massAxle);
    // The heavier body's fraction stays in [1/2, 1] even at extreme mass ratios.
    const lighter = Math.min(cfg.massHand, cfg.massAxle);
    const heavier = Math.max(cfg.massHand, cfg.massAxle);
    cfg.mu = positive("reduced mass", lighter * (heavier / cfg.total));
    cfg.tensionMass = effectiveTensionMass(cfg);
    return cfg;
  }

  // Math.log2 can round up to 1024 even for a finite binary64 input.
  function binaryParts(value) {
    const power = Math.min(1023, Math.floor(Math.log2(Math.abs(value))));
    return [value / 2 ** power, power];
  }

  function effectiveTensionMass(cfg) {
    // Match taut_tension: align I and mu*a² before adding, then restore
    // the exponent only after evaluating l*rate²*mu*I/(I + mu*a²).
    const [mass, massExp] = binaryParts(cfg.mu);
    const [arm, armExp] = binaryParts(cfg.axleRadius);
    const [moment, momentExp] = binaryParts(cfg.inertia);
    const loadExp = massExp + 2 * armExp;
    const common = Math.max(momentExp, loadExp);
    const denominator = moment * 2 ** (momentExp - common) +
      mass * arm * arm * 2 ** (loadExp - common);
    return { fraction: mass * moment / denominator, power: massExp + momentExp - common };
  }

  // In units of u = 2^-1074 every finite double is an integer. Keep one
  // extra bit because log2 can round up just below a power of two.
  const UNIT_BITS = 1074n, PRECISION_BITS = 53n;
  function unitsOf(value) {
    if (value === 0) return 0n;
    const [fraction, power] = binaryParts(Math.abs(value));
    return BigInt(fraction * 2 ** Number(PRECISION_BITS)) <<
      (BigInt(power) + UNIT_BITS - PRECISION_BITS);
  }

  function limitTension(length, rate, cfg, upper) {
    // With inputs in units of u, T/u = l*r²*m*I / ((I/u² + m*a²)/u).
    // At the high end use the spacing 2^(1023-52) instead of u.
    const [span, speed, mass, moment, arm] =
      [length, rate, cfg.mu, cfg.inertia, cfg.axleRadius].map(unitsOf);
    const numerator = span * speed ** 2n * mass * moment;
    const divisor = (moment << (2n * UNIT_BITS)) + mass * arm ** 2n;
    const spacingPower = upper ? 1023n - (PRECISION_BITS - 1n) : -UNIT_BITS;
    const denominator = divisor << (2n * UNIT_BITS + spacingPower);
    return roundRatio(numerator, denominator, spacingPower);
  }

  function roundRatio(numerator, denominator, spacingPower) {
    const quotient = numerator / denominator;
    const twiceRemainder = 2n * (numerator % denominator);
    const roundUp = twiceRemainder > denominator ||
      (twiceRemainder === denominator && quotient % 2n === 1n);
    return Number(quotient + (roundUp ? 1n : 0n)) * 2 ** Number(spacingPower);
  }

  function scaledInertia(cfg) {
    // Compute I/(M a²) once per launch. Measured in units u = 2^-1074,
    // the ratio is i/(m*r²*u³). Round once at its binary64 spacing.
    const [inertia, total, radius] = [cfg.inertia, cfg.total, cfg.axleRadius].map(unitsOf);
    const numerator = inertia << (3n * UNIT_BITS);
    const denominator = total * radius ** 2n;
    return roundUnits(numerator, denominator);
  }

  // Round a nonnegative ratio expressed in units of the smallest subnormal.
  function roundUnits(numerator, denominator) {
    const bits = BigInt((numerator / denominator).toString(2).length);
    const shift = bits > PRECISION_BITS ? bits - PRECISION_BITS : 0n;
    return roundRatio(numerator, denominator << shift, shift - UNIT_BITS);
  }

  function tensionOf(length, rate, cfg) {
    if (rate === 0) return 0;
    const [span, spanExp] = binaryParts(length);
    const [speed, speedExp] = binaryParts(rate);
    const fraction = span * speed * speed * cfg.tensionMass.fraction;
    const power = spanExp + 2 * speedExp + cfg.tensionMass.power;
    // Split at normal exponent bounds before checking for boundary loads.
    const shift = Math.max(-1022, Math.min(1023, power));
    const force = (fraction * 2 ** (power - shift)) * 2 ** shift;
    const upper = force >= 0.75 * Number.MAX_VALUE;
    const boundary = force <= 2 ** -1022 || upper;
    return positive("tension", boundary ? limitTension(length, rate, cfg, upper) : force);
  }

  function restEnergy(cfg, length, rate, spin) {
    // A squared length can overflow even at unit tangential speed.
    const radial = cfg.axleRadius * spin;
    const transverse = length * rate;
    return 0.5 * (cfg.mu * (radial * radial + transverse * transverse) +
      cfg.inertia * spin * spin);
  }

  function inboundAtClearance(cfg, state, side) {
    return state[0] === cfg.handClearance && side * state[3] > side * state[2];
  }

  // Nondimensionalisation: length /L, time /(L/v_s), spin a/v_s, as in the
  // Python reference's _integrate_branch scales.
  function scales(cfg, energy, start) {
    const a = cfg.axleRadius;
    const speed = Math.sqrt(positive("launch speed squared", 2 * energy / cfg.total));
    const base = {
      speed: speed,
      time: positive("launch time", cfg.maxLength / speed),
      aNd: a / cfg.maxLength,
      epsN: TOLERANCES.slack * Math.max(cfg.mu * speed * speed / cfg.maxLength,
        cfg.mu * a * cfg.spin * cfg.spin)
    };
    // Neutral motion and immediate clearance need no loaded solver.
    if (cfg.rate === 0 || inboundAtClearance(cfg, start, cfg.side)) return base;
    const muNd = positive("scaled mass", cfg.mu / cfg.total);
    const iNd = positive("scaled inertia", scaledInertia(cfg));
    // Divide both event terms by μV²/L before converting to newtons.
    const arm = positive("scaled radius", base.aNd);
    const spin = Math.abs(a * cfg.spin / speed);
    const ratio = Math.max(1, spin / Math.sqrt(arm));
    return {
      ...base,
      sDen: positive("scaled inertia denominator", iNd / muNd + 1),
      epsT: positive("scaled slack threshold", TOLERANCES.slack * ratio * ratio),
      tensionScale: iNd / (iNd + muNd)
    };
  }

  function toNd(cfg, g, state) {
    return [state[0] / cfg.maxLength, state[1], state[2] * g.time,
      state[3] * cfg.axleRadius / g.speed];
  }

  function toDimensional(cfg, g, nd) {
    const state = [nd[0] * cfg.maxLength, nd[1], nd[2] / g.time,
      nd[3] * g.speed / cfg.axleRadius];
    return state.map(value => finite("dimensional branch state", value));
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

  function firstEvent(step, g) {
    var best = null;
    EVENT_KINDS.forEach(function (kind) {
      // A short rewind can round to full length for the entire excursion.
      if (kind === "turnaround" && (g.analyticExtension || step.k1[0] <= 0)) return;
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

  // With zero tangent rate the line speed is constant in magnitude.
  // Count all travel from launch, including payout on the rewind branch.
  function neutralBranch(cfg, tStart, start, side) {
    const [length, angle] = start;
    const outward = -side * cfg.spin > 0;
    const boundary = outward ? cfg.maxLength : cfg.handClearance;
    const speed = unitsOf(cfg.axleRadius) * unitsOf(cfg.spin);
    const gap = outward ? unitsOf(boundary) - unitsOf(length) :
      unitsOf(length) - unitsOf(boundary);
    if (speed === 0n || gap < 0n || length < cfg.initialLength) {
      throw new RangeError("neutral motion must approach its boundary");
    }
    // a * |omega| * t is in units of u³. Match the distance to that scale.
    const shift = 2n * UNIT_BITS;
    const distance = (unitsOf(length) - unitsOf(cfg.initialLength) + gap) << shift;
    const arrival = firstReached(0, cfg.duration, time => speed * time >= distance);
    const end = arrival ?? cfg.duration;
    const reason = arrival === null ? "horizon" : (outward ? "turnaround" : "hand_clearance");
    let last = boundary;
    if (arrival === null) {
      const remaining = distance - speed * unitsOf(end);
      const position = (unitsOf(boundary) << shift) + (outward ? -remaining : remaining);
      last = tStart === end ? length : roundUnits(position, 1n << shift);
    }
    const times = uniformGrid(cfg, tStart, end);
    const states = uniformGrid(cfg, length, last).map(value => [value, angle, 0, cfg.spin]);
    return { times, states, end, reason, slackTime: null };
  }

  // Python integrates on absolute scaled times. A relative step is usable
  // only if both clocks distinguish its endpoints.
  function solverSpan(start, horizon, scale) {
    finite("solver span", start);
    finite("solver span", horizon);
    positive("solver span", scale);
    if (start < 0 || start > horizon) {
      throw new RangeError("solver span requires valid times and a positive scale");
    }
    const first = start / scale;
    const last = finite("solver span", horizon / scale);
    if ((start > 0 && first === 0) || (start !== horizon && first >= last)) {
      throw new RangeError("solver span cannot represent the observation interval");
    }
    return start === horizon ? 0 : positive("solver span", (horizon - start) / scale);
  }

  // Nonnegative doubles sort in unsigned bit order. Return the first
  // representable time at or past the root, including the closed horizon.
  function firstReached(start, stop, reached) {
    if (reached(0n)) return start;
    const origin = unitsOf(start);
    if (!reached(unitsOf(stop) - origin)) return null;
    const times = new Float64Array([start || 0, stop]);
    const bits = new BigUint64Array(times.buffer);
    let lower = bits[0], upper = bits[1];
    while (upper - lower > 1n) {
      bits[0] = (lower + upper) / 2n;
      if (reached(unitsOf(times[0]) - origin)) upper = bits[0];
      else lower = bits[0];
    }
    bits[0] = upper;
    return times[0];
  }

  function launchTerms(cfg) {
    const signed = value => value < 0 ? -unitsOf(value) : unitsOf(value);
    const [initial, arm, mass, moment, spin, rate] = [
      cfg.initialLength, cfg.axleRadius, cfg.mu, cfg.inertia, cfg.spin, cfg.rate
    ].map(signed);
    // In units u = 2^-1074, inertia is in u³. Keep its factor in the
    // numerators of C and D to retain the sign at adjacent launch rates.
    const inertia = (moment << (2n * UNIT_BITS)) + mass * arm ** 2n;
    const curvature = arm ** 2n * (inertia * spin ** 2n + mass * (initial * rate) ** 2n);
    return { initial, radial: initial * arm * (spin - rate), inertia, curvature };
  }

  // Select the nearer adjacent binary64 length by comparing the exact
  // square of their midpoint. Even a finite length can have an infinite square.
  // Compare four times each trial square so half-unit midpoints stay integral.
  function nearestLength(compare, maximum) {
    const upper = firstReached(0, maximum, value => compare(4n * value ** 2n) >= 0n);
    if (upper === null || upper === 0) {
      throw new RangeError("invalid squared length at the horizon");
    }
    const value = new Float64Array([upper]);
    const bits = new BigUint64Array(value.buffer);
    bits[0] -= 1n;
    const lower = value[0];
    const difference = compare((unitsOf(lower) + unitsOf(upper)) ** 2n);
    return difference > 0n || (difference === 0n && bits[0] % 2n === 0n) ? lower : upper;
  }

  function extensionTerms(cfg) {
    const { initial, radial, inertia, curvature } = launchTerms(cfg);
    // Align l0², 2 l0 l0' t and C t² in units of u⁹ including inertia.
    const scale = inertia << (4n * UNIT_BITS);
    const constant = initial ** 2n * scale;
    const offset = -BigInt(cfg.side) * radial * inertia << (2n * UNIT_BITS);
    const limit = unitsOf(cfg.maxLength) ** 2n * scale;
    return { constant, offset, curvature, limit, scale };
  }

  function launchExtension(cfg) {
    const { constant, offset, curvature, limit, scale } = extensionTerms(cfg);
    const linear = 2n * offset;
    const squared = time => constant + time * (linear + curvature * time);
    // An inward launch at L must ignore the root at zero.
    const arrival = firstReached(0, cfg.duration, time => time > 0n && squared(time) >= limit);
    if (arrival !== null) return { arrival, length: cfg.maxLength };
    const final = 4n * squared(unitsOf(cfg.duration));
    return { arrival, length: nearestLength(trial => trial * scale - final, cfg.maxLength) };
  }

  // Sign of target - 4(√peak - √clockSq)². Square only when the
  // remainder and 8 clock √peak have the same sign.
  function compareSquare(peak, clockSq, target) {
    const remainder = 4n * (peak + clockSq) - target;
    return remainder < 0n ? -remainder : 64n * peak * clockSq - remainder ** 2n;
  }

  function rewindExtension(cfg) {
    const { constant, offset, curvature, limit, scale } = extensionTerms(cfg);
    const discriminant = offset ** 2n + curvature * (limit - constant);
    // The jump subtracts 2√D from l l'. The second outward crossing
    // therefore occurs at Ct + offset = 3√D on the original launch clock.
    const arrival = firstReached(0, cfg.duration, time => {
      const clock = curvature * time + offset;
      return clock >= 0n && clock ** 2n >= 9n * discriminant;
    });
    if (arrival !== null) return { arrival, length: cfg.maxLength };
    const clockSq = (curvature * unitsOf(cfg.duration) + offset) ** 2n;
    const length = nearestLength(trial => {
      const target = 4n * discriminant + curvature * (trial * scale - 4n * limit);
      return compareSquare(4n * discriminant, clockSq, target);
    }, cfg.maxLength);
    return { arrival, length };
  }

  // As in _clearance.py, (l²)'' = 2C. The jump preserves the discriminant
  // D = (l l')² - C (l² - 4a²). A tangency has no descending crossing.
  function inboundClearance(cfg, start, length) {
    const { initial, radial, inertia, curvature } = launchTerms(cfg);
    const limit = unitsOf(cfg.handClearance) ** 2n;
    const discriminant = inertia * radial ** 2n -
      curvature * (initial ** 2n - limit);
    if (discriminant <= 0n) return { arrival: null, length: null };
    // On descent l l' = clock - √peak. After a payout the clock includes
    // |l0 l0'| and peak = 4 D(L). Never start from rounded turnaround time.
    // Clock includes inertia in units u^8, so align D with clock² in u^16.
    const scale = inertia << (4n * UNIT_BITS);
    const offset = start === 0 ? 0n :
      (radial < 0n ? -radial : radial) * inertia << (2n * UNIT_BITS);
    const peak = scale * (start === 0 ? inertia * radial ** 2n :
      4n * (discriminant + curvature * (unitsOf(length) ** 2n - limit)));
    function compare(clockSq, trial) {
      const target = (4n * discriminant + curvature * (trial - 4n * limit)) * scale;
      return compareSquare(peak, clockSq, target);
    }
    const arrival = firstReached(0, cfg.duration, time => {
      const clockSq = (curvature * time + offset) ** 2n;
      return clockSq >= peak || compare(clockSq, 4n * limit) >= 0n;
    });
    if (arrival !== null) return { arrival, length: null };
    const clockSq = (curvature * unitsOf(cfg.duration) + offset) ** 2n;
    return { arrival, length: nearestLength(trial => compare(clockSq, trial), length) };
  }

  // Integrate one smooth taut branch to its first terminal event, then resample
  // it on a uniform grid through cubic Hermite dense output.
  function integrateBranch(cfg, g, tStart, start, side) {
    if (cfg.rate === 0) return neutralBranch(cfg, tStart, start, side);
    const inbound = inboundAtClearance(cfg, start, side);
    const launch = tStart === 0 && side === cfg.side;
    const returning = !launch && start[0] === cfg.maxLength;
    let span, clearance = null, extension = null, lastLength = null;
    if (inbound) {
      finite("solver span", cfg.duration);
      span = solverSpan(tStart, tStart, g.time);
      finite("solver span", cfg.duration / g.time);
      if (tStart > cfg.duration) {
        throw new RangeError("solver span requires valid times and a positive scale");
      }
    } else {
      span = solverSpan(tStart, cfg.duration, g.time);
      if (side * start[3] > side * start[2]) {
        ({ arrival: clearance, length: lastLength } = inboundClearance(cfg, tStart, start[0]));
        if (clearance !== null) span = solverSpan(tStart, clearance, g.time);
      }
      if ((launch || returning) && clearance === null && lastLength === null) {
        extension = launch ? launchExtension(cfg) : rewindExtension(cfg);
        if (returning && extension.arrival !== null && extension.arrival <= tStart) {
          throw new RangeError("cannot resolve consecutive extension times");
        }
        lastLength = extension.length;
        if (extension.arrival !== null) span = solverSpan(tStart, extension.arrival, g.time);
      }
    }
    g = { ...g, analyticExtension: launch || returning };
    const steps = [];
    let nd = toNd(cfg, g, start);
    let local = 0, h = Math.min(0.01, span / 100, MAX_STEP_ND);
    let guard = 0, attempt, hit, landed;
    let reason = inbound ? "hand_clearance" : "horizon";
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
      hit = firstEvent(attempt, g);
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
      break;
    }
    // As in Python, an event at the last absolute solver knot has no
    // remaining rewind interval, even if conversion loses one ULP in SI.
    const stop = reason === "horizon"
      ? cfg.duration : Math.min(cfg.duration, tStart + local * g.time);
    let end = !inbound && reason !== "slack" && stop / g.time >= cfg.duration / g.time
      ? cfg.duration : stop;
    if (reason === "horizon" && clearance !== null) {
      reason = "hand_clearance";
      end = clearance;
    } else if (reason === "horizon" && extension && extension.arrival !== null) {
      reason = "turnaround";
      if (returning || extension.arrival / g.time !== cfg.duration / g.time) end = extension.arrival;
    }
    // Preserve the SI boundary state, including an immediate clearance stop.
    const states = resampleStates(cfg.samples, steps, { end: local, final: nd }, { side, g })
      .map((sample, index) => index === 0 || !steps.length
        ? start.slice() : toDimensional(cfg, g, sample));
    if (reason === "hand_clearance") states[states.length - 1][0] = cfg.handClearance;
    if (lastLength !== null && reason !== "slack") states[states.length - 1][0] = lastLength;
    const slackTime = reason === "slack" ? end : null;
    return { times: uniformGrid(cfg, tStart, end), states, end, reason, slackTime };
  }

  function uniformGrid(cfg, start, end) {
    const values = [];
    for (let index = 0; index < cfg.samples; index++) {
      const fraction = index / (cfg.samples - 1);
      values.push(fraction === 1 ? end : start + (end - start) * fraction);
    }
    return values;
  }

  // Interpolation error is fourth order in interval width. Split a sampled
  // step at a DP5 midpoint, retaining the accepted endpoint and its derivative
  // so refinement cannot move an event or feed back into the next step.
  function sampleStep(step, tau, branch) {
    if (tau <= 0) return step.start.slice();
    if (tau >= 1) return step.next.slice();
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

  function comKinematics(state, side, cfg) {
    const length = state[0], angle = state[1], rate = state[2], spin = state[3], a = cfg.axleRadius;
    const n = [Math.cos(angle), Math.sin(angle)], tangent = [-n[1], n[0]];
    const rel = [length * n[0] + side * a * tangent[0], length * n[1] + side * a * tangent[1]];
    const relVel = [-side * a * spin * n[0] + length * rate * tangent[0],
      -side * a * spin * n[1] + length * rate * tangent[1]];
    const handShare = cfg.massAxle / cfg.total, axleShare = cfg.massHand / cfg.total;
    // Evaluate r × v in the tangent frame before rotation can perturb cancellation.
    const orbital = length * (length * rate) + a * (a * spin);
    return {
      angularMomentum: finite("angular momentum", cfg.mu * orbital + cfg.inertia * spin),
      relVel: relVel,
      posHand: [handShare * rel[0], handShare * rel[1]],
      posAxle: [-axleShare * rel[0], -axleShare * rel[1]],
      velHand: [handShare * relVel[0], handShare * relVel[1]],
      velAxle: [-axleShare * relVel[0], -axleShare * relVel[1]],
      tension: tensionOf(length, rate, cfg)
    };
  }

  // Keep the same barycentric samples for impulse and momentum diagnostics.
  // A large common offset would erase small differences after rounding.
  function recordWorldMotion(run, index, shape, drift) {
    const centre = drift.map(speed => speed * run.time_s[index]);
    const translate = (values, delta) =>
      values.map((value, axis) => finite("world coordinate", value + delta[axis]));
    run.pos_hand[index] = translate(shape.posHand, centre);
    run.pos_axle[index] = translate(shape.posAxle, centre);
    run.vel_hand[index] = translate(shape.velHand, drift);
    run.vel_axle[index] = translate(shape.velAxle, drift);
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
    // The attachment is defined at full extension: snap the root-finder's
    // residual so both body positions are continuous to machine precision.
    state[0] = cfg.maxLength;
    const near = comKinematics(state, side, cfg);
    const before = impactComponents(cfg, state, side);
    positive("outward v_r", before.radial);
    const sideAfter = -side, angleAfter = state[1] + 2 * side * Math.atan2(cfg.axleRadius, cfg.maxLength);
    // The central impulse preserves r × v = L² theta' + a² omega and spin.
    // Reprojecting Cartesian velocity can introduce rotation into a neutral rewind.
    const after = [cfg.maxLength, angleAfter, state[2], state[3]];
    const far = comKinematics(after, sideAfter, cfg);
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

  function kineticOf(cfg, near, spin) {
    var speedSquared = near.relVel[0] * near.relVel[0] + near.relVel[1] * near.relVel[1];
    return 0.5 * (cfg.mu * speedSquared + cfg.inertia * spin * spin);
  }

  function simulateAxle(p) {
    var cfg = config(p);
    var start = [cfg.initialLength, cfg.angle, cfg.rate, cfg.spin];
    if (cfg.spin === 0 && cfg.rate === 0) return stationaryRun(cfg, start);
    const energy = positive("launch energy", restEnergy(cfg, cfg.initialLength, cfg.rate, cfg.spin));
    const g = scales(cfg, energy, start), segments = [];
    let turn = null;
    var outcome = { reason: "horizon", time: null, slack: null };
    var current = start, side = cfg.side, time = 0, pass;
    for (pass = 0; pass < MAX_BRANCHES; pass++) {
      var tension = tensionOf(current[0], current[2], cfg);
      if (tension < -g.epsN) {
        segments.push(point(time, current, side));
        outcome = { reason: "slack", time: null, slack: time };
        break;
      }
      const atMax = current[0] === cfg.maxLength;
      if (turn === null && atMax && -side * cfg.axleRadius * (current[3] - current[2]) > 0) {
        segments.push(point(time, current, side));
        const early = turnaround(cfg, time, current, side);
        current = early.state;
        side = early.side;
        turn = early.event;
        continue;
      }
      var branch = integrateBranch(cfg, g, time, current, side);
      segments.push({ times: branch.times, states: branch.states, sides: side });
      time = branch.end;
      current = branch.states[branch.states.length - 1];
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
    return buildRun(cfg, segments, turn, outcome);
  }

  function point(time, state, side) {
    return { times: [time], states: [state], sides: side };
  }

  function buildRun(cfg, segments, turn, outcome) {
    var rows = flatten(segments), run = emptyRun(rows.length);
    var near = [], e0 = null, first = null;
    rows.forEach(function (row, index) {
      const state = row.state, shape = comKinematics(state, row.side, cfg);
      near.push(shape);
      run.time_s[index] = row.time;
      run.length_m[index] = state[0];
      run.angle_rad[index] = state[1];
      run.angular_rate_radps[index] = state[2];
      run.spin_radps[index] = state[3];
      run.wrap_side[index] = row.side;
      run.tension_n[index] = shape.tension;
      recordWorldMotion(run, index, shape, cfg.drift);
      run.angular_momentum_com_nms[index] = shape.angularMomentum;
      if (index === 0) {
        e0 = kineticOf(cfg, shape, state[3]);
        first = { momentum: momentumOf(cfg, shape), angular: run.angular_momentum_com_nms[0] };
      }
    });
    run.turnaround = turn;
    run.hand_clearance_time_s = outcome.reason === "hand_clearance" ? outcome.time : null;
    run.tether_slack = outcome.reason === "slack";
    run.slack_time_s = outcome.slack;
    // Torque has one sign per branch. Allow spin-up from zero, then
    // compare signs directly because products of tiny spins can underflow.
    run.spin_crossed_zero = run.spin_radps.some((spin, index, spins) =>
      index > 0 && spins[index - 1] !== 0 && Math.sign(spin) !== Math.sign(spins[index - 1]));
    run.termination_reason = outcome.reason;
    run.conservation = conservation(cfg, run.spin_radps, near, turn, e0, first);
    return run;
  }

  function flatten(segments) {
    var rows = [];
    segments.forEach(function (segment) {
      segment.times.forEach(function (time, index) {
        rows.push({ time: time, state: segment.states[index], side: segment.sides });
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
    const residual = { linear: 0, angular: 0, energy: 0 };
    let distance = 0;
    if (e0 > 0) {
      const momentumScale = cfg.total * Math.sqrt(2 * e0 / cfg.total);
      const angularScale = positive("angular scale", momentumScale * cfg.maxLength);
      for (let index = 1; index < near.length; index++) {
        const momentum = momentumOf(cfg, near[index]);
        distance = Math.max(distance, Math.hypot(momentum[0] - first.momentum[0],
          momentum[1] - first.momentum[1]));
        residual.angular = Math.max(residual.angular,
          Math.abs(near[index].angularMomentum - first.angular) / angularScale);
        residual.energy = Math.max(residual.energy,
          Math.abs(kineticOf(cfg, near[index], spins[index]) - e0) / e0);
      }
      residual.linear = distance / momentumScale;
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

  function stationaryRun(cfg, start) {
    const times = uniformGrid(cfg, 0, cfg.duration);
    const segment = { times, states: times.map(() => start), sides: cfg.side };
    return buildRun(cfg, [segment], null, { reason: "stationary", slack: null });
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
