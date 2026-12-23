# Screw-Axis Analysis and Motion Glyphs

## Purpose

The Rate of Closure workbench uses instantaneous screw theory to explain how a
club or an articulated joint moves through three-dimensional space. A screw axis
is not an extra fitted golf variable. It is a geometric decomposition of the
same rigid-body angular and linear velocity already produced by the simulation.
The implementation follows the twist and screw-axis convention described in
Lynch and Park's *Modern Robotics*, Chapter 3.3.2 ([Northwestern video and
transcript](https://modernrobotics.northwestern.edu/nu-gm-book-resource/3-3-2-twists-part-1-of-2/),
[book preprint](https://hades.mech.northwestern.edu/images/7/7f/MR.pdf)).

## Frame and Twist Contract

All displayed values use the app/world frame:

- `x`: toward the target;
- `y`: up;
- `z`: right of the target line when looking downrange.

At a named reference point \(P\), the sampled twist is

\[
\mathcal{V}_P = (\boldsymbol{\omega}, \mathbf{v}_P),
\]

where \(\boldsymbol{\omega}\) is in rad/s and \(\mathbf{v}_P\) is the linear
velocity at \(P\) in m/s. This reference-point convention must not be confused
with a spatial twist whose linear term is defined at the world origin.

For \(\lVert\boldsymbol{\omega}\rVert > 0\), the finite instantaneous screw is

\[
\hat{\mathbf{s}} = \frac{\boldsymbol{\omega}}{\lVert\boldsymbol{\omega}\rVert},
\qquad
h = \frac{\boldsymbol{\omega}\cdot\mathbf{v}_P}
         {\lVert\boldsymbol{\omega}\rVert^2},
\]

\[
\mathbf{q} = \mathbf{P} +
\frac{\boldsymbol{\omega}\times\mathbf{v}_P}
     {\lVert\boldsymbol{\omega}\rVert^2}.
\]

Here \(\mathbf{q}\) is the closest point on the axis to \(P\), \(h\) is pitch
in m/rad, and the signed axial speed is
\(h\lVert\boldsymbol{\omega}\rVert\). The reference velocity is reconstructed
exactly as

\[
\mathbf{v}_P =
\underbrace{\boldsymbol{\omega}\times(\mathbf{P}-\mathbf{q})}_{\text{orbital}}
+
\underbrace{h\boldsymbol{\omega}}_{\text{axial}}.
\]

The software reports the numerical norm of the reconstruction error. A finite
axis is invariant to the chosen point on the same rigid body; only the named
point's radius and velocity change.

## Degenerate Motion States

The interface deliberately distinguishes three states:

1. **Finite Screw:** nonzero angular velocity; axis point, pitch, radius, and
   helical glyph are defined.
2. **Pure Translation:** zero angular velocity and nonzero linear velocity; the
   screw axis is at infinity. The scene draws a translation arrow and never a
   finite axis.
3. **Stationary:** both velocities are zero; no instantaneous axis exists.

This distinction prevents the visually attractive but physically incorrect
practice of drawing an arbitrary axis during straight translation or rest.

## Graphic Legend

- **Magenta main line and tip:** the directed instantaneous screw axis. The tip
  follows the right-hand-rule direction of \(\boldsymbol{\omega}\).
- **Orange wrapped curve:** a bounded engineering helix. Its handedness shows
  rotational direction. Its axial length grows monotonically with angular rate
  but is capped by the current swing-scale scene; it is an explanatory glyph,
  not a literal material trajectory.
- **Cyan dotted radius:** \(R_{ISA}\), from the selected reference point to the
  closest point on the axis.
- **White/purple skeleton:** physical segment geometry sampled from the same
  integrated joint state used by the clubhead path.

The glyph radius and displayed axis length are normalized for readability.
Numerical rate, pitch, axial speed, and \(R_{ISA}\) in the adjacent readout are
the quantitative values; screen length must not be measured as data.

## Club and Joint Views

**Club** uses the simulator's directly sampled club pose, angular velocity, and
reference-point velocity. It applies to every selected club specification,
including wedges, because screw geometry depends on the sampled rigid-body
motion rather than the head category.

**Joint** views reconstruct the instantaneous angular velocity of each sampled
link from its direction derivative. A joint's relative angular velocity is the
distal link angular velocity minus the proximal link angular velocity. Its
contribution at the clubhead is

\[
\mathbf{v}_{P,j} = \boldsymbol{\omega}_j \times
(\mathbf{P}-\mathbf{q}_j).
\]

The sum is compared with the numerical clubhead endpoint velocity, and the
residual is displayed. This residual exposes sampling, numerical differentiation,
base-motion, or model-contract disagreement rather than hiding it.

## Delivery Projections

Total, orbital, axial, and joint-contribution velocities can be projected onto
named unit directions using \(v_d=\mathbf{v}\cdot\hat{\mathbf{d}}\). The UI
reports target-line, vertical/AoA, lateral/path, and nominal face-normal
projections. It also reports the exact direction angles of the selected velocity:

\[
\mathrm{AoA}=\operatorname{atan2}(v_y,\sqrt{v_x^2+v_z^2}),
\qquad
\mathrm{Path}=\operatorname{atan2}(v_z,v_x).
\]

Orbital and axial vectors are additive; their AoA and path angles are not.
Component direction angles therefore remain labeled as diagnostics rather than
being summed into a fabricated total angle.

## Convention Audit and Golden Fixture

Issue #6392 audited the Python reference kernel
`src/rate_of_closure/simulation/screw_analysis.py` against the web kernel
`src/rate_of_closure/web/src/model/screwAnalysis.ts`. The shared fixture
`src/rate_of_closure/web/src/model/__fixtures__/screw_axis_golden_v1.json`
pins the convention and the expected outputs. Two suites recompute every case
against it with an absolute tolerance of \(10^{-9}\):
`tests/rate_of_closure/test_screw_axis_golden.py` (pytest) and
`src/rate_of_closure/web/src/model/screwAnalysis.golden.test.ts` (vitest). A
change on either side that moves a stored value fails its suite.

The two kernels agree on every item in this table:

| Item | Shared convention |
| --- | --- |
| Frame | Right-handed; `x` target, `y` up, `z` right of target |
| Twist layout | `[omega_x, omega_y, omega_z, v_ref_x, v_ref_y, v_ref_z]` |
| Linear term | Velocity of the named reference point, not the spatial origin |
| Units | rad/s, m/s, m, and m/rad for pitch |
| Pitch sign | \(h=\boldsymbol{\omega}\cdot\mathbf{v}_P/\lVert\boldsymbol{\omega}\rVert^2\); positive is right-handed |
| Axis point | \(\mathbf{q}=\mathbf{P}+\boldsymbol{\omega}\times\mathbf{v}_P/\lVert\boldsymbol{\omega}\rVert^2\) |
| Degenerate states | \(\lVert\boldsymbol{\omega}\rVert\le10^{-10}\) is translation or stationary, with no axis point, pitch or radius |
| Default projections | `target` \((1,0,0)\), `vertical` \((0,1,0)\), `lateral` \((0,0,1)\) |
| Glyph | 96 helix points; the basis seed is the axis component of smallest magnitude, and the first index wins ties; handedness is the sign of the largest-magnitude \(\boldsymbol{\omega}\) component |

The fixture covers these twist cases:

- a general finite screw;
- a zero-pitch rotation about \(-z\);
- a left-handed glyph;
- a pure translation;
- a sub-threshold angular rate that must classify as translation;
- a stationary state.

It also covers one planar two-link joint case.

The audit found these divergences. They are recorded here, not changed:

1. **Joint derivatives at endpoints and non-uniform samples.** Python uses
   `numpy.gradient(..., edge_order=2)`: second-order one-sided at the ends and
   a spacing-weighted central difference inside. TypeScript `jointMotionAt`
   uses a plain secant: first-order at the ends, and unweighted inside when the
   spacing is non-uniform. The two agree only at uniformly spaced interior
   samples, so the joint golden case is pinned there.
2. **Input validation.** Python rejects non-finite joint positions or times,
   duplicate joint IDs and blank projection names. TypeScript `jointMotionAt`
   and `projectMotion` do not reject them. A non-finite position propagates as
   `NaN`.
3. **Reconstruction postcondition.** Python raises when the orbital plus axial
   reconstruction residual exceeds \(10^{-9}\) m/s. TypeScript only reports
   the residual.
4. **Joint API shape.** Python returns the whole series. TypeScript evaluates
   one instant and rounds and clamps the requested index.

Resolving these belongs to the pure-kernel step of the Screw Axis Lab epic
(#6393), not to this fixture.

### Pure Kernel and v1 Lab (#6393)

`src/rate_of_closure/web/src/model/screwAxisKernel.ts` closes those
divergences on the web side. It makes seven accuracy and contract fixes:

1. Endpoint joint derivatives are second-order one-sided, as
   `numpy.gradient(edge_order=2)`.
2. Interior derivatives on non-uniform samples use the spacing-weighted central
   difference.
3. Non-finite times and joint positions are rejected.
4. Duplicate joint IDs are rejected.
5. Blank projection names are rejected.
6. A finite screw whose orbital plus axial split misses the reference velocity
   by more than \(10^{-9}\) m/s throws, as the Python postcondition does.
7. A joint sample index must be an in-range integer; it is no longer rounded
   and clamped silently.

`jointMotionSeries` returns the whole series, as `analyze_joint_motion` does.
The fixture `screw_axis_kernel_v1.json` holds a non-uniformly sampled
three-joint series from the Python reference. `screwAxisKernel.test.ts` matches
it at every sample, endpoints included, and
`tests/rate_of_closure/test_screw_axis_kernel_fixture.py` keeps it equal to
the Python output. The swing
overlay reads one sample at a time through `jointMotionAtSample`, which runs the
same kernel on the three-sample derivative stencil, so its joint readouts match
Python at the first and last samples too. The legacy `jointMotionAt` has no
production caller left; it stays only as the audit's comparison baseline.

The seven accuracy corrections are pinned one test per correction by
`tests/rate_of_closure/test_screw_axis_accuracy_contract_6393.py`, each with
its own tolerance and a comment naming the error it absorbs. The same module
pins the trace of an off-axis body point:
`rate_of_closure.screw_axis_kernel_ref.analyze_body_point_path` classifies the
path as `curtate`, `cycloid` or `prolate` by comparing the tracer radius with
the moving-axode radius `d`, using the owner-approved tracer radii `0.5d`, `d`
and `1.5d`, and names a point on a non-translating axis `helix` and a point at or
near the translating axis `straight-line` -- "near" being the tolerance band
`r <= eps_rel * d`, discussed below.

Those names belong to two different constructions, and this section keeps them
apart because they are not interchangeable.

**A fixed screw.** Hold one twist constant in a specified spatial frame: the
frame the measurement is referred to, with its origin at the centre of mass and
the screw axis through `offset_from_com_m` along the unit `axis_hat`. Every
material point then moves on a circle or a helix about that axis, and at swept
angle `theta` it sits at

    p(theta) = q + Rot(axis_hat, theta) (p0 - q) + h * theta * axis_hat

so its perpendicular distance to the axis stays fixed and it rises one lead per
turn. A zero-pitch screw gives a circle, which is the helix's limit -- the same
curve with no rise, not a trochoid that degenerates into it -- and a screw of
zero rotation gives a straight line along the axis. No fixed screw traces a
rolling-axis trochoid, because its axis does not move.
`rate_of_closure.screw_axis_kernel_ref.fixed_screw_point_path` returns that
path, and `tests/rate_of_closure/test_screw_axis_fixed_screw_path_6393.py`
checks it against the closed form above: the sampled positions themselves, the
invariant perpendicular radius, the one-pitch-per-radian rise, and the helix
chord law `sqrt((2 r sin(dtheta/2))**2 + (h dtheta)**2)` for every pair of
samples. That check is arithmetic, not a reading of the classifier's label.

**The trochoid family.** A trochoid needs a second, different construction: the
axis translates sideways at `v_perp` under an explicit roll-to-translation
relation -- the no-slip roll of a cylinder of radius `d` on a plane,
`|v_perp| = omega * d`, one circumference travelled per turn -- while the body
spins at `omega`. A point at radius `r` from that translating axis then traces a
curtate (`r < d`), cycloid (`r = d`) or prolate (`r > d`) trochoid, and
`BodyPointPath.radial_ratio` is that `r/d`. The `d` comes from the measured
twist; the roll is prescribed on top of it, in the plane perpendicular to the
axis. A point exactly on the translating axis rides it along a `straight-line`,
and so does any point inside `eps_rel * d` of it, which is an approximation and
not a second geometric fact. The producer takes `eps_rel` from
`ThresholdConfig`, the same relative threshold that decides the degeneracy of the
twist (`1e-9` by default), so the label claims only that the point's departure
from the line -- `2 * radius` peak to peak, with `omega * radius` of planar speed
modulation -- is below what the model resolves. At the default that is under a
nanometre for each metre of rolling radius, far below the simulator's 1 ms sample
grid, and it stops being a usable statement of position as soon as the reader
needs `eps_rel * d` detail: a cusp, a contact, or a tracer radius measured on the
body. `BodyPointPath.radial_ratio` therefore keeps the measured `r/d` through that
band instead of reporting the threshold as if it were the radius, so the size of
the approximation stays visible to whoever reads the label.

Both are modelled illustrations, and neither is a measurement: no observed
trajectory is compared with either. What `analyze_com_twist_checked` reports is
the instantaneous centre-of-mass twist, a single sample of a motion that drifts
continuously, and `BodyPointPath.instantaneous_motion` carries that twist's own
name so the path and the twist cannot be read as one claim. They diverge at zero
radius with zero pitch, where the body spins about an axis through the point: the
twist is `pure-rotation` while `curve` reads `point`, nothing moves, and no
family that needs the axis to translate or roll describes that motion.

The twist state is validated in full before any kind is branched on: a negative
or non-finite radius or axis offset, a boolean, a missing, non-finite or boolean
screw pitch, an offset or pitch that the kind cannot carry, an axis origin with no
representable length, or an offset that is not perpendicular to the direction it
is measured against, raises `ScrewKernelContractError` with its own code instead of
selecting a path. The last two are not the same check seen twice. Every component of
`offset_from_com_m` can be finite while its length is not -- `hypot` scales its sum,
but a vector longer than the largest double has no float64 result -- and an
infinite length makes the comparison's tolerance infinite, so the difference of the
two offset fields is never greater than it and a disagreement that cannot be
measured would read as agreement. The length is therefore validated before it is
compared, and a non-finite one is a typed failure rather than a large value. The
perpendicularity guard is separate because a magnitude cannot see a direction:
tilting a unit `axis_hat`, or sliding the origin along the axis, leaves
`offset_d_m` equal to `|offset_from_com_m|` while the pair now names an axis the
producer's cross product could not have produced.
`tests/rate_of_closure/test_screw_axis_numeric_seams_6393.py` pins all four of
these, with a control that keeps a large-but-representable origin admissible so the
guard cannot pass by refusing every big number. The web
mirror is `analyzeBodyPointPath` in `screwBodyPointPath.ts`. The fixture
`screw_axis_tracer_v1.json` holds both languages to the same curve names and
ratios: `test_screw_tracer_path_parity_6391.py` checks the Python side and
`screwBodyPointPath.test.ts` checks the web side.

The v1 lab, `ScrewAxisLabPanel`, sits under the Plane Tilts card in the
simulation view whenever the screw axis is shown. It takes an angular
velocity, a COM velocity and a tracer radius, or loads a scripted throw. It
reports:

- the motion kind, axis direction, offset from the COM, pitch and lead;
- the tracer's curve name, with its ratio `r/d` when the axis translates;
- the scale-aware thresholds that decided the motion kind;
- the finite helical axis over a quarter turn, on demand.

Invalid input is shown as an error message, not as `NaN`.

## Limitations

- The result is instantaneous and inherits the simulator's rigid-body and joint
  model assumptions; it does not prove causality in a measured golfer.
- Joint reconstruction assumes revolute links represented by nonzero sampled
  segment vectors. Translating base joints require an additional base-motion
  term.
- Numerical joint derivatives are most reliable on the simulator's uniform
  1 ms grid. The residual should be inspected before interpreting small
  differences.
- The nominal face-normal direction uses the configured loft and square-face
  delivery convention. Face curvature and local strike normals belong to the
  impact model and should be selected explicitly for off-center contact studies.
- Near-zero angular rates make a finite ISA ill-conditioned; such samples are
  classified by the documented tolerance instead of amplifying noise.

Implementation and delivery are tracked in
[Tools issue #4168](https://github.com/D-sorganization/Tools/issues/4168).
