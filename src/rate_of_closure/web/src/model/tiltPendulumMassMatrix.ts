// Match the SI limits in shared/python/plane_tilts/pendulum_invariant_gate.py.
const MIN_DETERMINANT_KG2_M4 = 1e-12;
const MAX_CONDITION_NUMBER = 1e8;

/**
 * Require a finite, positive definite and well-conditioned planar mass matrix.
 * The reference uses absolute link angles. Changing to a relative wrist angle
 * preserves the determinant but changes the eigenvalues and condition number.
 */
export function requireTiltMassMatrix(m11: number, m12: number, m22: number): void {
  const determinant = m11 * m22 - m12 * m12;
  if (!Number.isFinite(determinant) || determinant <= MIN_DETERMINANT_KG2_M4) {
    throw new RangeError("singular tilt-coupled double-pendulum mass matrix");
  }
  const largest = (m11 + m22) / 2 + Math.hypot((m11 - m22) / 2, m12);
  // Subtracting the spectral spread from the half-trace loses precision near singularity.
  const smallest = determinant / largest;
  if (!(smallest > 0 && largest / smallest <= MAX_CONDITION_NUMBER)) {
    throw new RangeError("ill-conditioned tilt-coupled double-pendulum mass matrix");
  }
}
