"""REST adapter for the two-stage PSA algebraic mass balance."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from shared.python.sidekick.process_calculators.psa_package.psa_model import (
    DEFAULT_COMPONENTS,
    ComponentData,
    PSAModel,
    PSAResults,
    get_flammability_status,
)

from ..contracts.psa_mass_balance import (
    PSAMassBalanceRequest,
    PSAMassBalanceResponse,
)

router = APIRouter(prefix="/api/calc/psa-mass-balance", tags=["psa-mass-balance"])


def _is_finite(value: float) -> bool:
    """Return whether a metric is a real number (NaN and inf fail closed)."""
    return value == value and abs(value) != float("inf")


def _components(request: PSAMassBalanceRequest) -> list[ComponentData]:
    """Use the Excel slate when the caller omits a component list."""
    if request.components is None:
        return list(DEFAULT_COMPONENTS)
    built: list[ComponentData] = []
    for item in request.components:
        built.append(
            {
                "name": item.name,
                "feed_pct": item.feed_pct,
                "stage1_removal_pct": item.stage1_removal_pct,
                "stage2_removal_pct": item.stage2_removal_pct,
            }
        )
    return built


def _assert_nonsingular(
    components: list[ComponentData],
    *,
    tail_recycle: float,
    product_recycle: float,
) -> None:
    """Reject a recycle pair that zeros the algebraic mixed-feed denominator.

    The model solves ``M = F / [1 - (1-R1)(R2*r_tail + (1-R2)*r_prod)]``.
    A zero denominator is not a physical balance, and evaluating it warns
    and returns non-finite flows.
    """
    for item in components:
        stage1_kept = 1.0 - item["stage1_removal_pct"] / 100.0
        stage2_removed = item["stage2_removal_pct"] / 100.0
        recycled = stage2_removed * tail_recycle + (1.0 - stage2_removed) * (
            product_recycle
        )
        if stage1_kept * recycled == 1.0:
            raise ValueError("PSA mass balance is singular for these recycle fractions")


def _solve(request: PSAMassBalanceRequest) -> PSAResults:
    """Run the canonical PSA model. Raises if the engine rejects the slate."""
    components = _components(request)
    _assert_nonsingular(
        components,
        tail_recycle=request.s2_tail_recycle_frac,
        product_recycle=request.product_recycle_frac,
    )
    model = PSAModel(
        total_feed_scfm=request.total_feed_scfm,
        s2_tail_recycle_frac=request.s2_tail_recycle_frac,
        product_recycle_frac=request.product_recycle_frac,
        components=components,
    )
    return model.calculate()


def _metrics(results: PSAResults) -> dict[str, float]:
    """Copy the scalar stream metrics the contract publishes."""
    return {
        "h2_recovery_pct": results.h2_recovery_pct,
        "h2_purity_pct": results.h2_purity_pct,
        "total_net_product_scfm": results.total_net_product_scfm,
        "total_exhaust_scfm": results.total_exhaust_scfm,
        "total_s2_tail_vent_scfm": results.total_s2_tail_vent_scfm,
        "mass_balance_error": results.mass_balance_error,
        "s2_tail_h2_pct": results.s2_tail_h2_pct,
        "s2_tail_o2_pct": results.s2_tail_o2_pct,
    }


@router.post("", response_model=PSAMassBalanceResponse)
def calculate_psa_mass_balance(
    request: PSAMassBalanceRequest,
) -> PSAMassBalanceResponse:
    """Solve the two-stage PSA mass balance.

    Preconditions: positive fresh feed and recycle fractions in ``[0, 1]``.
    A supplied component slate must include H2 and O2.
    Postcondition: finite stream metrics, or HTTP 422 when the recycle
    algebra is singular or the engine rejects the slate.
    """
    try:
        results = _solve(request)
    except (ValueError, ZeroDivisionError, ArithmeticError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    metrics = _metrics(results)
    if any(not _is_finite(value) for value in metrics.values()):
        raise HTTPException(
            status_code=422,
            detail="PSA mass balance is singular for these recycle fractions",
        )
    return PSAMassBalanceResponse(
        **metrics,
        flammability_status=get_flammability_status(
            results.s2_tail_h2_pct, results.s2_tail_o2_pct
        ),
    )
