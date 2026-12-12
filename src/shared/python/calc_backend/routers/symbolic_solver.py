"""Symbolic solver router with optional SymPy support. See issue #2682."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from shared.python.safe_eval import validate_expression

from ..contracts.symbolic_solver import (
    SymbolicDerivativeRequest,
    SymbolicDerivativeResponse,
    SymbolicHelpResponse,
    SymbolicSimplifyRequest,
    SymbolicSimplifyResponse,
    SymbolicSolveRequest,
    SymbolicSolveResponse,
)

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        convert_xor,
        parse_expr,
        standard_transformations,
    )

    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    sp = None


router = APIRouter(prefix="/api/calc/symbolic", tags=["symbolic-solver"])


def _require_finite_symbolic(value: Any, *, context: str) -> None:
    """Postcondition (#6206): fail closed on a non-finite symbolic result.

    A finite-looking request can still produce ``zoo``/``oo``/``nan``
    (for example ``1/0``); returning it as a successful string result would
    report success without a usable number.

    Args:
        value: SymPy expression (or list of expressions) about to be returned.
        context: Operation name used in the error detail.

    Raises:
        HTTPException: 422 naming the non-finite result.
    """
    expressions = value if isinstance(value, list) else [value]
    for expression in expressions:
        has_special = expression.has(sp.oo, sp.zoo, sp.nan)
        has_non_finite_float = any(
            atom.is_finite is False for atom in expression.atoms(sp.Float)
        )
        if has_special or has_non_finite_float:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Symbolic {context} result is non-finite "
                    f"(non-finite: {expression})"
                ),
            )


@router.get("/help", response_model=SymbolicHelpResponse)
def get_symbolic_help() -> SymbolicHelpResponse:
    """Return guided symbolic workflow metadata."""
    return SymbolicHelpResponse(
        supported_operations=[
            "solve_equation",
            "solve_system",
            "derivative",
            "simplify",
            "expand",
            "factor",
        ],
        examples=[
            {
                "operation": "solve_equation",
                "request": '{"equation": "x**2 - 4 = 0", "variable": "x"}',
                "description": "Solve quadratic equation",
            },
            {
                "operation": "derivative",
                "request": '{"expression": "x**3 + 2*x", "variable": "x"}',
                "description": "Compute derivative",
            },
            {
                "operation": "simplify",
                "request": '{"expression": "(x**2 - 1)/(x - 1)"}',
                "description": "Simplify rational expression",
            },
        ],
        available=SYMPY_AVAILABLE,
    )


@router.post("/solve", response_model=SymbolicSolveResponse)
def solve_equation(request: SymbolicSolveRequest) -> SymbolicSolveResponse:
    """Solve a symbolic equation for a specified variable."""
    if not SYMPY_AVAILABLE:
        return SymbolicSolveResponse(
            available=False,
            error="SymPy is not available. Install with: pip install sympy",
        )

    try:
        # Parse the equation
        if "=" in request.equation:
            lhs, rhs = request.equation.split("=", 1)
            validate_expression(lhs.strip())
            validate_expression(rhs.strip())
            lhs_expr = parse_expr(
                lhs.strip(),
                transformations=standard_transformations + (convert_xor,),
            )
            rhs_expr = parse_expr(
                rhs.strip(),
                transformations=standard_transformations + (convert_xor,),
            )
            equation = sp.Eq(lhs_expr, rhs_expr)
        else:
            # Assume expression equals zero
            validate_expression(request.equation.strip())
            expr = parse_expr(
                request.equation,
                transformations=standard_transformations + (convert_xor,),
            )
            equation = sp.Eq(expr, 0)

        # Parse the variable
        variable = sp.Symbol(request.variable)

        # Solve the equation
        solutions = sp.solve(equation, variable)
        _require_finite_symbolic(list(solutions), context="solve")

        # Convert solutions to strings
        solution_strings = [str(sol) for sol in solutions]

        return SymbolicSolveResponse(
            solutions=solution_strings,
            raw_result=str(solutions),
            available=SYMPY_AVAILABLE,
        )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - user-facing error message
        return SymbolicSolveResponse(error=f"Failed to solve equation: {e!s}")


@router.post("/derivative", response_model=SymbolicDerivativeResponse)
def compute_derivative(
    request: SymbolicDerivativeRequest,
) -> SymbolicDerivativeResponse:
    """Compute the symbolic derivative of an expression."""
    if not SYMPY_AVAILABLE:
        return SymbolicDerivativeResponse(
            available=False,
            error="SymPy is not available. Install with: pip install sympy",
        )

    try:
        validate_expression(request.expression.strip())
        expr = parse_expr(
            request.expression,
            transformations=standard_transformations + (convert_xor,),
        )
        variable = sp.Symbol(request.variable)
        derivative = sp.diff(expr, variable)
        _require_finite_symbolic(derivative, context="derivative")

        return SymbolicDerivativeResponse(
            derivative=str(derivative),
            available=SYMPY_AVAILABLE,
        )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - user-facing error message
        return SymbolicDerivativeResponse(error=f"Failed to compute derivative: {e!s}")


@router.post("/simplify", response_model=SymbolicSimplifyResponse)
def simplify_expression(request: SymbolicSimplifyRequest) -> SymbolicSimplifyResponse:
    """Simplify a symbolic expression."""
    if not SYMPY_AVAILABLE:
        return SymbolicSimplifyResponse(
            available=False,
            error="SymPy is not available. Install with: pip install sympy",
        )

    try:
        validate_expression(request.expression.strip())
        expr = parse_expr(
            request.expression,
            transformations=standard_transformations + (convert_xor,),
        )
        simplified = sp.simplify(expr)
        _require_finite_symbolic(simplified, context="simplify")

        return SymbolicSimplifyResponse(
            simplified=str(simplified),
            available=SYMPY_AVAILABLE,
        )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - user-facing error message
        return SymbolicSimplifyResponse(error=f"Failed to simplify expression: {e!s}")
