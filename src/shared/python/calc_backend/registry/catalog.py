"""Static CalculatorSpec metadata (handlers attached at router import)."""

from __future__ import annotations

from typing import Any

from ..contracts.acid_gas_dewpoint import (
    AcidGasDewpointRequest,
    AcidGasDewpointResponse,
)
from ..contracts.baghouse import BaghouseRequest, BaghouseResponse
from ..contracts.flare import FlareRequest, FlareResponse
from ..contracts.flow_rate import FlowRateConvertRequest, FlowRateConvertResponse
from ..contracts.ode_solver import ODESolverRequest, ODESolverResponse
from ..contracts.psa_mass_balance import (
    PSAMassBalanceRequest,
    PSAMassBalanceResponse,
)
from ..contracts.rotation_converter import (
    ReferenceFrameConversionRequest,
    ReferenceFrameConversionResponse,
    RotationConverterRequest,
    RotationConverterResponse,
)
from ..contracts.scrubber import ScrubberRequest, ScrubberResponse
from ..contracts.symbolic_solver import (
    SymbolicDerivativeRequest,
    SymbolicDerivativeResponse,
    SymbolicSimplifyRequest,
    SymbolicSimplifyResponse,
    SymbolicSolveRequest,
    SymbolicSolveResponse,
)
from ..contracts.syngas_water import SyngasWaterRequest, SyngasWaterResponse
from ..contracts.thermo_properties import (
    ThermoPropertiesRequest,
    ThermoPropertiesResponse,
)
from ..contracts.water_vapor_pressure import (
    WaterVaporPressureRequest,
    WaterVaporPressureResponse,
)
from ..contracts.wgs_reactor import WGSReactorRequest, WGSReactorResponse
from ..models.pressure_drop import PressureDropRequest
from ..routers.syngas_compression import (
    SyngasCompressionRequest,
    SyngasCompressionResponse,
)
from .catalog_pressure_drop_v2 import PRESSURE_DROP_V2, PRESSURE_DROP_V2_VALIDATE
from .electrode_catalog import ELECTRODE_ADVANCEMENT_ENTRY
from .financial_catalog import FINANCIAL_ENTRY
from .gas_flow_catalog import GAS_FLOW_ENTRY
from .heat_exchanger_catalog import HEAT_EXCHANGER_LMTD_ENTRY
from .spec import WorkedExample
from .temperature_catalog import TEMPERATURE_CONVERSION_ENTRY
from .thermal_profile_catalog import THERMAL_PROFILE_ENTRY

CatalogEntry = dict[str, Any]

CATALOG: dict[str, CatalogEntry] = {
    "acid-gas-dewpoint": {
        "id": "acid-gas-dewpoint",
        "title": "Acid gas dew point",
        "category": "process",
        "request_model": AcidGasDewpointRequest,
        "response_model": AcidGasDewpointResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "temperature_c": "degC",
            "pressure_bar": "bar",
            "h2o_fraction": "mol fraction",
            "hf_fraction": "mol fraction",
            "hcl_fraction": "mol fraction",
            "h2s_fraction": "mol fraction",
            "method": "—",
        },
        "worked_example": WorkedExample(
            request={"temperature_c": 150.0, "pressure_bar": 1.0, "method": "antoine"},
            response_summary={"condensation_risk": "Low"},
        ),
        "route_subpath": "",
    },
    "baghouse": {
        "id": "baghouse",
        "title": "Baghouse sizing",
        "category": "process",
        "request_model": BaghouseRequest,
        "response_model": BaghouseResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "gas_flow_kg_s": "kg/s",
            "inlet_temp_k": "K",
            "pressure_pa": "Pa",
            "composition": "mol fraction",
            "solid_carbon_in_kg_hr": "kg/hr",
            "ash_in_kg_hr": "kg/hr",
            "carbon_removal_efficiency": "—",
            "ash_removal_efficiency": "—",
            "heat_loss_w": "W",
            "drum_volume_m3": "m3",
            "solid_density_kg_m3": "kg/m3",
            "bag_area_ft2": "ft2",
        },
        "worked_example": WorkedExample(
            request={
                "gas_flow_kg_s": 5.0,
                "inlet_temp_k": 400.0,
                "pressure_pa": 101325.0,
                "composition": {"N2": 0.7, "CO": 0.2, "H2": 0.1},
                "ash_in_kg_hr": 10.0,
            },
            response_summary={"air_to_cloth_ratio": "> 0"},
        ),
        "route_subpath": "",
    },
    "electrode-advancement": ELECTRODE_ADVANCEMENT_ENTRY,
    "financial": FINANCIAL_ENTRY,
    "flare": {
        "id": "flare",
        "title": "Flare design",
        "category": "process",
        "request_model": FlareRequest,
        "response_model": FlareResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "total_flow_kg_hr": "kg/hr",
            "gas_composition": "mol%",
            "temperature_k": "K",
            "pressure_bar": "bar",
        },
        "worked_example": WorkedExample(
            request={
                "total_flow_kg_hr": 5000.0,
                "gas_composition": {"H2": 30, "CO": 40, "CH4": 10, "N2": 20},
                "temperature_k": 400.0,
                "pressure_bar": 1.5,
            },
            response_summary={"design.height_m": "> 0"},
        ),
        "route_subpath": "",
    },
    "flow-rate": {
        "id": "flow-rate",
        "title": "Flow rate unit conversion",
        "category": "conversion",
        "request_model": FlowRateConvertRequest,
        "response_model": FlowRateConvertResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "value": "varies",
            "from_unit": "—",
            "to_unit": "—",
            "category": "—",
        },
        "worked_example": WorkedExample(
            request={
                "value": 100.0,
                "from_unit": "kg/h",
                "to_unit": "kg/s",
                "category": "mass",
            },
            response_summary={"result": 0.027777777777777776},
        ),
        "route_subpath": "",
    },
    "gas-flow": GAS_FLOW_ENTRY,
    "heat-exchanger-lmtd": HEAT_EXCHANGER_LMTD_ENTRY,
    "ode-solver": {
        "id": "ode-solver",
        "title": "ODE solver",
        "category": "numerics",
        "request_model": ODESolverRequest,
        "response_model": ODESolverResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "derivatives": "—",
            "parameters": "—",
            "initial_conditions": "—",
            "t_start": "s",
            "t_end": "s",
            "num_points": "—",
        },
        "worked_example": WorkedExample(
            request={
                "derivatives": {"y": "-0.1*y"},
                "initial_conditions": {"y": 100.0},
                "parameters": {},
                "t_start": 0.0,
                "t_end": 10.0,
                "num_points": 50,
            },
            response_summary={"success": False},
        ),
        "route_subpath": "",
    },
    "pressure-drop": {
        "id": "pressure-drop",
        "title": "Pressure drop (Darcy-Weisbach)",
        "category": "process",
        "request_model": PressureDropRequest,
        "response_model": None,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "pipe_diameter_m": "m",
            "pipe_length_m": "m",
            "flow_rate_kg_s": "kg/s",
            "temperature_k": "K",
            "pressure_pa": "Pa",
            "roughness_m": "m",
            "molecular_weight_kg_mol": "kg/mol",
            "viscosity_pa_s": "Pa*s",
        },
        "worked_example": WorkedExample(
            request={
                "pipe_diameter_m": 0.1,
                "pipe_length_m": 100.0,
                "roughness_m": 4.5e-05,
                "flow_rate_kg_s": 5.0,
                "temperature_k": 300.0,
                "pressure_pa": 101325.0,
                "molecular_weight_kg_mol": 28.97,
            },
            response_summary={"status": "success"},
        ),
        "route_subpath": "",
    },
    "pressure-drop-v2": PRESSURE_DROP_V2,
    "pressure-drop-v2-validate": PRESSURE_DROP_V2_VALIDATE,
    "psa-mass-balance": {
        "id": "psa-mass-balance",
        "title": "Two-stage PSA mass balance",
        "category": "process",
        "request_model": PSAMassBalanceRequest,
        "response_model": PSAMassBalanceResponse,
        "maturity": "beta",
        "formula_ids": (),
        "units": {
            "total_feed_scfm": "SCFM",
            "s2_tail_recycle_frac": "—",
            "product_recycle_frac": "—",
            "components": "—",
        },
        "worked_example": WorkedExample(
            request={
                "total_feed_scfm": 1100.0,
                "s2_tail_recycle_frac": 1.0,
                "product_recycle_frac": 0.0,
            },
            response_summary={"h2_recovery_pct": "~79.5 (Excel base case)"},
        ),
        "route_subpath": "",
    },
    "rotation-converter": {
        "id": "rotation-converter",
        "title": "Rotation representation converter",
        "category": "kinematics",
        "request_model": RotationConverterRequest,
        "response_model": RotationConverterResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {"type": "—", "value": "varies", "euler_convention": "—"},
        "worked_example": WorkedExample(
            request={
                "type": "quaternion",
                "value": [1.0, 0.0, 0.0, 0.0],
                "euler_convention": "xyz",
            },
            response_summary={"representations": "present"},
        ),
        "route_subpath": "",
    },
    "rotation-reference-frame": {
        "id": "rotation-reference-frame",
        "title": "Reference frame rotation conversion",
        "category": "kinematics",
        "request_model": ReferenceFrameConversionRequest,
        "response_model": ReferenceFrameConversionResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "operation": "—",
            "transform": "varies",
            "twist": "varies",
            "rotation_matrix": "—",
            "translation": "m",
            "so3_vector": "rad",
            "so3_matrix": "rad",
        },
        "worked_example": WorkedExample(
            request={
                "operation": "so3_so3_maps",
                "rotation_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            response_summary={"operation": "so3_so3_maps"},
        ),
        "route_subpath": "reference-frame",
    },
    "scrubber": {
        "id": "scrubber",
        "title": "Scrubber design",
        "category": "process",
        "request_model": ScrubberRequest,
        "response_model": ScrubberResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "gas_flow_kg_hr": "kg/hr",
            "gas_temperature_k": "K",
            "gas_pressure_pa": "Pa",
            "gas_molecular_weight": "kg/kmol",
            "liquid_flow_kg_hr": "kg/hr",
            "packing_type": "—",
            "percent_of_flood": "%",
            "acid_gas_removed_kg_hr": "kg/hr",
            "caustic_concentration_pct": "wt%",
        },
        "worked_example": WorkedExample(
            request={
                "gas_flow_kg_hr": 5000.0,
                "gas_temperature_k": 350.0,
                "gas_pressure_pa": 101325.0,
                "gas_molecular_weight": 28.0,
                "liquid_flow_kg_hr": 10000.0,
            },
            response_summary={"column_diameter_m": "> 0"},
        ),
        "route_subpath": "",
    },
    "symbolic-solve": {
        "id": "symbolic-solve",
        "title": "Symbolic equation solve",
        "category": "symbolic",
        "request_model": SymbolicSolveRequest,
        "response_model": SymbolicSolveResponse,
        "maturity": "beta",
        "formula_ids": (),
        "units": {"equation": "—", "variable": "—"},
        "worked_example": WorkedExample(
            request={"equation": "x**2 - 4 = 0", "variable": "x"},
            response_summary={"solutions": ["-2", "2"]},
        ),
        "route_subpath": "solve",
    },
    "symbolic-derivative": {
        "id": "symbolic-derivative",
        "title": "Symbolic derivative",
        "category": "symbolic",
        "request_model": SymbolicDerivativeRequest,
        "response_model": SymbolicDerivativeResponse,
        "maturity": "beta",
        "formula_ids": (),
        "units": {"expression": "—", "variable": "—"},
        "worked_example": WorkedExample(
            request={"expression": "x**2", "variable": "x"},
            response_summary={"derivative": "2*x"},
        ),
        "route_subpath": "derivative",
    },
    "symbolic-simplify": {
        "id": "symbolic-simplify",
        "title": "Symbolic simplify",
        "category": "symbolic",
        "request_model": SymbolicSimplifyRequest,
        "response_model": SymbolicSimplifyResponse,
        "maturity": "beta",
        "formula_ids": (),
        "units": {"expression": "—"},
        "worked_example": WorkedExample(
            request={"expression": "x + x"},
            response_summary={"simplified": "2*x"},
        ),
        "route_subpath": "simplify",
    },
    "syngas-compression": {
        "id": "syngas-compression",
        "title": "Syngas compression stage",
        "category": "process",
        "request_model": SyngasCompressionRequest,
        "response_model": SyngasCompressionResponse,
        "maturity": "beta",
        "formula_ids": (),
        "units": {
            "inlet_pressure_bar": "bar",
            "outlet_pressure_bar": "bar",
            "inlet_temperature_k": "K",
            "flow_rate_kmol_h": "kmol/h",
            "isentropic_efficiency": "—",
            "composition": "mol fraction",
            "compression_type": "—",
        },
        "worked_example": WorkedExample(
            request={
                "composition": {"H2": 1.0},
                "inlet_pressure_bar": 1.0,
                "outlet_pressure_bar": 3.0,
                "inlet_temperature_k": 300.0,
                "isentropic_efficiency": 0.85,
                "flow_rate_kmol_h": 100.0,
                "compression_type": "isentropic",
            },
            response_summary={"power_hp": "> 0"},
        ),
        "route_subpath": "",
    },
    "syngas-water": {
        "id": "syngas-water",
        "title": "Syngas water content",
        "category": "process",
        "request_model": SyngasWaterRequest,
        "response_model": SyngasWaterResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "temperature_c": "degC",
            "pressure_bar": "bar",
            "composition_key": "—",
            "method": "—",
        },
        "worked_example": WorkedExample(
            request={
                "temperature_c": 200.0,
                "pressure_bar": 30.0,
                "composition_key": "typical_syngas",
            },
            response_summary={"status": "SUCCEEDED"},
        ),
        "route_subpath": "",
    },
    "temperature-conversion": TEMPERATURE_CONVERSION_ENTRY,
    "thermal-profile": THERMAL_PROFILE_ENTRY,
    "thermo-properties": {
        "id": "thermo-properties",
        "title": "Ideal-gas mixture properties",
        "category": "process",
        "request_model": ThermoPropertiesRequest,
        "response_model": ThermoPropertiesResponse,
        "maturity": "beta",
        "formula_ids": (),
        "units": {
            "temperature_c": "degC",
            "pressure_kpa": "kPa",
            "composition": "mol fraction",
        },
        "worked_example": WorkedExample(
            request={
                "temperature_c": 25.0,
                "pressure_kpa": 101.325,
                "composition": {"N2": 0.79, "O2": 0.21},
            },
            response_summary={"density_kg_m3": "> 0"},
        ),
        "route_subpath": "",
    },
    "water-vapor-pressure": {
        "id": "water-vapor-pressure",
        "title": "Water saturation vapor pressure",
        "category": "process",
        "request_model": WaterVaporPressureRequest,
        "response_model": WaterVaporPressureResponse,
        "maturity": "beta",
        "formula_ids": (),
        "units": {"temperature_c": "degC", "method": "—"},
        "worked_example": WorkedExample(
            request={"temperature_c": 20.0, "method": "iapws"},
            response_summary={"pressure_pa": "~2339 (steam tables)"},
        ),
        "route_subpath": "",
    },
    "wgs-reactor": {
        "id": "wgs-reactor",
        "title": "WGS reactor equilibrium",
        "category": "process",
        "request_model": WGSReactorRequest,
        "response_model": WGSReactorResponse,
        "maturity": "stable",
        "formula_ids": (),
        "units": {
            "inlet_composition": "mol",
            "temperature_k": "K",
            "pressure_bar": "bar",
            "steam_ratio": "—",
            "feed_rate_kmol_hr": "kmol/hr",
            "catalyst_type": "—",
        },
        "worked_example": WorkedExample(
            request={
                "temperature_k": 500.0,
                "pressure_bar": 20.0,
                "inlet_composition": {"CO": 0.3, "H2O": 0.3, "CO2": 0.2, "H2": 0.2},
            },
            response_summary={"equilibrium_constants": "present"},
        ),
        "route_subpath": "",
    },
}
