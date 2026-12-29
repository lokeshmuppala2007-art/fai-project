"""Module X - Real-World AI Domain Applications (Healthcare, Finance, Agriculture, Governance)."""

from homeai.m10_applications.agriculture import compute_agriculture_kpis, run_agriculture_scenario
from homeai.m10_applications.finance import compute_finance_kpis, run_finance_30day_scenario
from homeai.m10_applications.governance import compute_governance_kpis, run_governance_scenario
from homeai.m10_applications.healthcare import compute_healthcare_kpis, run_healthcare_scenario

__all__ = [
    "compute_agriculture_kpis",
    "compute_finance_kpis",
    "compute_governance_kpis",
    "compute_healthcare_kpis",
    "run_agriculture_scenario",
    "run_finance_30day_scenario",
    "run_governance_scenario",
    "run_healthcare_scenario",
]
