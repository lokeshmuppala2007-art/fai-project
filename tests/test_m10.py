"""Acceptance tests for Module X: Healthcare, Finance, Agriculture, and Governance Domain Packs."""

from homeai.m10_applications import (
    run_agriculture_scenario,
    run_finance_30day_scenario,
    run_governance_scenario,
    run_healthcare_scenario,
)


def test_healthcare_pack_scenario_and_kpis():
    hc_fall = run_healthcare_scenario(fall_triggered=True, pre_authorized_paramedics=False)
    assert hc_fall["p_fall"] > 0.70
    assert hc_fall["escalation"]["decision"] == "call_ambulance_and_unlock"
    assert hc_fall["unlock_status"] == "pending_human_confirmation"
    assert len(hc_fall["med_schedule"]) == 3

    hc_preauth = run_healthcare_scenario(fall_triggered=True, pre_authorized_paramedics=True)
    assert hc_preauth["unlock_status"] == "executed_preauthorized"


def test_finance_30day_flagship_scenario():
    fin = run_finance_30day_scenario(seed=42)
    assert fin["optimized_30d_cost_rs"] < fin["baseline_30d_cost_rs"]
    assert fin["savings_pct"] > 10.0
    assert fin["payback"]["payback_years"] > 0.0
    assert len(fin["kpis"]) >= 5


def test_agriculture_pack_irrigation_savings():
    ag = run_agriculture_scenario(seed=42)
    assert ag["litres_smart"] < ag["litres_baseline"]
    assert ag["water_saved_pct"] > 10.0
    assert len(ag["irrigation_plan"]) == 3
    assert ag["p_rain_cloudy_humid"] > 0.7


def test_governance_compliance_checker_catches_violations():
    gov = run_governance_scenario()
    assert gov["compliant_audit"]["compliant"] is True
    assert gov["compliant_audit"]["passed_count"] == gov["compliant_audit"]["total_checks"]

    bad = gov["non_compliant_audit"]
    assert bad["compliant"] is False
    assert "DPDP_Consent" in bad["violations"]
    assert "DPDP_DataMinimisation" in bad["violations"]
    assert "FireSafety_Code" in bad["violations"]
    assert gov["anon_report"]["pii_included"] is False
