# Case Study: AI in Governance — Policy Compliance & Smart-City Interface (HomeMind)

## 1. Problem Statement
Smart homes connect private households to municipal electric grids and emergency services. Without automated compliance checking, homes risk violating fire-safety codes, overloading distribution transformers, or leaking personal occupancy patterns in breach of data-protection regulations such as **India's Digital Personal Data Protection (DPDP) Act**.

## 2. Syllabus Modules Used & Why
- **Module I (Ethics & Accountability):** Data minimisation, consent flags, fairness weighting, and append-only audit trails.
- **Module V (Logic & Backward Chaining):** FOL compliance rules verify DPDP principles (consent, purpose limitation, bounded retention), fire codes (`SmokeAlarmDisabled`), and energy-efficiency caps (`PeakLoadUnbounded`) with proof traces.
- **Module VIII (Expected Utility):** Balances utility demand-response (DR) curtailment incentives against occupant comfort and vulnerable elderly health exemptions.

## 3. Observed Results
The compliance checker passes all 7 rules on HomeMind's default configuration (`7/7 PASS`) and reliably flags every injected violation (`consent=False`, `raw_av=True`, `smoke_alarm=False`, etc.) on a deliberately non-compliant configuration. Anonymized aggregate utility reporting strips all PII (`pii_included=False`).

## 4. Ethics & Limitations
- **Fairness in Demand Response:** Households with elderly or medical equipment receive explicit exemptions rather than uniform automated curtailment.
- **Regulatory Scope:** Encodes technical controls supporting DPDP compliance, though legal certification still requires organizational governance review.
