# Case Study: AI in Governance — Policy Compliance & Responsible Smart-City Interface (HomeMind)

## 1. Problem Statement
Connected smart homes must obey municipal fire-safety codes, grid load norms, and data-protection regulations (aligned with India's **DPDP Act** principles: consent, purpose limitation, data minimisation, bounded retention) while participating fairly in utility demand-response events.

## 2. Syllabus Modules Used & Why
- **Module I (Ethics & Accountability):** Consent flags, no raw AV capture, right-to-erasure, and append-only audit logging.
- **Module V (Logic & Backward Chaining):** FOL compliance checker audits 7 regulatory/safety rules and outputs pass/fail proofs (`Violation(DPDP_Consent)`, `Violation(FireSafety_Code)`, etc.).
- **Module VIII (Expected Utility):** Evaluates utility demand-response curtailment vs vulnerable elderly comfort protection.

## 3. Results
Auditing the default HomeMind config yields `7/7 PASS`, while deliberately non-compliant configs are caught across every violated rule; aggregate utility reports export zero PII (`pii_included=False`).

## 4. Ethics & Limitations
- Protects elderly residents with automated fairness exemptions during extreme heat; automated checks assist but do not substitute formal legal compliance audits.
