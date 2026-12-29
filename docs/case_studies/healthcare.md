# Case Study: AI in Healthcare — Elderly Care & Wellness Monitoring (HomeMind)

## 1. Problem Statement
Elderly residents living independently (such as `Meera` in HomeMind) require prompt fall detection, medication scheduling, sleep air-quality control, and emergency paramedic access without intrusive cameras or high false-alarm fatigue.

## 2. Syllabus Modules Used & Why
- **Module I (Ethics & Safety):** Consent controls, zero audio/video capture, and human confirmation / pre-authorization gating on high-risk actions (`front_door_lock.unlock`).
- **Module IV (CSPs):** `schedule_medications_csp` enforces >= 5-hour spacing across morning, afternoon, and evening doses.
- **Module V (Logic & Inference):** FOL care rules (`UrgentFallRisk`, `ImproveVentilation`, `SoftGuideLight`) generate verifiable proof traces.
- **Module VIII (Bayesian Networks & EU):** Sensor fusion (`WearableFallFlag`, `RoomMotion`, `HighHeartRate` -> `TrueFall`) suppresses isolated wearable false triggers; Expected Utility governs ambulance escalation.
- **Module IX (Learning):** Routine-deviation alerts compare daily activity levels against learned baseline norms.

## 3. Results
Fall events combining wearable spike + inactivity + elevated heart rate yield `P(TrueFall) > 0.85` and escalate cleanly while keeping door unlocking strictly gated by human confirmation or pre-authorization.

## 4. Ethics & Limitations
- Privacy-preserving (no raw cameras/mics); wearable battery/dropout remains a sensor limitation, and clinical diagnosis is out of scope.
