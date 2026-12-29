# Case Study: AI in Healthcare — Elderly Care & Wellness Monitoring (HomeMind)

## 1. Problem Statement
India and aging societies globally face a growing gap in continuous, dignified elder care. Elderly residents living independently (such as `Meera` in HomeMind's household config) need rapid fall detection, medication adherence, indoor air quality comfort, and emergency paramedic access—without invasive cameras or excessive false alarms.

## 2. Syllabus Modules Used & Why
- **Module I (Ethics & Safety):** Consent flags (`consent_tracking`), zero cameras/microphones, and mandatory human confirmation or explicit pre-authorization before unlocking `front_door_lock`.
- **Module IV (CSPs):** Medication reminder scheduling (`schedule_medications_csp`) guarantees morning/afternoon/night doses respect minimum 5-hour spacing.
- **Module V (Logic & Inference):** FOL rules (`UrgentFallRisk`, `ImproveVentilation`, `SoftGuideLight`) derive care actions with verifiable proof traces.
- **Module VIII (Bayesian Networks & EU):** Sensor fusion (`WearableFallFlag`, `RoomMotion`, `HighHeartRate` -> `TrueFall`) filters out noisy wearable false positives; Expected Utility (`decide_elderly_escalation`) weighs missed-emergency risk against false ambulance dispatch costs.
- **Module IX (Learning):** Routine-deviation alerts compare daily activity levels against learned baseline clusters.

## 3. Observed Results
In simulated fall episodes (wearable spike + zero room motion + elevated heart rate), Bayesian fusion lifts `P(TrueFall)` from prior `0.02` to `> 0.85`, triggering `call_ambulance_and_unlock` with high-risk door-unlock gated by confirmation/pre-authorization. In normal isolated wearable bumps with active room motion, false alarms stay suppressed.

## 4. Ethics & Limitations
- **Consent & Dignity:** No raw video/audio; occupant can withdraw consent or erase logs anytime.
- **False Alarms & Over-Reliance:** HomeMind never claims medical diagnosis—emergency calls require confirmation or explicit pre-authorized emergency rules, and wearable battery/sensor faults remain a physical limitation.
