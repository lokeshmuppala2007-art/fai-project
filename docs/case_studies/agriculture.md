# Case Study: AI in Agriculture — Smart Terrace-Farm Irrigation (HomeMind)

## 1. Problem Statement
Fixed daily watering timers waste irrigation water by watering before rainfall or when soil moisture is already adequate.

## 2. Syllabus Modules Used & Why
- **Module V (Logic):** Agronomic FOL rules (`RainLikely ==> SkipIrrigation`, `DrySoil & ClearSky ==> IrrigateNow`).
- **Module VI (Frames):** Crop frame hierarchy (`Tomato`, `Basil`, `Spinach`) stores moisture thresholds and water requirements.
- **Module VII (Planning):** STRIPS forward planner outputs safe valve-open -> drip-cycle -> valve-close plans.
- **Module VIII (Bayesian Networks):** Infers `P(RainSoon | CloudCover, HumidityHigh)` to skip redundant irrigation before rain.
- **Module IX (RL):** Tabular Q-learning optimizes water usage vs plant-stress hours over 14-day stochastic weather cycles.

## 3. Results
Across a 14-day evaluation, smart BN + Q-Learning irrigation cuts water consumption significantly compared to fixed daily watering while keeping plant-stress hours low.

## 4. Ethics & Limitations
- Promotes sustainable urban water stewardship; depends on periodic calibration of soil-moisture probes.
