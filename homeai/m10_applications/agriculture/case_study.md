# Case Study: AI in Agriculture — Smart Terrace-Farm Irrigation (HomeMind)

## 1. Problem Statement
Urban kitchen gardens and small terrace farms routinely waste 30–50% of irrigation water via fixed daily timers that ignore impending rainfall and soil moisture.

## 2. Syllabus Modules Used & Why
- **Module V (Logic):** Agronomic FOL rules skip watering when rain is forecast and irrigate only when soil dries below crop thresholds.
- **Module VI (Frames & Ontology):** Crop frames (`Tomato`, `Basil`, `Spinach`) store inherited water needs, moisture thresholds, and seasons.
- **Module VII (Planning):** STRIPS forward planner constructs safe valve-open -> drip-cycle -> valve-close action plans.
- **Module VIII (Bayesian Networks):** Infers `P(RainSoon | CloudCover, HumidityHigh)` to avoid watering right before rain.
- **Module IX (Reinforcement Learning):** Tabular Q-learning learns a water-minimizing irrigation policy that avoids plant stress.

## 3. Observed Results
Across a 14-day stochastic weather simulation, HomeMind saves substantial irrigation water compared to a fixed daily timer while maintaining minimal plant-stress hours.

## 4. Ethics & Limitations
- **Water Stewardship:** Prevents runoff and water waste while protecting plant health.
- **Sensor Calibration:** Soil moisture sensors drift with salinity/temperature and require periodic calibration.
