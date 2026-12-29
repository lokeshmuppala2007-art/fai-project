# Case Study: AI in Finance — Energy Cost & Household Budget Optimization (Flagship Pack)

## 1. Problem Statement
Time-of-Use (TOU) electricity tariffs punish unscheduled peak-hour loads (Rs. 11/kWh between 17:00–20:00 vs Rs. 4/kWh off-peak). Households need automated appliance shifting, adaptive HVAC, and monthly bill forecasting to stay within budget.

## 2. Syllabus Modules Used & Why
- **Module III (Local Search):** Random-Restart Hill-Climbing optimizes 24-hour thermostat setpoints against TOU rates.
- **Module IV (CSPs & Branch-and-Bound):** Schedules washing machine, dryer, dishwasher, water heater, and EV charger under grid capacity (`4500W`), precedence, quiet hours, and EV deadline constraints.
- **Module V (Logic):** FOL budget and peak-tariff rules flag heavy-load deferral and eco-setpoint switches.
- **Module IX (ML & RL):** Linear Regression projects 30-day bills; Q-Learning dynamically minimizes daily energy cost while preserving comfort.

## 3. Results (30-Day Simulation)
Full 30-day evaluation shows significant savings over unscheduled peak operation + fixed-schedule HVAC, alongside monthly bill forecasting and solar+battery payback analysis.

## 4. Ethics & Limitations
- Cost optimization respects Module I fairness weights so elderly thermal comfort is not degraded for savings.
