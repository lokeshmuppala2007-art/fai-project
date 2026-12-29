# Case Study: AI in Finance — Energy Cost & Household Budget Optimization (Flagship Pack)

## 1. Problem Statement
With dynamic Time-of-Use (TOU) electricity tariffs (Off-Peak Rs. 4/kWh, Normal Rs. 7/kWh, Peak Rs. 11/kWh), running EV chargers, dryers, water heaters, and AC blindly during evening peak hours inflates monthly household energy bills and risks exceeding grid load caps (4.5 kW).

## 2. Syllabus Modules Used & Why
- **Module III (Local Search):** Random-Restart Hill-Climbing optimizes the 24-hour thermostat schedule for comfort minus TOU cost.
- **Module IV (CSPs & Branch-and-Bound):** Schedules 5 appliances under capacity, quiet-hours, EV-deadline, and precedence constraints while minimizing total tariff bill.
- **Module V (Logic):** FOL budget and peak-tariff rules flag heavy-load deferral and eco-mode triggers.
- **Module IX (ML & RL):** Linear Regression forecasts 30-day expenditure from early-month billing data; Q-Learning controls HVAC dynamically around occupancy and tariff bands.

## 3. Observed Results (30-Day Simulation)
Combining CSP appliance shifting (moving EV charging, dishwasher, and dryer off peak) with Q-Learning HVAC consistently reduces 30-day energy costs substantially versus unscheduled peak usage + fixed schedules, shortens solar/battery payback, and alerts homeowners early if projected bills approach the budget cap.

## 4. Ethics & Limitations
- **Fairness & Comfort:** Cost minimization must never force unsafe temperatures on vulnerable occupants (Module I fairness weighting protects elderly setpoints).
- **Tariff Volatility:** Linear regression assumes stationary household weather/occupancy patterns across the billing cycle.
