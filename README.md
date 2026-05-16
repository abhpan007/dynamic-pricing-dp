# Dynamic Pricing with Dynamic Programming

RM294 (Optimization & Reinforcement Learning) — Group Project

**Authors:** Abhigyan Pandya, Melissa [last name redacted]

---

## Overview

This project applies Dynamic Programming to solve an airline seat pricing and overbooking problem. The goal is to find the revenue-maximizing pricing policy for a flight departing in 365 days, with both coach (100 seats) and first class (20 seats) cabins.

The state space is `(t, coach_sold, fc_sold)` and the optimal policy is derived by solving the Bellman equation backwards from departure day.

---

## Questions Covered

| # | Topic |
|---|-------|
| Q1 | Baseline dynamic pricing — full Bellman recursion over 365 days |
| Q2 | Overbooking sensitivity — sweep caps 0–20, find profit-maximizing cap |
| Q3 | No-sale action — adds an explicit "don't sell coach today" option, max 130 tickets |
| Q4 | Probability sensitivity — scale all sale probabilities by a common factor |
| Q5 | Seasonality — demand grows closer to departure via a time-varying multiplier |
| Q6 | Forward simulation — compare Policy A (Q2 best cap) vs Policy B (Q3 no-sale) across 10k simulated paths |
| Q7 | Written report summarizing findings and recommendations |

---

## Key Results

- **Optimal overbooking cap (Q2):** Overselling by 5 coach seats maximizes expected profit
- **No-sale policy (Q3):** Restricting to 130 coach tickets with an optional no-sale action reduces profit vs. Q2's best policy
- **Seasonality (Q5):** Incorporating a time-varying demand multiplier meaningfully shifts the optimal pricing schedule
- **Simulation (Q6):** Policy A (Q2) outperforms Policy B (Q3) in expected profit; Policy B has lower overbooking/denied-boarding frequency at the cost of revenue

---

## Files

| File | Description |
|------|-------------|
| `RM294_Project2.ipynb` | Main notebook — all 7 questions with code, outputs, and analysis |
| `project2_dp.py` | Standalone DP solver (extracted from notebook) |
| `_extend_notebook.py` | Utility for notebook output generation |
| `outputs/project2_report.pdf` | Final written report |
| `outputs/results_summary.json` | Summary of key numerical results |
| `outputs/optimal_cap_curve.png` | Q2: profit vs. overbooking cap |
| `outputs/optimal_cap_curve_zoomed.png` | Q2: zoomed view (caps 5–20) |
| `outputs/q4_sensitivity.png` | Q4: sensitivity of profit to probability scaling |
| `outputs/q5_seasonality_multiplier.png` | Q5: demand multiplier over time |
| `outputs/q6_profit_histograms.png` | Q6: profit distributions, Policy A vs B |
| `outputs/plots/` | Additional generated plots |

---

## Tech Stack
- Python, NumPy, SciPy (`scipy.stats.binom`)
- Matplotlib (visualizations)
