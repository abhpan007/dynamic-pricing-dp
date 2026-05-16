# Project 2 - Dynamic Programming Airline Overbooking

## Executive Summary
- Baseline Q1 expected discounted profit (coach cap +5): **41,909.75**.
- Best Q2 overbooking allowance: **9** seats over coach capacity.
- Q3 (coach no-sale control) expected discounted profit: **42,177.14**.
- Q5 seasonality changes expected discounted profit from **42,171.35** to **41,861.49**.

## Q1-Q3 Results
### Q1 Baseline (+5 cap)
Expected discounted profit at initial state: 41,909.75

### Q2 Cap sweep
| Cap | Expected Discounted Profit |
|---:|---:|
| 5 | 41,909.75 |
| 6 | 42,039.02 |
| 7 | 42,117.95 |
| 8 | 42,157.77 |
| 9 | 42,171.35 |
| 10 | 42,169.24 |
| 11 | 42,158.86 |
| 12 | 42,144.91 |
| 13 | 42,130.13 |
| 14 | 42,115.88 |
| 15 | 42,102.78 |
| 16 | 42,091.04 |
| 17 | 42,080.72 |
| 18 | 42,071.78 |
| 19 | 42,064.15 |
| 20 | 42,057.69 |

### Q3 Alternative policy (four coach actions: low/medium/high price + no sale; max coach sold=130)
Expected discounted profit at initial state: 42,177.14

## Q4 Sensitivity
| Probability Multiplier | Expected Discounted Profit |
|---:|---:|
| 0.90 | 41,427.17 |
| 0.95 | 41,814.26 |
| 1.00 | 42,171.35 |
| 1.05 | 42,482.57 |
| 1.10 | 42,732.68 |

## Q5 Seasonality
- Non-seasonal baseline policy value: 42,171.35
- Seasonal policy value: 41,861.49

## Q6 Simulation
### Baseline family (best cap from Q2)
- Mean discounted profit: 42,176.04
- Profit volatility (std): 901.16
- Coach overbook frequency: 84.22%
- Kicked-off frequency: 72.70%
- Avg kicked passengers: 2.3590
- Avg overbooking cost: 1,041.78

### No-sale enhanced family (Q3 policy)
- Mean discounted profit: 42,183.46
- Profit volatility (std): 908.78
- Coach overbook frequency: 85.34%
- Kicked-off frequency: 75.11%
- Avg kicked passengers: 2.5109
- Avg overbooking cost: 1,109.97

## Q7 Business Recommendation
- Compare the standard pricing-only policy against the pricing+no-sale policy.
- If the no-sale policy produces similar profit with lower overbooking disruption, it is preferred for customer impact.
- If pricing-only yields meaningfully higher expected value and disruption remains tolerable, use pricing-only with targeted safeguards.
- Operationally, monitor demand calibration and retrain probabilities frequently.

## Figures
- outputs/plots/q2_profit_vs_overbooking_cap.png
- outputs/plots/q4_sensitivity_prob_multiplier.png
- outputs/plots/q5_seasonality_multiplier.png
- outputs/plots/q6_profit_hist_baseline.png
- outputs/plots/q6_profit_hist_nosale.png