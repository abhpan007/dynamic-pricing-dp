"""Append Q3–Q7 cells to Melissa notebook. Run from project folder: python3 _extend_notebook.py"""
import json
import uuid
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "RM294_Project2_Q1-2_Code - Melissa.ipynb"
FIG_DIR = Path(__file__).resolve().parent / "report_figures"


def cell_md(text: str) -> dict:
    lines = [ln + "\n" for ln in text.strip().split("\n")]
    return {
        "cell_type": "markdown",
        "id": str(uuid.uuid4()),
        "metadata": {},
        "source": lines,
    }


def cell_code(code: str) -> dict:
    lines = [ln + "\n" for ln in code.strip().split("\n")]
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": str(uuid.uuid4()),
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


Q3_CODE = '''
# Q3: DP with optional coach "no sale"; max 130 coach tickets sold

import os
os.makedirs("report_figures", exist_ok=True)

def clamp(p):
    return max(0.0, min(1.0, float(p)))


def run_dp_no_sale(max_coach_sold, include_no_sale=False, season_from_t=False, prob_scale=1.0):
    """Backward DP consistent with Q1/Q2 indexing: V[T] terminal, V[0,0,0] initial.
    include_no_sale: add coach action None (no posted coach fare).
    season_from_t: scale probs by (0.75 + t/730) at Bellman time t.
    """
    max_fc_sold = M_fc
    Vloc = np.zeros((T + 1, max_coach_sold + 1, max_fc_sold + 1))

    for c in range(max_coach_sold + 1):
        sc_range = np.arange(c + 1)
        prob_sc = binom.pmf(sc_range, c, 0.95)
        for f in range(max_fc_sold + 1):
            sf_range = np.arange(f + 1)
            prob_sf = binom.pmf(sf_range, f, 0.97)
            SC, SF = np.meshgrid(sc_range, sf_range, indexing="ij")
            PROB_MATRIX = np.outer(prob_sc, prob_sf)
            oversold_coach = np.maximum(0, SC - M_coach)
            empty_fc = np.maximum(0, M_fc - SF)
            bumped_to_fc = np.minimum(oversold_coach, empty_fc)
            bumped_off = np.maximum(0, oversold_coach - empty_fc)
            cost_matrix = (50 * bumped_to_fc) + (425 * bumped_off)
            expected_cost = np.sum(cost_matrix * PROB_MATRIX)
            Vloc[T, c, f] = -expected_cost

    coach_actions = list(range(len(prices_c)))
    if include_no_sale:
        coach_actions.append(None)

    policy_loc = np.zeros((T, max_coach_sold + 1, max_fc_sold + 1, 2), dtype=np.int16)

    for t in range(T - 1, -1, -1):
        mult = (0.75 + t / 730.0) if season_from_t else 1.0
        for c in range(max_coach_sold + 1):
            for f in range(max_fc_sold + 1):
                best_val = -np.inf
                best_c, best_f = 0, 0
                for pc_idx in coach_actions:
                    if pc_idx is None:
                        price_c, p_c = 0.0, 0.0
                    else:
                        price_c = prices_c[pc_idx]
                        p_c = probs_c[pc_idx] * prob_scale
                    for pf_idx in range(len(prices_f)):
                        price_f = prices_f[pf_idx]
                        p_f = probs_f[pf_idx] * prob_scale
                        if f == max_fc_sold:
                            p_f = 0.0
                            if pc_idx is not None:
                                p_c = clamp(p_c + bump_up_prob)
                        if c == max_coach_sold:
                            p_c = 0.0
                        p_c = clamp(p_c * mult)
                        p_f = clamp(p_f * mult)
                        next_c = min(c + 1, max_coach_sold)
                        next_f = min(f + 1, max_fc_sold)
                        val_both = p_c * p_f * (price_c + price_f + delta * Vloc[t + 1, next_c, next_f])
                        val_c_only = p_c * (1 - p_f) * (price_c + delta * Vloc[t + 1, next_c, f])
                        val_f_only = (1 - p_c) * p_f * (price_f + delta * Vloc[t + 1, c, next_f])
                        val_neither = (1 - p_c) * (1 - p_f) * (delta * Vloc[t + 1, c, f])
                        ev = val_both + val_c_only + val_f_only + val_neither
                        if ev > best_val:
                            best_val = ev
                            best_c = -1 if pc_idx is None else pc_idx
                            best_f = pf_idx
                Vloc[t, c, f] = best_val
                policy_loc[t, c, f, 0] = best_c
                policy_loc[t, c, f, 1] = best_f

    return Vloc, policy_loc


best_cap_q2 = optimal_cap
profit_best_q2 = optimal_profit
max_coach_q2 = M_coach + best_cap_q2

V_q3, policy_q3 = run_dp_no_sale(130, include_no_sale=True, season_from_t=False, prob_scale=1.0)
profit_q3 = V_q3[0, 0, 0]
print(f"Best Q2 policy (cap={best_cap_q2}):  ${profit_best_q2:,.2f}")
print(f"Q3 flexible (no-sale allowed, max 130 coach): ${profit_q3:,.2f}")
print(f"Difference (Q3 - Q2): ${profit_q3 - profit_best_q2:,.2f}")
'''.lstrip()

Q4_CODE = f'''
# Q4: sensitivity — scale all sale probabilities (Q2 best cap only)
scales = [0.90, 0.95, 1.00, 1.05, 1.10]
sens_profits = []
for s in scales:
    V_s, _ = run_dp_no_sale(max_coach_q2, include_no_sale=False, season_from_t=False, prob_scale=s)
    sens_profits.append(V_s[0, 0, 0])
    print(f"Prob scale {{s:.2f}} | Expected profit ${{V_s[0, 0, 0]:,.2f}}")

plt.figure(figsize=(10, 6))
plt.plot(scales, sens_profits, marker="o", color="darkgreen")
plt.axvline(1.0, color="gray", linestyle="--", alpha=0.6)
plt.title("Q4: Expected Profit vs. Probability Multiplier (fixed Q2 cap)")
plt.xlabel("Multiplier on all sale probabilities")
plt.ylabel("Expected discounted profit ($)")
plt.grid(True, alpha=0.3)
plt.savefig("report_figures/q4_sensitivity.png", bbox_inches="tight")
plt.show()
'''.lstrip()

Q5_CODE = '''
# Q5: seasonality on best Q2 cap
V_season, _ = run_dp_no_sale(max_coach_q2, include_no_sale=False, season_from_t=True, prob_scale=1.0)
profit_season = V_season[0, 0, 0]
print(f"Without seasonality (Q2 best cap): ${{profit_best_q2:,.2f}}")
print(f"With seasonality:                  ${{profit_season:,.2f}}")

tgrid = np.arange(T)
mults = 0.75 + tgrid / 730.0
plt.figure(figsize=(10, 5))
plt.plot(tgrid, mults, color="coral")
plt.xlabel("Day index t (Bellman time; 0 = start of horizon)")
plt.ylabel("Demand multiplier")
plt.title("Q5: Seasonal multiplier 0.75 + t/730")
plt.grid(True, alpha=0.3)
plt.savefig("report_figures/q5_seasonality_multiplier.png", bbox_inches="tight")
plt.show()
'''.lstrip()

Q6_CODE = '''
# Q6: forward simulation — Policy A (Q2) vs Policy B (Q3)

def build_policy(max_coach_sold, include_no_sale, season_from_t, prob_scale=1.0):
    _, pol = run_dp_no_sale(max_coach_sold, include_no_sale, season_from_t, prob_scale)
    return pol


policy_q2 = build_policy(max_coach_q2, False, False, 1.0)


def simulate(pol, max_coach_sold, season_from_t, n_paths=15000, seed=42):
    rng = np.random.default_rng(seed)
    profits = np.zeros(n_paths)
    overbook_flag = np.zeros(n_paths)
    denied_flag = np.zeros(n_paths)
    bump_costs = np.zeros(n_paths)

    for r in range(n_paths):
        c, fc = 0, 0
        disc = 0.0
        for t_idx in range(T):
            mult = (0.75 + t_idx / 730.0) if season_from_t else 1.0
            ci = int(pol[t_idx, c, fc, 0])
            fi = int(pol[t_idx, c, fc, 1])
            if ci == -1:
                p_c = 0.0
            else:
                p_c = probs_c[ci]
            p_f = probs_f[fi] if fc < M_fc else 0.0
            if fc >= M_fc:
                p_f = 0.0
                if ci != -1:
                    p_c = clamp(p_c + bump_up_prob)
            if c >= max_coach_sold:
                p_c = 0.0
            p_c = clamp(p_c * mult)
            p_f = clamp(p_f * mult)

            sale_c = rng.random() < p_c
            sale_f = rng.random() < p_f
            if sale_c and c < max_coach_sold:
                c += 1
                disc += (delta ** t_idx) * prices_c[ci]
            if sale_f and fc < M_fc:
                fc += 1
                disc += (delta ** t_idx) * prices_f[fi]

        sc = rng.binomial(c, 0.95)
        sfc = rng.binomial(fc, 0.97)
        excess = max(0, sc - M_coach)
        open_fc = max(0, M_fc - sfc)
        to_fc = min(excess, open_fc)
        off = excess - to_fc
        cost = 50 * to_fc + 425 * off
        disc -= (delta ** T) * cost

        profits[r] = disc
        overbook_flag[r] = excess > 0
        denied_flag[r] = off > 0
        bump_costs[r] = cost

    return {
        "mean_profit": profits.mean(),
        "std_profit": profits.std(),
        "p05": np.quantile(profits, 0.05),
        "p95": np.quantile(profits, 0.95),
        "p_overbook": overbook_flag.mean(),
        "p_denied": denied_flag.mean(),
        "mean_bump_cost": bump_costs.mean(),
        "profits": profits,
    }


sim_q2 = simulate(policy_q2, max_coach_q2, False)
sim_q3 = simulate(policy_q3, 130, False)

print("--- Policy A (Q2 best cap, pricing only) ---")
print(f"Mean discounted profit: {sim_q2['mean_profit']:,.2f}")
print(f"Std (volatility):       {sim_q2['std_profit']:,.2f}")
print(f"P(coach overbooked):   {sim_q2['p_overbook']:.2%}")
print(f"P(passenger denied):   {sim_q2['p_denied']:.2%}")
print(f"Mean bump cost:        {sim_q2['mean_bump_cost']:,.2f}")
print()
print("--- Policy B (Q3: no-sale option, 130 coach cap) ---")
print(f"Mean discounted profit: {sim_q3['mean_profit']:,.2f}")
print(f"Std (volatility):       {sim_q3['std_profit']:,.2f}")
print(f"P(coach overbooked):   {sim_q3['p_overbook']:.2%}")
print(f"P(passenger denied):   {sim_q3['p_denied']:.2%}")
print(f"Mean bump cost:        {sim_q3['mean_bump_cost']:,.2f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(sim_q2["profits"], bins=40, color="steelblue", alpha=0.85)
axes[0].set_title("Q6: Discounted profit (Policy A)")
axes[1].hist(sim_q3["profits"], bins=40, color="darkorange", alpha=0.85)
axes[1].set_title("Q6: Discounted profit (Policy B)")
for ax in axes:
    ax.set_xlabel("Discounted profit ($)")
    ax.set_ylabel("Frequency")
plt.tight_layout()
plt.savefig("report_figures/q6_profit_histograms.png", bbox_inches="tight")
plt.show()
'''.lstrip()

Q7_MD = """
## Question 7 (Report to your boss — use the numbers and figures above)

**Figures saved for your write-up** (project folder):

| File | Content |
|------|---------|
| `optimal_cap_curve.png` | Q2 profit vs. cap |
| `optimal_cap_curve_zoomed.png` | Q2 zoom caps 5–20 |
| `report_figures/q4_sensitivity.png` | Q4 probability sensitivity |
| `report_figures/q5_seasonality_multiplier.png` | Q5 multiplier over time |
| `report_figures/q6_profit_histograms.png` | Q6 profit distributions (two policies) |

**Suggested storyline (technical manager audience):**

1. **Expected value:** State baseline (cap 5), optimal cap from Q2, and whether Q3’s no-sale lever beats the best fixed cap on *expected* discounted profit.
2. **Risk:** Use Q6 frequencies (overbook / denied boarding), mean bump cost, and profit volatility to contrast **Policy A** (fixed cap, always post coach prices) vs **Policy B** (can shut off coach sales × higher cap).
3. **Robustness:** Summarize Q4—whether ±10% on demand probabilities moves profit modestly or sharply.
4. **Seasonality:** Q5 shows how time-varying demand shifts the optimum; note direction of profit change vs. constant-demand baseline.

Run all cells top-to-bottom after edits so `optimal_cap` / `optimal_profit` exist before Q3+.
""".strip()

new_cells = [
    cell_md(
        "## Question 3 (Four coach actions: low / medium / high + no sale; max 130 coach tickets)\n\n"
        "Compare the best Q2 policy to a model with **four** coach actions: prices \\$300, \\$325, \\$350, or **no sale** (no coach bookings that day). First class unchanged. **Max 130** coach tickets."
    ),
    cell_code(Q3_CODE),
    cell_md(
        "## Question 4 (Sensitivity of sale probabilities)\n\n"
        "Multiply all coach and first-class **sale probabilities** by a common factor (prices fixed). Re-solve DP using the **best overbooking cap from Q2**."
    ),
    cell_code(Q4_CODE),
    cell_md(
        "## Question 5 (Seasonality)\n\n"
        "Demand grows toward departure: at Bellman time **t**, multiply sale probabilities by **(0.75 + t/730)** (same **t** as in your backward loop). Compare to the non-seasonal optimum using the Q2 best cap."
    ),
    cell_code(Q5_CODE),
    cell_md(
        "## Question 6 (Forward simulation)\n\n"
        "Simulate paths under the **optimal look-up policy** from backward DP for: **Policy A** = Q2 best cap (no deliberate no-sale); **Policy B** = Q3 (no-sale allowed, 130 cap). "
        "Report overbooking frequency, denied-boarding frequency, average bump cost, and **volatility** (std dev) of discounted profit."
    ),
    cell_code(Q6_CODE),
    cell_md(Q7_MD),
]


def main():
    FIG_DIR.mkdir(exist_ok=True)
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    while nb["cells"] and nb["cells"][-1]["cell_type"] == "code":
        src = "".join(nb["cells"][-1].get("source", [])).strip()
        if src == "":
            nb["cells"].pop()
        else:
            break
    nb["cells"].extend(new_cells)
    NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Appended {len(new_cells)} cells to {NB_PATH.name}")
    print(f"Figure directory: {FIG_DIR}")


if __name__ == "__main__":
    main()
