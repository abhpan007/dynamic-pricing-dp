import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class ModelParams:
    days: int = 365
    coach_capacity: int = 100
    first_capacity: int = 20
    coach_show_prob: float = 0.95
    first_show_prob: float = 0.97
    coach_prices: Tuple[int, int, int] = (300, 325, 350)
    first_prices: Tuple[int, int] = (425, 500)
    coach_sale_probs: Tuple[float, float, float] = (0.65, 0.45, 0.30)
    first_sale_probs: Tuple[float, float] = (0.08, 0.04)
    # When first class is sold out, add this to each coach sale probability (capped at 1).
    # For the $300 tier: 0.65 + 0.04 = 0.69 (4 percentage points), matching the corrected prompt.
    coach_when_first_sold_out_boost: float = 0.04
    bump_coach_to_first_cost: float = 50.0
    bump_off_plane_cost: float = 425.0
    annual_discount_rate: float = 0.17

    @property
    def beta(self) -> float:
        return 1.0 / (1.0 + self.annual_discount_rate / 365.0)


def ensure_dirs(root: Path) -> Dict[str, Path]:
    out = root / "outputs"
    plots = out / "plots"
    out.mkdir(exist_ok=True)
    plots.mkdir(exist_ok=True)
    return {"out": out, "plots": plots}


def binom_pmf_table(n_max: int, p: float) -> List[np.ndarray]:
    table: List[np.ndarray] = [np.array([1.0])]
    for n in range(1, n_max + 1):
        prev = table[-1]
        cur = np.zeros(n + 1)
        cur[0] = prev[0] * (1 - p)
        cur[-1] = prev[-1] * p
        cur[1:-1] = prev[:-1] * p + prev[1:] * (1 - p)
        table.append(cur)
    return table


def build_terminal_costs(params: ModelParams, max_coach_sold: int, max_first_sold: int) -> np.ndarray:
    coach_pmf = binom_pmf_table(max_coach_sold, params.coach_show_prob)
    first_pmf = binom_pmf_table(max_first_sold, params.first_show_prob)
    terminal = np.zeros((max_coach_sold + 1, max_first_sold + 1))

    for c_sold in range(max_coach_sold + 1):
        c_probs = coach_pmf[c_sold]
        c_show_vals = np.arange(c_sold + 1)
        for f_sold in range(max_first_sold + 1):
            f_probs = first_pmf[f_sold]
            f_show_vals = np.arange(f_sold + 1)
            exp_cost = 0.0
            for i, c_show in enumerate(c_show_vals):
                p_c = c_probs[i]
                if p_c == 0:
                    continue
                coach_excess = max(0, c_show - params.coach_capacity)
                for j, f_show in enumerate(f_show_vals):
                    p = p_c * f_probs[j]
                    if p == 0:
                        continue
                    first_open = max(0, params.first_capacity - f_show)
                    bumped_to_first = min(coach_excess, first_open)
                    kicked_off = coach_excess - bumped_to_first
                    cost = (
                        bumped_to_first * params.bump_coach_to_first_cost
                        + kicked_off * params.bump_off_plane_cost
                    )
                    exp_cost += p * cost
            terminal[c_sold, f_sold] = exp_cost
    return terminal


def clamp_prob(p: float) -> float:
    return min(1.0, max(0.0, p))


def dp_optimize(
    params: ModelParams,
    coach_max_sold: int,
    allow_coach_no_sale: bool = False,
    seasonal: bool = False,
    coach_prob_mult: float = 1.0,
    first_prob_mult: float = 1.0,
) -> Dict[str, object]:
    max_first = params.first_capacity
    terminal_cost = build_terminal_costs(params, coach_max_sold, max_first)
    v = np.zeros((params.days + 1, coach_max_sold + 1, max_first + 1))
    policy: List[np.ndarray] = []

    # Departure day: no revenue, only overbooking costs.
    v[0, :, :] = -terminal_cost

    coach_actions: List[Optional[int]] = list(range(len(params.coach_prices)))
    if allow_coach_no_sale:
        coach_actions.append(None)
    first_actions: List[int] = list(range(len(params.first_prices)))

    for d in range(1, params.days + 1):
        day_policy = np.zeros((coach_max_sold + 1, max_first + 1, 2), dtype=np.int16)
        t_elapsed = params.days - d
        season_mult = 0.75 + t_elapsed / 730.0 if seasonal else 1.0

        for c in range(coach_max_sold + 1):
            for f in range(max_first + 1):
                best_val = -1e18
                best_a = (0, 0)

                for c_action in coach_actions:
                    if c_action is None:
                        c_price = 0.0
                        p_c = 0.0
                    else:
                        c_price = float(params.coach_prices[c_action])
                        p_c = params.coach_sale_probs[c_action]

                    for f_action in first_actions:
                        f_price = float(params.first_prices[f_action])
                        p_f = params.first_sale_probs[f_action]

                        # Inventory + spillover (same order as typical class solutions):
                        # when first is sold out, add boost to coach sale probs, then force
                        # coach sale prob to 0 if coach is already at the overbooking cap.
                        p_c_eff = p_c
                        p_f_eff = p_f
                        if f >= max_first:
                            p_f_eff = 0.0
                            # Spillover only applies when a coach price is posted (not "no sale").
                            if c_action is not None:
                                p_c_eff = clamp_prob(p_c_eff + params.coach_when_first_sold_out_boost)
                        if c >= coach_max_sold:
                            p_c_eff = 0.0

                        p_c_eff = clamp_prob(p_c_eff * coach_prob_mult * season_mult)
                        p_f_eff = clamp_prob(p_f_eff * first_prob_mult * season_mult)

                        p00 = (1 - p_c_eff) * (1 - p_f_eff)
                        p10 = p_c_eff * (1 - p_f_eff)
                        p01 = (1 - p_c_eff) * p_f_eff
                        p11 = p_c_eff * p_f_eff

                        c1 = min(coach_max_sold, c + 1)
                        f1 = min(max_first, f + 1)

                        exp_rev = p_c_eff * c_price + p_f_eff * f_price
                        exp_future = (
                            p00 * v[d - 1, c, f]
                            + p10 * v[d - 1, c1, f]
                            + p01 * v[d - 1, c, f1]
                            + p11 * v[d - 1, c1, f1]
                        )
                        q = exp_rev + params.beta * exp_future

                        if q > best_val:
                            best_val = q
                            c_idx = -1 if c_action is None else c_action
                            best_a = (c_idx, f_action)

                v[d, c, f] = best_val
                day_policy[c, f, 0] = best_a[0]
                day_policy[c, f, 1] = best_a[1]
        policy.append(day_policy)

    return {
        "value": v,
        "policy": policy,  # index d-1 corresponds to d days remaining.
        "initial_value": float(v[params.days, 0, 0]),
        "coach_max_sold": coach_max_sold,
        "allow_coach_no_sale": allow_coach_no_sale,
        "seasonal": seasonal,
    }


def simulate_policy(
    params: ModelParams,
    solution: Dict[str, object],
    n_sims: int = 20000,
    seed: int = 2026,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    policy: List[np.ndarray] = solution["policy"]  # type: ignore[assignment]
    coach_max_sold: int = solution["coach_max_sold"]  # type: ignore[assignment]
    seasonal: bool = solution["seasonal"]  # type: ignore[assignment]

    profits = np.zeros(n_sims)
    overbook_event = np.zeros(n_sims, dtype=bool)
    kicked = np.zeros(n_sims)
    bump_costs = np.zeros(n_sims)

    for s in range(n_sims):
        c = 0
        f = 0
        discounted_profit = 0.0

        for t in range(params.days):
            d = params.days - t
            action = policy[d - 1][c, f]
            c_action = int(action[0])
            f_action = int(action[1])

            if c_action == -1:
                c_price = 0.0
                p_c = 0.0
            else:
                c_price = float(params.coach_prices[c_action])
                p_c = params.coach_sale_probs[c_action]

            f_price = float(params.first_prices[f_action])
            p_f = params.first_sale_probs[f_action] if f < params.first_capacity else 0.0

            if f >= params.first_capacity:
                p_f = 0.0
                if c_action != -1:
                    p_c = clamp_prob(p_c + params.coach_when_first_sold_out_boost)
            if c >= coach_max_sold:
                p_c = 0.0

            if seasonal:
                mult = 0.75 + t / 730.0
                p_c = clamp_prob(p_c * mult)
                p_f = clamp_prob(p_f * mult)

            sale_c = rng.random() < p_c
            sale_f = rng.random() < p_f

            if sale_c and c < coach_max_sold:
                c += 1
                discounted_profit += (params.beta**t) * c_price
            if sale_f and f < params.first_capacity:
                f += 1
                discounted_profit += (params.beta**t) * f_price

        coach_show = rng.binomial(c, params.coach_show_prob)
        first_show = rng.binomial(f, params.first_show_prob)
        coach_excess = max(0, coach_show - params.coach_capacity)
        first_open = max(0, params.first_capacity - first_show)
        bumped_to_first = min(coach_excess, first_open)
        kicked_off = coach_excess - bumped_to_first
        cost = bumped_to_first * params.bump_coach_to_first_cost + kicked_off * params.bump_off_plane_cost

        discounted_profit -= (params.beta**params.days) * cost
        profits[s] = discounted_profit
        overbook_event[s] = coach_excess > 0
        kicked[s] = kicked_off
        bump_costs[s] = cost

    return {
        "sim_mean_discounted_profit": float(np.mean(profits)),
        "sim_std_discounted_profit": float(np.std(profits)),
        "sim_p05_profit": float(np.quantile(profits, 0.05)),
        "sim_p95_profit": float(np.quantile(profits, 0.95)),
        "overbook_frequency": float(np.mean(overbook_event)),
        "kicked_frequency": float(np.mean(kicked > 0)),
        "avg_kicked_passengers": float(np.mean(kicked)),
        "avg_overbooking_cost": float(np.mean(bump_costs)),
        "std_overbooking_cost": float(np.std(bump_costs)),
        "profits": profits.tolist(),
    }


def save_plot_q2(caps: List[int], vals: List[float], plots_dir: Path) -> Path:
    p = plots_dir / "q2_profit_vs_overbooking_cap.png"
    plt.figure(figsize=(8, 5))
    plt.plot(caps, vals, marker="o")
    plt.xlabel("Coach overbooking allowance (seats over 100)")
    plt.ylabel("Expected discounted profit")
    plt.title("Q2: Profit by overbooking cap")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(p, dpi=160)
    plt.close()
    return p


def save_plot_q4(mults: List[float], vals: List[float], plots_dir: Path) -> Path:
    p = plots_dir / "q4_sensitivity_prob_multiplier.png"
    plt.figure(figsize=(8, 5))
    plt.plot(mults, vals, marker="o")
    plt.xlabel("Probability multiplier applied to sale probabilities")
    plt.ylabel("Expected discounted profit")
    plt.title("Q4: Sensitivity of profit to demand probabilities")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(p, dpi=160)
    plt.close()
    return p


def save_plot_q5_multiplier(params: ModelParams, plots_dir: Path) -> Path:
    p = plots_dir / "q5_seasonality_multiplier.png"
    t = np.arange(params.days)
    m = 0.75 + t / 730.0
    plt.figure(figsize=(8, 5))
    plt.plot(t, m)
    plt.xlabel("Day index (0=start of sales horizon)")
    plt.ylabel("Demand multiplier")
    plt.title("Q5: Seasonality demand multiplier by day")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(p, dpi=160)
    plt.close()
    return p


def save_plot_q6_hist(profits: List[float], title: str, out_name: str, plots_dir: Path) -> Path:
    p = plots_dir / out_name
    plt.figure(figsize=(8, 5))
    plt.hist(profits, bins=50, alpha=0.85)
    plt.xlabel("Discounted profit")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(p, dpi=160)
    plt.close()
    return p


def write_report_md(
    out_dir: Path,
    q1_val: float,
    q2_table: List[Dict[str, float]],
    q2_best_cap: int,
    q3_val: float,
    q4_rows: List[Dict[str, float]],
    q5_base: float,
    q5_seasonal: float,
    q6_base: Dict[str, float],
    q6_nosale: Dict[str, float],
) -> Path:
    p = out_dir / "project2_report.md"
    lines = [
        "# Project 2 - Dynamic Programming Airline Overbooking",
        "",
        "## Executive Summary",
        f"- Baseline Q1 expected discounted profit (coach cap +5): **{q1_val:,.2f}**.",
        f"- Best Q2 overbooking allowance: **{q2_best_cap}** seats over coach capacity.",
        f"- Q3 (coach no-sale control) expected discounted profit: **{q3_val:,.2f}**.",
        f"- Q5 seasonality changes expected discounted profit from **{q5_base:,.2f}** to **{q5_seasonal:,.2f}**.",
        "",
        "## Q1-Q3 Results",
        "### Q1 Baseline (+5 cap)",
        f"Expected discounted profit at initial state: {q1_val:,.2f}",
        "",
        "### Q2 Cap sweep",
        "| Cap | Expected Discounted Profit |",
        "|---:|---:|",
    ]
    for row in q2_table:
        lines.append(f"| {int(row['cap'])} | {row['expected_discounted_profit']:,.2f} |")

    lines.extend(
        [
            "",
            "### Q3 Alternative policy (four coach actions: low/medium/high price + no sale; max coach sold=130)",
            f"Expected discounted profit at initial state: {q3_val:,.2f}",
            "",
            "## Q4 Sensitivity",
            "| Probability Multiplier | Expected Discounted Profit |",
            "|---:|---:|",
        ]
    )
    for row in q4_rows:
        lines.append(f"| {row['multiplier']:.2f} | {row['expected_discounted_profit']:,.2f} |")

    lines.extend(
        [
            "",
            "## Q5 Seasonality",
            f"- Non-seasonal baseline policy value: {q5_base:,.2f}",
            f"- Seasonal policy value: {q5_seasonal:,.2f}",
            "",
            "## Q6 Simulation",
            "### Baseline family (best cap from Q2)",
            f"- Mean discounted profit: {q6_base['sim_mean_discounted_profit']:,.2f}",
            f"- Profit volatility (std): {q6_base['sim_std_discounted_profit']:,.2f}",
            f"- Coach overbook frequency: {q6_base['overbook_frequency']:.2%}",
            f"- Kicked-off frequency: {q6_base['kicked_frequency']:.2%}",
            f"- Avg kicked passengers: {q6_base['avg_kicked_passengers']:.4f}",
            f"- Avg overbooking cost: {q6_base['avg_overbooking_cost']:,.2f}",
            "",
            "### No-sale enhanced family (Q3 policy)",
            f"- Mean discounted profit: {q6_nosale['sim_mean_discounted_profit']:,.2f}",
            f"- Profit volatility (std): {q6_nosale['sim_std_discounted_profit']:,.2f}",
            f"- Coach overbook frequency: {q6_nosale['overbook_frequency']:.2%}",
            f"- Kicked-off frequency: {q6_nosale['kicked_frequency']:.2%}",
            f"- Avg kicked passengers: {q6_nosale['avg_kicked_passengers']:.4f}",
            f"- Avg overbooking cost: {q6_nosale['avg_overbooking_cost']:,.2f}",
            "",
            "## Q7 Business Recommendation",
            "- Compare the standard pricing-only policy against the pricing+no-sale policy.",
            "- If the no-sale policy produces similar profit with lower overbooking disruption, it is preferred for customer impact.",
            "- If pricing-only yields meaningfully higher expected value and disruption remains tolerable, use pricing-only with targeted safeguards.",
            "- Operationally, monitor demand calibration and retrain probabilities frequently.",
            "",
            "## Figures",
            "- outputs/plots/q2_profit_vs_overbooking_cap.png",
            "- outputs/plots/q4_sensitivity_prob_multiplier.png",
            "- outputs/plots/q5_seasonality_multiplier.png",
            "- outputs/plots/q6_profit_hist_baseline.png",
            "- outputs/plots/q6_profit_hist_nosale.png",
        ]
    )
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def write_report_pdf_from_md(out_dir: Path, md_path: Path) -> Path:
    from matplotlib.backends.backend_pdf import PdfPages

    pdf_path = out_dir / "project2_report.pdf"
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    with PdfPages(pdf_path) as pdf:
        page_lines = 42
        for i in range(0, len(lines), page_lines):
            fig = plt.figure(figsize=(8.5, 11))
            plt.axis("off")
            block = "\n".join(lines[i : i + page_lines])
            plt.text(0.02, 0.98, block, va="top", ha="left", family="monospace", fontsize=10)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    return pdf_path


def main() -> None:
    root = Path(__file__).resolve().parent
    dirs = ensure_dirs(root)
    out_dir = dirs["out"]
    plots_dir = dirs["plots"]
    params = ModelParams()

    # Q1
    q1_sol = dp_optimize(params, coach_max_sold=105, allow_coach_no_sale=False, seasonal=False)
    q1_val = q1_sol["initial_value"]  # type: ignore[assignment]

    # Q2
    q2_rows = []
    q2_solutions: Dict[int, Dict[str, object]] = {5: q1_sol}
    for cap in range(6, 21):
        sol = dp_optimize(params, coach_max_sold=params.coach_capacity + cap, allow_coach_no_sale=False, seasonal=False)
        q2_solutions[cap] = sol
    for cap in range(5, 21):
        val = float(q2_solutions[cap]["initial_value"])
        q2_rows.append({"cap": cap, "expected_discounted_profit": val})
    q2_best = max(q2_rows, key=lambda r: r["expected_discounted_profit"])
    q2_best_cap = int(q2_best["cap"])
    q2_best_sol = q2_solutions[q2_best_cap]
    save_plot_q2([int(r["cap"]) for r in q2_rows], [r["expected_discounted_profit"] for r in q2_rows], plots_dir)

    # Q3
    q3_sol = dp_optimize(params, coach_max_sold=130, allow_coach_no_sale=True, seasonal=False)
    q3_val = float(q3_sol["initial_value"])

    # Q4
    multipliers = [0.90, 0.95, 1.00, 1.05, 1.10]
    q4_rows = []
    for m in multipliers:
        sol = dp_optimize(
            params,
            coach_max_sold=params.coach_capacity + q2_best_cap,
            allow_coach_no_sale=False,
            seasonal=False,
            coach_prob_mult=m,
            first_prob_mult=m,
        )
        q4_rows.append({"multiplier": m, "expected_discounted_profit": float(sol["initial_value"])})
    save_plot_q4([r["multiplier"] for r in q4_rows], [r["expected_discounted_profit"] for r in q4_rows], plots_dir)

    # Q5
    q5_base = float(q2_best_sol["initial_value"])
    q5_seasonal_sol = dp_optimize(
        params,
        coach_max_sold=params.coach_capacity + q2_best_cap,
        allow_coach_no_sale=False,
        seasonal=True,
    )
    q5_seasonal = float(q5_seasonal_sol["initial_value"])
    save_plot_q5_multiplier(params, plots_dir)

    # Q6
    q6_base = simulate_policy(params, q2_best_sol, n_sims=20000, seed=2026)
    q6_nosale = simulate_policy(params, q3_sol, n_sims=20000, seed=2027)
    save_plot_q6_hist(
        q6_base["profits"],  # type: ignore[arg-type]
        "Q6 Simulation Profit Distribution (Baseline Family)",
        "q6_profit_hist_baseline.png",
        plots_dir,
    )
    save_plot_q6_hist(
        q6_nosale["profits"],  # type: ignore[arg-type]
        "Q6 Simulation Profit Distribution (No-Sale Family)",
        "q6_profit_hist_nosale.png",
        plots_dir,
    )
    # Large vectors not needed in summary JSON.
    q6_base_small = {k: v for k, v in q6_base.items() if k != "profits"}
    q6_nosale_small = {k: v for k, v in q6_nosale.items() if k != "profits"}

    # Q7 report artifacts
    md_report = write_report_md(
        out_dir=out_dir,
        q1_val=float(q1_val),
        q2_table=q2_rows,
        q2_best_cap=q2_best_cap,
        q3_val=q3_val,
        q4_rows=q4_rows,
        q5_base=q5_base,
        q5_seasonal=q5_seasonal,
        q6_base=q6_base_small,  # type: ignore[arg-type]
        q6_nosale=q6_nosale_small,  # type: ignore[arg-type]
    )
    pdf_report = write_report_pdf_from_md(out_dir, md_report)

    summary = {
        "q1_expected_discounted_profit": float(q1_val),
        "q2_results": q2_rows,
        "q2_best_cap": q2_best_cap,
        "q2_best_expected_discounted_profit": float(q2_best["expected_discounted_profit"]),
        "q3_expected_discounted_profit": q3_val,
        "q4_sensitivity": q4_rows,
        "q5_nonseasonal_profit": q5_base,
        "q5_seasonal_profit": q5_seasonal,
        "q6_baseline_policy": q6_base_small,
        "q6_no_sale_policy": q6_nosale_small,
        "files": {
            "report_markdown": str(md_report),
            "report_pdf": str(pdf_report),
            "plots_dir": str(plots_dir),
        },
    }
    (out_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
