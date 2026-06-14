from __future__ import annotations
import os
import json
import math
from collections import defaultdict
from typing import Any
import numpy as np

# from cs336_scaling.config import Config

DATA_PATH = "data/isoflops_curves.json"

TARGET_C = 1e23


def load_curves(path: str = DATA_PATH) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def best_per_budget(rows: list[dict]) -> dict[float, tuple[int, float]]:
    by_budget = defaultdict(list)
    for r in rows:
        by_budget[r["compute_budget"]].append((r["parameters"], r["final_loss"]))

    best = {}
    for c, pts in by_budget.items():
        n_opt, loss = min(pts, key=lambda p: p[1])
        best[c] = (n_opt, loss)
    return best


def fit_power_law(xs: list[float], ys: list[float]) -> tuple[float, float]:
    logx = np.log(xs)
    logy = np.log(ys)
    a, b = np.polyfit(logx, logy, 1)
    return a, b


def main():
    rows = load_curves()
    best = best_per_budget(rows)

    budgets = sorted(best)
    n_opts = [best[c][0] for c in budgets]
    # losses = [best[c][1] for c in budgets]

    a, b = fit_power_law(budgets, n_opts)
    print(f"N_opt ~ C^{a:.4f}, intercept {b:.4f}")

    d_opts = [c / (6 * n) for c, n in zip(budgets, n_opts)]
    a_d, b_d = fit_power_law(budgets, d_opts)
    print(f"D_opt ~ C^{a_d:.4f}, intercept {b_d:.4f}")

    n_target = math.exp(a * math.log(TARGET_C) + b)
    d_target = math.exp(a_d * math.log(TARGET_C) + b_d)
    print(f"at C={TARGET_C:.1e}: N_opt={n_target:.3e} D_opt={d_target:.3e}")

    # print(6 * n_target * d_target, TARGET_C)

    # import matplotlib.pyplot as plt
    # plt.figure()
    # plt.loglog(budgets, n_opts, 'o')
    # plt.loglog(budgets, [math.exp(a*math.log(c)+b) for c in budgets], '-')
    # plt.xlabel('compute')
    # plt.ylabel('N_opt')
    # plt.savefig('isoflops_fit.png')

    return n_target, d_target


if __name__ == "__main__":
    n, d = main()
    # print(f"submit: N={n:.0f} D={d:.0f}")
    print("end")
