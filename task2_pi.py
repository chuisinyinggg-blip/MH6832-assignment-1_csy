"""
task2_pi.py — Task 2: policy iteration (Sutton & Barto §§4.1-4.3).

Initial policy pi_0: the cheapest portfolio (Safe-50, cost 50 = L) at every
wealth level, which is feasible everywhere.

Each round j:
  1. Policy evaluation (exact, under the known market law): solve the linear
     system  v = R_pi + gamma * P_pi v  on G (terminal values are 0).
  2. Greedy improvement: pi_{j+1}(x) in argmax_a Q(x, a). In a tie (within
     TIE_TOL) the current portfolio is kept.
Stops when the policy is unchanged.

The result is compared with Task 1 (value iteration, recomputed here so this
script runs on its own). The converged value is saved as the benchmark v*.

Outputs
    figures/fig2_policy_iteration.png / .pdf   Figure 2: v_{pi_j}(x0) by round j
    results/table1.tex                          Table 1 (LaTeX rows)
    results/task2_pi.npz                        v*, optimal policy (used by Task 3)

Run:  python task2_pi.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import market as mk
from task1_vi import value_iteration, q_values

TIE_TOL = 1e-10                       # Q-values closer than this count as a tie
TABLE_WEALTH = (50, 60, 75, 100, 125, 149)
HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate_policy(R, P, policy):
    """Exact v_pi on G: solve (I - gamma * P_pi) v = R_pi."""
    idx = np.arange(mk.M)
    R_pi = R[idx, policy]
    P_pi = P[idx, policy, :mk.M]           # drop terminal columns (value 0)
    v_grid = np.linalg.solve(np.eye(mk.M) - mk.GAMMA * P_pi, R_pi)
    v = np.zeros(mk.N_STATES)
    v[:mk.M] = v_grid
    return v


def improve_policy(R, P, feasible, v, current):
    """Greedy step; keep the current portfolio if it is within TIE_TOL of the best."""
    q = q_values(R, P, feasible, v)
    best = q.max(axis=1)
    q_current = q[np.arange(mk.M), current]
    keep = q_current >= best - TIE_TOL
    return np.where(keep, current, np.argmax(q, axis=1))


def policy_iteration(R, P, feasible, initial_policy):
    policy = initial_policy.copy()
    policies, values = [], []
    while True:
        v = evaluate_policy(R, P, policy)
        policies.append(policy.copy())
        values.append(v)
        new_policy = improve_policy(R, P, feasible, v, policy)
        if np.array_equal(new_policy, policy):
            return policies, values
        policy = new_policy


def plot_figure2(values, policies, path_stem):
    j = np.arange(len(values))
    v_x0 = np.array([v[mk.X0_IDX] for v in values])

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666",
                         "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(j, v_x0, color="#257de0", lw=2, marker="o", ms=7,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    for jj, (val, pol) in enumerate(zip(v_x0, policies)):
        ax.annotate(f"{val:.4f}\n{mk.ACTION_NAMES[pol[mk.X0_IDX]]}",
                    xy=(jj, val), xytext=(0, -30 if jj == 0 else 10),
                    textcoords="offset points", ha="center",
                    fontsize=8, color="#191919")
    ax.set_xlabel("policy round $j$")
    ax.set_ylabel(r"$v_{\pi_j}(x_0)$,  $x_0 = $" + f"{mk.X0}")
    ax.set_xticks(j)
    lo, hi = v_x0.min(), v_x0.max()
    pad = (hi - lo) * 0.25
    ax.set_ylim(lo - 1.6 * pad, hi + pad)
    ax.set_xlim(-0.4, j[-1] + 0.4)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Policy iteration stabilises after {j[-1]} improvements; "
                 r"$v_{\pi}(x_0)$ = " + f"{v_x0[-1]:.4f}",
                 fontsize=10, color="#191919", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200)
    plt.close(fig)


def table1(policies, values, v_vi, pol_vi):
    """Portfolio at selected wealth levels for each round, plus the VI column."""
    names = mk.ACTION_NAMES
    head = ["x"] + [f"j={j}" for j in range(len(policies))] + ["VI"]
    rows = []
    for x in TABLE_WEALTH:
        xi = x - mk.L
        rows.append([str(x)] + [names[p[xi]] for p in policies]
                    + [names[pol_vi[xi]]])
    vrow = (["v(x0)"] + [f"{v[mk.X0_IDX]:.4f}" for v in values]
            + [f"{v_vi[mk.X0_IDX]:.4f}"])
    return head, rows, vrow


def main():
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    R, P, feasible = mk.build_mdp()
    pi0 = np.full(mk.M, mk.ACTION_NAMES.index("Safe-50"))
    assert feasible[np.arange(mk.M), pi0].all()

    policies, values = policy_iteration(R, P, feasible, pi0)
    v_star, pol_star = values[-1], policies[-1]

    # --- Task 1 for comparison ---
    v_vi, pol_vi, _, deltas = value_iteration(R, P, feasible)
    vi_bound = mk.GAMMA / (1 - mk.GAMMA) * deltas[-1]
    gap = np.abs(v_star[:mk.M] - v_vi[:mk.M]).max()

    print("=== Task 2: policy iteration ===")
    print(f"initial policy pi_0    = Safe-50 everywhere")
    print(f"evaluation             = exact linear solve")
    print(f"tie tolerance          = {TIE_TOL:g} (keep current portfolio)")
    print(f"improvement rounds     = {len(policies) - 1} "
          f"(policy unchanged after round {len(policies) - 1})")
    print("\nv_pi_j(x0) by round:")
    for j, (v, p) in enumerate(zip(values, policies)):
        changed = "" if j == 0 else \
            f"  ({int((p != policies[j - 1]).sum())} states changed)"
        print(f"  j={j}: {v[mk.X0_IDX]:.6f}  a(x0) = "
              f"{mk.ACTION_NAMES[p[mk.X0_IDX]]}{changed}")

    print("\n=== Agreement with Task 1 ===")
    print(f"max_x |v_PI - v_VI|    = {gap:.2e}  "
          f"(VI error bound {vi_bound:.2e})")
    diff = np.flatnonzero(pol_star != pol_vi)
    if diff.size == 0:
        print("greedy policies agree at all 100 wealth levels")
    else:
        q = q_values(R, P, feasible, v_star)
        for xi in diff:
            d = q[xi, pol_star[xi]] - q[xi, pol_vi[xi]]
            print(f"  x={mk.GRID[xi]}: PI {mk.ACTION_NAMES[pol_star[xi]]} vs "
                  f"VI {mk.ACTION_NAMES[pol_vi[xi]]}, Q gap {d:.2e}"
                  f"{' (tie)' if abs(d) <= 1e-6 else ''}")

    head, rows, vrow = table1(policies, values, v_vi, pol_vi)
    print("\nTable 1: portfolio by policy round")
    w = 15
    print("".join(f"{h:<{w}}" for h in head))
    for r in rows + [vrow]:
        print("".join(f"{c:<{w}}" for c in r))

    with open(os.path.join(HERE, "results", "table1.tex"), "w") as f:
        f.write(" & ".join(head) + r" \\ \hline" + "\n")
        for r in rows:
            f.write(" & ".join(r) + r" \\" + "\n")
        f.write(r"\hline" + "\n" + " & ".join(vrow) + r" \\" + "\n")

    stem = os.path.join(HERE, "figures", "fig2_policy_iteration")
    plot_figure2(values, policies, stem)
    np.savez(os.path.join(HERE, "results", "task2_pi.npz"),
             v_star=v_star, policy_star=pol_star,
             v_x0_rounds=np.array([v[mk.X0_IDX] for v in values]))
    print(f"\nSaved {stem}.png/.pdf, results/table1.tex, results/task2_pi.npz")
    print(f"Benchmark v*(x0) = {v_star[mk.X0_IDX]:.6f}")


if __name__ == "__main__":
    main()
