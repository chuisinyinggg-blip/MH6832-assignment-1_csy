"""
task1_vi.py — Task 1: value iteration (Sutton & Barto §4.4).

Starts from v_0 = 0 and applies the Bellman optimality operator
    v_{k+1}(x) = max_{a in A(x)} E_Z[ U(y) + gamma * v_k(Phi(y)) ],  y = x + a.Z
to every x in G in each sweep (synchronous update), with terminal values fixed
at 0. Stops when max_x |v_{k+1}(x) - v_k(x)| <= ETA.

Outputs
    figures/fig1_value_iteration.png / .pdf   Figure 1: v_k(x0) against sweep k
    results/task1_vi.npz                      final v and greedy policy (Task 2 check)

Run:  python task1_vi.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import market as mk

ETA = 1e-8          # stopping tolerance on the sup-norm change
MAX_SWEEPS = 10_000
HERE = os.path.dirname(os.path.abspath(__file__))


def q_values(R, P, feasible, v):
    """Q(x, a) = R(x, a) + gamma * sum_s' P(s' | x, a) v(s'); -inf if infeasible."""
    q = R + mk.GAMMA * (P @ v)
    return np.where(feasible, q, -np.inf)


def greedy(q):
    """Greedy action per state; ties go to the lowest menu index (fixed rule)."""
    return np.argmax(q, axis=1)


def value_iteration(R, P, feasible, eta=ETA, max_sweeps=MAX_SWEEPS):
    v = np.zeros(mk.N_STATES)            # v_0 = 0; v[LOW] = v[HIGH] = 0 always
    v_x0 = [v[mk.X0_IDX]]                # v_k(x0) for k = 0, 1, ...
    deltas = []
    for _ in range(max_sweeps):
        v_new = v.copy()
        v_new[:mk.M] = q_values(R, P, feasible, v).max(axis=1)
        delta = np.abs(v_new - v).max()
        v = v_new
        v_x0.append(v[mk.X0_IDX])
        deltas.append(delta)
        if delta <= eta:
            break
    policy = greedy(q_values(R, P, feasible, v))
    return v, policy, np.array(v_x0), np.array(deltas)


def plot_figure1(v_x0, policy, path_stem):
    k = np.arange(len(v_x0))
    final = v_x0[-1]
    a0 = mk.ACTION_NAMES[policy[mk.X0_IDX]]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666",
                         "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(k, v_x0, color="#257de0", lw=2, label=r"$v_k(x_0)$")
    ax.axhline(final, color="#666666", lw=1, ls="--")
    ax.annotate(f"final value {final:.4f}", xy=(k[-1], final),
                xytext=(-6, -14), textcoords="offset points",
                ha="right", color="#191919", fontsize=9)
    ax.set_xlabel("sweep $k$")
    ax.set_ylabel(r"$v_k(x_0)$,  $x_0 = $" + f"{mk.X0}")
    ax.set_xlim(0, k[-1])
    ax.set_ylim(0, final * 1.08)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Value iteration converges in {k[-1]} sweeps; "
                 f"greedy portfolio at $x_0$: {a0}",
                 fontsize=10, color="#191919", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    R, P, feasible = mk.build_mdp()
    v, policy, v_x0, deltas = value_iteration(R, P, feasible)
    n_sweeps = len(deltas)

    # Bound on distance to v*: ||v_k - v*|| <= gamma/(1-gamma) * ||v_k - v_{k-1}||
    err_bound = mk.GAMMA / (1 - mk.GAMMA) * deltas[-1]
    a0 = policy[mk.X0_IDX]

    print("=== Task 1: value iteration ===")
    print(f"tolerance eta          = {ETA:g}")
    print(f"sweeps to converge     = {n_sweeps}")
    print(f"final sup-norm change  = {deltas[-1]:.2e}")
    print(f"bound on |v_K - v*|    <= {err_bound:.2e}")
    print(f"v(x0 = {mk.X0})          = {v[mk.X0_IDX]:.6f}")
    print(f"greedy portfolio at x0 = {mk.ACTION_NAMES[a0]} "
          f"(cost {mk.COST[a0]:.0f})")

    print("\nGreedy policy by wealth band:")
    start = 0
    for i in range(1, mk.M + 1):
        if i == mk.M or policy[i] != policy[start]:
            lo, hi = mk.GRID[start], mk.GRID[i - 1]
            print(f"  x in [{lo:>3}, {hi:>3}]: {mk.ACTION_NAMES[policy[start]]}")
            start = i

    print("\nSelected wealth levels:")
    for x in (50, 75, 100, 125, 149):
        xi = x - mk.L
        print(f"  x = {x:>3}: v = {v[xi]:.4f}, a = {mk.ACTION_NAMES[policy[xi]]}")

    stem = os.path.join(HERE, "figures", "fig1_value_iteration")
    plot_figure1(v_x0, policy, stem)
    np.savez(os.path.join(HERE, "results", "task1_vi.npz"),
             v=v, policy=policy, v_x0=v_x0, deltas=deltas, eta=ETA)
    print(f"\nSaved {stem}.png/.pdf and results/task1_vi.npz")


if __name__ == "__main__":
    main()
