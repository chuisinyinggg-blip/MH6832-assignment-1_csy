"""
task3_mc.py — Task 3: first-visit Monte Carlo control (Sutton & Barto §§5.3-5.4).

Learns from SAMPLED weekly returns only (the known law is used only to
evaluate frozen policies for Figure 3). Three runs, each with its own
q_hat_0 = 0 and the fixed tie rule "lowest menu index among the maximisers":

  ES      exploring starts: (X0, A0) uniform over all feasible (x, a) pairs,
          then follow the current deterministic greedy policy.
  eps=0.1 on-policy epsilon-greedy, start at x0.
  eps=0.3 on-policy epsilon-greedy, start at x0.

After each episode n: for every visited (x, a), update the sample mean
q_hat_n(x, a) with the discounted return from its FIRST visit; at every
visited x set g_n(x) = argmax_a q_hat_n(x, a). Unvisited states keep their
previous g. Initial greedy policy g_0 = Safe-50 everywhere (as in Task 2).

Figure 3: gap v*(x0) - v_{pi_n}(x0) at checkpoints, where each frozen pi_n is
evaluated exactly under the known law (greedy for ES; epsilon-greedy kept for
the two epsilon runs). v* is the policy-iteration benchmark from Task 2.

Table 2: final ES policy and final eps=0.1 policy each run from x0 on the same
number of fresh episodes (new seed); exit fractions and mean weeks to exit.

Run:  python task3_mc.py            full experiment
      python task3_mc.py --pilot    pilot of episode lengths and speed only
"""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import market as mk
from task2_pi import evaluate_policy, policy_iteration

# --------------------------------------------------------------------------
# Experiment settings (all reported in the README / report)
# --------------------------------------------------------------------------
SEED_TRAIN = {"ES": 101, "eps=0.1": 202, "eps=0.3": 303}
SEED_TEST = 2026
EPSILONS = {"eps=0.1": 0.1, "eps=0.3": 0.3}
N_EPISODES = 100_000                       # training budget per run
CHECKPOINTS = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
N_TEST = 10_000                            # fresh episodes per policy, Table 2
INIT_ACTION = mk.ACTION_NAMES.index("Safe-50")
HERE = os.path.dirname(os.path.abspath(__file__))

FEAS = [mk.feasible_actions(x) for x in range(mk.M)]
ES_PAIRS = [(x, a) for x in range(mk.M) for a in FEAS[x]]


# --------------------------------------------------------------------------
# Simulator: samples Z stock by stock (independent Bernoulli up/down moves)
# --------------------------------------------------------------------------
class Market:
    """Draws weekly return vectors in buffered batches for speed.

    Each row of the buffer is one week: Z_i = r_i^+ if U_i < p_i else r_i^-,
    with U_i ~ Uniform(0,1) independent across stocks and weeks. The dollar
    gain a.Z is precomputed for every menu portfolio.
    """

    def __init__(self, rng, batch=200_000):
        self.rng, self.batch = rng, batch
        self._refill()

    def _refill(self):
        z = mk.sample_returns(self.rng, size=self.batch)     # (batch, d)
        self.gains = z @ mk.ACTIONS.T                         # (batch, n_actions)
        self.i = 0

    def step(self, x_idx, a):
        """One week from grid state x_idx with portfolio a -> (reward, next)."""
        if self.i == self.batch:
            self._refill()
        y = mk.GRID[x_idx] + self.gains[self.i, a]
        self.i += 1
        return float(mk.utility(y)), int(mk.project(y))


def run_episode(market, x0, a0, act):
    """Simulate to exit. a0 is the first action; act(x) chooses later ones."""
    states, actions, rewards = [], [], []
    x, a = x0, a0
    while True:
        r, nxt = market.step(x, a)
        states.append(x); actions.append(a); rewards.append(r)
        if nxt >= mk.M:                      # Low or High: absorbing
            return states, actions, rewards, nxt
        x = nxt
        a = act(x)


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------
def greedy_from_q(q, x):
    """argmax over feasible actions; ties -> lowest menu index."""
    f = FEAS[x]
    return int(f[np.argmax(q[x, f])])


def policy_matrix(g, eps):
    """pi(a|x): epsilon-greedy around g (eps = 0 gives the greedy policy)."""
    pi = np.zeros((mk.M, mk.N_ACTIONS))
    for x in range(mk.M):
        f = FEAS[x]
        pi[x, f] = eps / len(f)
        pi[x, g[x]] += 1 - eps
    return pi


def evaluate_stochastic(R, P, pi):
    """Exact v_pi on G for a stochastic policy pi(a|x)."""
    R_pi = (pi * R).sum(axis=1)
    P_pi = np.einsum("xa,xas->xs", pi, P)[:, :mk.M]
    v = np.linalg.solve(np.eye(mk.M) - mk.GAMMA * P_pi, R_pi)
    return v


def best_eps_soft(R, P, feasible, eps, g_start):
    """Best epsilon-greedy policy (Sutton & Barto §5.4), by exact policy
    iteration within the epsilon-soft class. This is the limit on-policy
    epsilon-greedy MC can reach, so it is the floor of its gap in Figure 3."""
    from task1_vi import q_values
    g = g_start.copy()
    while True:
        v = np.zeros(mk.N_STATES)
        v[:mk.M] = evaluate_stochastic(R, P, policy_matrix(g, eps))
        g_new = np.argmax(q_values(R, P, feasible, v), axis=1)
        if np.array_equal(g_new, g):
            return g, v
        g = g_new


# --------------------------------------------------------------------------
# First-visit MC control
# --------------------------------------------------------------------------
def mc_control(method, eps, seed, R, P, v_star_x0):
    rng = np.random.default_rng(seed)
    market = Market(rng)
    q = np.zeros((mk.M, mk.N_ACTIONS))
    n = np.zeros((mk.M, mk.N_ACTIONS))
    g = np.full(mk.M, INIT_ACTION)
    log = []                                   # (episode, gap, g(x0))
    eval_eps = 0.0 if method == "ES" else eps

    def act(x):
        if method == "ES" or rng.random() >= eps:
            return int(g[x])
        return int(rng.choice(FEAS[x]))

    for ep in range(1, N_EPISODES + 1):
        if method == "ES":
            x0, a0 = ES_PAIRS[rng.integers(len(ES_PAIRS))]
        else:
            x0 = mk.X0_IDX
            a0 = act(x0)
        S, A, Rw, _ = run_episode(market, x0, a0, act)

        # discounted returns G_t, computed backwards
        T = len(Rw)
        G = np.empty(T)
        acc = 0.0
        for t in range(T - 1, -1, -1):
            acc = Rw[t] + mk.GAMMA * acc
            G[t] = acc

        # first visit of each (x, a)
        seen = set()
        visited_x = set()
        for t in range(T):
            sa = (S[t], A[t])
            visited_x.add(S[t])
            if sa in seen:
                continue
            seen.add(sa)
            n[sa] += 1
            q[sa] += (G[t] - q[sa]) / n[sa]

        # policy improvement at visited states only
        for x in visited_x:
            g[x] = greedy_from_q(q, x)

        if ep in CHECKPOINTS:
            v = evaluate_stochastic(R, P, policy_matrix(g, eval_eps))
            log.append((ep, v_star_x0 - v[mk.X0_IDX], int(g[mk.X0_IDX])))

    return g, q, n, log


# --------------------------------------------------------------------------
# Testing and pilot
# --------------------------------------------------------------------------
def test_policy(g, eps, seed, n_episodes):
    rng = np.random.default_rng(seed)
    market = Market(rng)

    def act(x):
        if eps > 0 and rng.random() < eps:
            return int(rng.choice(FEAS[x]))
        return int(g[x])

    lengths, exits = [], []
    for _ in range(n_episodes):
        S, _, _, end = run_episode(market, mk.X0_IDX, act(mk.X0_IDX), act)
        lengths.append(len(S))
        exits.append(end)
    lengths, exits = np.array(lengths), np.array(exits)
    return {"low": np.mean(exits == mk.LOW), "high": np.mean(exits == mk.HIGH),
            "weeks": lengths.mean(), "weeks_sd": lengths.std(ddof=1),
            "weeks_max": lengths.max()}


def pilot(pol_star):
    print("=== Pilot: episode lengths from x0 (2,000 episodes each) ===")
    cases = {
        "Safe-50 everywhere (initial policy)": (np.full(mk.M, INIT_ACTION), 0.0),
        "optimal policy (Task 2)": (pol_star, 0.0),
        "uniform random": (pol_star, 1.0),
    }
    for name, (g, eps) in cases.items():
        t0 = time.time()
        s = test_policy(g, eps, seed=7, n_episodes=2_000)
        dt = time.time() - t0
        print(f"{name:<36} mean {s['weeks']:6.1f} wk  sd {s['weeks_sd']:5.1f}"
              f"  max {s['weeks_max']:4d}  Low {s['low']:.2f}  High "
              f"{s['high']:.2f}  ({dt / 2_000 * 1e3:.2f} ms/episode)")


# --------------------------------------------------------------------------
# Figure 3 and main
# --------------------------------------------------------------------------
COLORS = {"ES": "#257de0", "eps=0.1": "#eb6834", "eps=0.3": "#1b9e77"}
MARKERS = {"ES": "o", "eps=0.1": "s", "eps=0.3": "^"}


def plot_figure3(logs, floors, path_stem):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666",
                         "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for name, log in logs.items():
        ep = [r[0] for r in log]
        gap = [max(r[1], 1e-6) for r in log]      # floor for log axis
        label = "exploring starts" if name == "ES" else \
            r"$\varepsilon$-greedy, $\varepsilon$ = " + name.split("=")[1]
        ax.plot(ep, gap, color=COLORS[name], lw=2, marker=MARKERS[name],
                ms=7, markeredgecolor="white", markeredgewidth=1.5,
                label=label, zorder=3)
        ax.annotate(label.replace("exploring starts", "ES"),
                    xy=(ep[-1], gap[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center",
                    fontsize=8, color="#191919")
    for name, floor in floors.items():
        ax.axhline(floor, color=COLORS[name], lw=1, ls="--", alpha=0.8)
    ax.plot([], [], color="#666666", lw=1, ls="--",
            label=r"best $\varepsilon$-soft policy (floor)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training episodes $n$")
    ax.set_ylabel(r"$v^*(x_0) - v_{\pi_n}(x_0)$")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(right=CHECKPOINTS[-1] * 4)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Gap to the optimal value at $x_0$ during MC training",
                 fontsize=10, color="#191919", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    R, P, feasible = mk.build_mdp()
    policies, values = policy_iteration(
        R, P, feasible, np.full(mk.M, INIT_ACTION))
    pol_star, v_star = policies[-1], values[-1]
    v_star_x0 = v_star[mk.X0_IDX]

    if "--pilot" in sys.argv:
        pilot(pol_star)
        return

    print("=== Task 3: first-visit MC control ===")
    print(f"benchmark v*(x0) = {v_star_x0:.6f} (policy iteration)")
    print(f"episodes per run = {N_EPISODES}, checkpoints = {CHECKPOINTS}")
    print(f"seeds = {SEED_TRAIN}, test seed = {SEED_TEST}")

    runs = {"ES": None, "eps=0.1": EPSILONS["eps=0.1"],
            "eps=0.3": EPSILONS["eps=0.3"]}
    results, logs = {}, {}
    for name, eps in runs.items():
        t0 = time.time()
        method = "ES" if name == "ES" else "eps"
        g, q, n, log = mc_control(method, eps, SEED_TRAIN[name], R, P,
                                  v_star_x0)
        results[name], logs[name] = (g, q, n), log
        agree = (g == pol_star).mean()
        print(f"\n[{name}] {time.time() - t0:.0f} s; final greedy policy "
              f"matches optimal at {agree:.0%} of states")
        print(f"  {'n':>7}  {'gap':>10}  g_n(x0)")
        for ep, gap, a in log:
            print(f"  {ep:>7}  {gap:>10.5f}  {mk.ACTION_NAMES[a]}")

    print("\n=== Floor for the epsilon runs: best epsilon-soft policy ===")
    floors = {}
    for name, eps in EPSILONS.items():
        g_eps, v_eps = best_eps_soft(R, P, feasible, eps, pol_star)
        floors[name] = v_star_x0 - v_eps[mk.X0_IDX]
        print(f"  {name}: gap floor {floors[name]:.5f}, its greedy choice at "
              f"x0 = {mk.ACTION_NAMES[g_eps[mk.X0_IDX]]}")

    plot_figure3(logs, floors, os.path.join(HERE, "figures", "fig3_mc_gap"))

    # ---- Table 2 ----
    print(f"\n=== Table 2: {N_TEST} fresh episodes from x0 "
          f"(seed {SEED_TEST}) ===")
    table_cases = {
        "ES (greedy)": (results["ES"][0], 0.0),
        "eps=0.1 (eps-greedy)": (results["eps=0.1"][0], 0.1),
        "optimal (reference)": (pol_star, 0.0),
    }
    rows = []
    print(f"{'policy':<22} {'g(x0)':<15} {'Low':>6} {'High':>6} "
          f"{'mean wk':>8} {'sd':>6}")
    for name, (g, eps) in table_cases.items():
        s = test_policy(g, eps, SEED_TEST, N_TEST)
        a0 = mk.ACTION_NAMES[g[mk.X0_IDX]]
        rows.append((name, a0, s))
        print(f"{name:<22} {a0:<15} {s['low']:>6.3f} {s['high']:>6.3f} "
              f"{s['weeks']:>8.1f} {s['weeks_sd']:>6.1f}")

    with open(os.path.join(HERE, "results", "table2.tex"), "w") as f:
        f.write(r"Policy & $g(x_0)$ & Low & High & Mean weeks \\ \hline" + "\n")
        for name, a0, s in rows:
            f.write(f"{name} & {a0} & {s['low']:.3f} & {s['high']:.3f} & "
                    f"{s['weeks']:.1f} \\\\\n")

    np.savez(os.path.join(HERE, "results", "task3_mc.npz"),
             **{f"g_{k}": v[0] for k, v in results.items()},
             **{f"q_{k}": v[1] for k, v in results.items()},
             **{f"log_{k}": np.array(v) for k, v in logs.items()})
    print("\nSaved figures/fig3_mc_gap.png/.pdf, results/table2.tex, "
          "results/task3_mc.npz")


if __name__ == "__main__":
    main()
