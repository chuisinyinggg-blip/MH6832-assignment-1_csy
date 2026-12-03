"""
market.py — shared model for MH6832 Assignment 1 (Tasks 1-3).

Defines the binomial market, wealth grid, portfolio menu and utility, and
builds the exact finite MDP used by every task:

    R[x, a]      expected one-step reward  E_Z[U_alpha(Y)]   (Y = x + a.Z)
    P[x, a, s']  transition probabilities over G + {Low, High}
    feasible[x, a]  True if b(a) <= x

Run `python market.py` to print the design tables and the sanity checks
required by the brief.
"""

import itertools
import numpy as np

# ---------------------------------------------------------------------------
# 1. Market: d = 10 independent binomial stocks
# ---------------------------------------------------------------------------
D_STOCKS = 10
# pairwise distinct up-probabilities, 0.45, 0.47, ..., 0.63
P_UP = np.round(0.45 + 0.02 * np.arange(D_STOCKS), 2)
# low-p stocks are volatile (big up, big down); high-p stocks are calm
R_UP = np.round(np.linspace(0.13, 0.03, D_STOCKS), 4)     # r_i^+ > 0
R_DOWN = np.round(np.linspace(-0.06, -0.02, D_STOCKS), 4)  # r_i^- in (-1, 0)

# ---------------------------------------------------------------------------
# 2. Wealth grid: whole-dollar grid on [L, H)
# ---------------------------------------------------------------------------
L, X0, H = 50, 100, 150
GRID = np.arange(L, H, 1)          # G = {50, 51, ..., 149}, m = 100
M = len(GRID)
LOW, HIGH = M, M + 1               # indices of the two absorbing states
N_STATES = M + 2
X0_IDX = int(np.where(GRID == X0)[0][0])

# ---------------------------------------------------------------------------
# 3. Preferences
# ---------------------------------------------------------------------------
ALPHA = 0.01   # CARA coefficient; U(50)=0.39, U(100)=0.63, U(150)=0.78
GAMMA = 0.95   # weekly discount factor


def utility(y):
    """U_alpha(y) = 1 - exp(-alpha * y)."""
    return 1.0 - np.exp(-ALPHA * np.asarray(y, dtype=float))


# ---------------------------------------------------------------------------
# 4. Portfolio menu D (dollar amounts in each stock)
# ---------------------------------------------------------------------------
def _spread(total, stocks):
    a = np.zeros(D_STOCKS)
    a[list(stocks)] = total / len(stocks)
    return a


MENU = {
    "Safe-50":       _spread(50, [7, 8, 9]),          # calm stocks, small
    "Safe-90":       _spread(90, [6, 7, 8, 9]),       # calm stocks, larger
    "Balanced-50":   _spread(50, range(10)),          # equal weight, small
    "Balanced-100":  _spread(100, range(10)),         # equal weight, full
    "Growth-75":     _spread(75, [0, 1, 2, 3, 4]),    # volatile half
    "Aggressive-50": _spread(50, [0, 1, 2]),          # most volatile, small
    "Aggressive-100": _spread(100, [0, 1, 2, 3]),     # most volatile, full
}
ACTION_NAMES = list(MENU.keys())
ACTIONS = np.array([MENU[k] for k in ACTION_NAMES])   # shape (n_actions, d)
N_ACTIONS = len(ACTIONS)
COST = ACTIONS.sum(axis=1)                            # b(a)

# ---------------------------------------------------------------------------
# 5. Enumerate all 2^d return outcomes once
# ---------------------------------------------------------------------------
_UPS = np.array(list(itertools.product([1, 0], repeat=D_STOCKS)), dtype=bool)
OUTCOME_Z = np.where(_UPS, R_UP, R_DOWN)                       # (1024, d)
OUTCOME_PROB = np.prod(np.where(_UPS, P_UP, 1 - P_UP), axis=1)  # (1024,)
GAINS = OUTCOME_Z @ ACTIONS.T                                   # (1024, n_actions)


def project(y):
    """Phi_G: map pre-projection wealth y to a state index."""
    y = np.asarray(y, dtype=float)
    idx = np.floor(y + 1e-9).astype(int) - L        # whole-dollar grid
    idx = np.where(y < L, LOW, idx)
    idx = np.where(y >= H, HIGH, idx)
    return idx


def feasible_actions(x_idx):
    """Indices of actions a with b(a) <= x."""
    return np.flatnonzero(COST <= GRID[x_idx] + 1e-9)


def build_mdp():
    """Exact expected rewards and transition kernel under the known law."""
    R = np.zeros((M, N_ACTIONS))
    P = np.zeros((M, N_ACTIONS, N_STATES))
    feasible = np.zeros((M, N_ACTIONS), dtype=bool)
    for xi, x in enumerate(GRID):
        for ai in feasible_actions(xi):
            feasible[xi, ai] = True
            y = x + GAINS[:, ai]
            R[xi, ai] = OUTCOME_PROB @ utility(y)
            np.add.at(P[xi, ai], project(y), OUTCOME_PROB)
    return R, P, feasible


def sample_returns(rng, size=None):
    """Sample weekly return vector(s) Z from the binomial law (for Task 3)."""
    shape = (D_STOCKS,) if size is None else (size, D_STOCKS)
    ups = rng.random(shape) < P_UP
    return np.where(ups, R_UP, R_DOWN)


# ---------------------------------------------------------------------------
# 6. Sanity checks required by the brief
# ---------------------------------------------------------------------------
def portfolio_stats():
    mean = OUTCOME_PROB @ GAINS
    var = OUTCOME_PROB @ (GAINS - mean) ** 2
    all_down = ACTIONS @ R_DOWN          # gain in the all-down week (< 0)
    return mean, var, all_down


def run_checks(R, P, feasible):
    mean, var, all_down = portfolio_stats()
    ok = True

    print("\n=== Stocks ===")
    print(f"{'i':>2} {'p_i':>5} {'r+':>6} {'r-':>6} {'E[Z]':>8} {'SD[Z]':>7}")
    for i in range(D_STOCKS):
        ez = P_UP[i] * R_UP[i] + (1 - P_UP[i]) * R_DOWN[i]
        sd = (R_UP[i] - R_DOWN[i]) * np.sqrt(P_UP[i] * (1 - P_UP[i]))
        print(f"{i:>2} {P_UP[i]:>5.2f} {R_UP[i]:>6.3f} {R_DOWN[i]:>6.3f} "
              f"{ez:>8.4f} {sd:>7.4f}")

    print("\n=== Portfolio menu ===")
    print(f"{'name':<15} {'cost':>5} {'E[a.Z]':>8} {'SD[a.Z]':>8} "
          f"{'all-down':>9} {'feasible@x0':>12}")
    for k, name in enumerate(ACTION_NAMES):
        print(f"{name:<15} {COST[k]:>5.0f} {mean[k]:>8.3f} "
              f"{np.sqrt(var[k]):>8.3f} {all_down[k]:>9.3f} "
              f"{str(COST[k] <= X0):>12}")

    print("\n=== Checks ===")
    # (a) min cost <= L so every grid state has a feasible action
    c1 = COST.min() <= L and feasible.any(axis=1).all()
    print(f"[{'OK' if c1 else 'FAIL'}] min b(a) = {COST.min():.0f} <= L = {L}")
    ok &= c1

    # (b) nontrivial menu at x0: E and Var both strictly higher
    fx0 = feasible_actions(X0_IDX)
    pairs = [(a, b) for a in fx0 for b in fx0
             if mean[a] > mean[b] and var[a] > var[b]]
    c2 = len(pairs) > 0
    ok &= c2
    if c2:
        a, b = max(pairs, key=lambda p: mean[p[0]] - mean[p[1]])
        print(f"[OK] nontrivial menu: {ACTION_NAMES[a]} (E={mean[a]:.3f}, "
              f"SD={np.sqrt(var[a]):.3f}) vs {ACTION_NAMES[b]} "
              f"(E={mean[b]:.3f}, SD={np.sqrt(var[b]):.3f})")
    else:
        print("[FAIL] no risk-return pair at x0")

    # (c) High reachable from x0 under some admissible policy
    reach = {X0_IDX}
    frontier = [X0_IDX]
    while frontier:
        s = frontier.pop()
        if s >= M:
            continue
        nxt = np.flatnonzero((P[s][feasible[s]] > 0).any(axis=0))
        for t in nxt:
            if t not in reach:
                reach.add(t)
                frontier.append(t)
    c3 = HIGH in reach
    ok &= c3
    print(f"[{'OK' if c3 else 'FAIL'}] High reachable from x0")

    # (d) forced exit: every all-down week loses >= one grid step ($1),
    #     so m = M consecutive all-down weeks force Low => tau < inf a.s.
    c4 = (-all_down).min() >= 1.0
    ok &= c4
    print(f"[{'OK' if c4 else 'FAIL'}] smallest all-down loss = "
          f"${(-all_down).min():.2f} >= grid step $1 "
          f"=> {M} all-down weeks force exit")

    # (e) kernel rows sum to 1 for feasible pairs
    c5 = np.allclose(P[feasible].sum(axis=1), 1.0)
    ok &= c5
    print(f"[{'OK' if c5 else 'FAIL'}] transition rows sum to 1")

    print(f"\nGrid: {M} states [{L}, {H}), x0 = {X0}, alpha = {ALPHA}, "
          f"gamma = {GAMMA}, {len(OUTCOME_PROB)} outcomes per step")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    R, P, feasible = build_mdp()
    run_checks(R, P, feasible)
