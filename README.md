# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Value iteration, policy iteration and first-visit Monte Carlo control for a
finite portfolio MDP with 10 binomial stocks.

## Files

| File | What it does |
|---|---|
| `market.py` | Shared model: stocks, wealth grid, portfolio menu, utility, exact transition kernel, sanity checks |
| `task1_vi.py` | Task 1 — value iteration (Figure 1) |
| `task2_pi.py` | Task 2 — policy iteration (Figure 2, Table 1) |
| `task3_mc.py` | Task 3 — first-visit MC control: exploring starts and two epsilon-greedy runs (Figure 3, Table 2) |

## Setup

Requires Python 3.10 or later.

```bash
git clone https://github.com/chuisinyinggg-blip/MH6832-assignment-1_csy.git
cd MH6832-assignment-1_csy
python3 -m pip install -r requirements.txt
```

## How to run

```bash
python3 market.py      # prints the market design and sanity checks
python3 task1_vi.py    # -> figures/fig1_value_iteration.png/.pdf, results/task1_vi.npz (~1 s)
python3 task2_pi.py    # -> figures/fig2_policy_iteration.png/.pdf, results/table1.tex, results/task2_pi.npz (~1 s)
python3 task3_mc.py    # -> figures/fig3_mc_gap.png/.pdf, results/table2.tex (~4 min)
```

Seeds are fixed in each script, so re-running reproduces the reported results.

## Task 1 — value iteration

Starts from v_0 = 0, synchronous Bellman-optimality sweeps over all 100 grid
states, terminal values fixed at 0, stopping tolerance eta = 1e-8 on
max_x |v_{k+1}(x) - v_k(x)|. Ties in the greedy step go to the lowest menu index.
Expected output: 272 sweeps, v(x0 = 100) = 13.759604, greedy portfolio at x0 =
Aggressive-100.

## Task 2 — policy iteration

Initial policy: Safe-50 (the cheapest portfolio, cost 50 = L) at every wealth
level. Each round evaluates the policy exactly by solving
(I - gamma P_pi) v = R_pi, then improves it greedily; when the current portfolio
is within 1e-10 of the best Q-value it is kept. Stops when the policy is
unchanged. The script also re-runs Task 1 and compares the two.
Expected output: 3 improvement rounds, v*(x0) = 13.759604,
max_x |v_PI - v_VI| = 1.1e-7, greedy policies identical at all 100 states.
The converged values are saved to `results/task2_pi.npz` as the benchmark v*.

## Task 3 — first-visit Monte Carlo control

Trains from sampled weekly returns only (each stock's up/down move drawn
independently). Three runs of 100,000 episodes each, every run with its own
q_hat_0 = 0, initial greedy policy Safe-50 everywhere, and the tie rule
"lowest menu index among the maximisers":

| Run | Start | Seed |
|---|---|---|
| Exploring starts | (X0, A0) uniform over all feasible pairs | 101 |
| epsilon-greedy, epsilon = 0.1 | x0 = 100 | 202 |
| epsilon-greedy, epsilon = 0.3 | x0 = 100 | 303 |

Checkpoints: n = 100, 300, 1k, 3k, 10k, 30k, 100k. Each frozen policy is
evaluated exactly under the known law (greedy for exploring starts,
epsilon-greedy kept for the epsilon runs) against v* from Task 2. The dashed
floors in Figure 3 are the best epsilon-soft policies, computed exactly.
Table 2 uses 10,000 fresh episodes per policy from x0 with seed 2026.

Pilot (`python task3_mc.py --pilot`): mean episode length from x0 is about
183 weeks under the initial policy, 106 under the optimal policy and 44 under
a uniform random policy, at roughly 1 ms per episode.

Runtime of the full script: about 4 minutes.

Expected output: final gaps 0.117 (exploring starts), 0.307 (epsilon = 0.1),
0.638 (epsilon = 0.3).
