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
git clone <YOUR-REPO-URL>
cd <YOUR-REPO-NAME>
pip install -r requirements.txt
```

## How to run

```bash
python market.py      # prints the market design and sanity checks
python task1_vi.py    # -> figures/fig1_value_iteration.png
python task2_pi.py    # -> figures/fig2_policy_iteration.png, Table 1 printed
python task3_mc.py    # -> figures/fig3_mc_gap.png, Table 2 printed
```

Seeds are fixed in each script, so re-running reproduces the reported results.

_(To be completed as each task is finished: runtime, seeds, tolerances.)_
