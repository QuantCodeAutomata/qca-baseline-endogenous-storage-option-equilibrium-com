# Endogenous Storage-Option Equilibrium

A complete Python implementation of the continuous-time storable-commodity model from the paper
on endogenous storage-option equilibrium. The speculative price function `f(x)` is computed as
the fixed point of the storage-option operator via monotone finite differences, policy iteration,
and an asymptotic Robin far-field boundary condition.

## Model

```
Equilibrium:  f = T f
where:        (T h)(x) = sup_τ E_x[ e^{−rτ} P(X_τ^h) ]
              dX_t = [(m−δ)X_t − (1−δ)Q(h(X_t))] dt + σ X_t dB_t
              P(x) = (b − ax)⁺,   Q(p) = (b − Π_{[0,b]}(p)) / a
```

**Baseline parameters:** `a=0.05, b=0.20, r=0.05, δ=0.15, m=0, σ=0.25`

---

## Repository Structure

```
├── src/                  Core numerical modules
│   ├── primitives.py     Economic primitives: P, Q, ModelParams, xi_minus
│   ├── grid.py           Uniform grid generation and normalization
│   ├── operator.py       Monotone upwind finite-difference operator assembly
│   ├── obstacle.py       Policy iteration solver for the obstacle problem
│   ├── fixed_point.py    Outer fixed-point iteration (T h → f)
│   ├── diagnostics.py    Admissibility, monotonicity, complementarity checks
│   ├── plotting.py       Visualization utilities
│   └── monte_carlo.py    Log-Euler simulation for MC validation and tau* distribution
│
├── exp/                  Experiment scripts
│   ├── exp_1_baseline.py          Baseline equilibrium + convergence diagnostics
│   ├── exp_2_grid_convergence.py  Nested-grid spatial convergence study
│   ├── exp_3_boundary_sensitivity.py  Robin vs zero-Dirichlet boundary comparison
│   ├── exp_4_comparative_statics.py   One-at-a-time & volatility comparative statics
│   ├── exp_5_normalization.py     Scaling collapse across (a, b) pairs
│   ├── exp_6_mc_validation.py     Monte Carlo first-passage validation
│   └── exp_7_selling_times.py     Distribution of optimal selling times
│
├── tests/                pytest test suite (190 tests, fast + slow marks)
│   ├── test_primitives.py
│   ├── test_grid.py
│   ├── test_operator.py
│   ├── test_obstacle.py
│   ├── test_fixed_point.py
│   ├── test_diagnostics.py
│   └── test_experiments.py
│
├── data/                 Placeholder (no empirical data; model is fully synthetic)
├── results/              Output tables, figures, and RESULTS.md
└── pyproject.toml        Package configuration and pytest settings
```

---

## Installation

```bash
pip install -e .
# or, with optional speed-up:
pip install numba
```

Dependencies (all available in the standard scientific Python stack):

```
numpy >= 1.26
scipy >= 1.14
pandas >= 2.2
matplotlib
seaborn
pytest
```

---

## Running Experiments

Each experiment script is self-contained and writes outputs to `results/exp_N/`:

```bash
# Baseline equilibrium (fast, ~5 s on 201-node grid)
python exp/exp_1_baseline.py

# Grid convergence (slow, ~3 min — runs 201/401/801/1601 grids)
python exp/exp_2_grid_convergence.py

# Boundary condition sensitivity
python exp/exp_3_boundary_sensitivity.py

# Comparative statics (batch of ~30 PDE solves)
python exp/exp_4_comparative_statics.py

# Normalization / scaling collapse
python exp/exp_5_normalization.py

# Monte Carlo validation (MC cross-check against PDE values)
python exp/exp_6_mc_validation.py

# Selling-time distribution
python exp/exp_7_selling_times.py
```

---

## Running Tests

```bash
# Fast suite (~70 s) — skips slow full-grid solves
pytest                       # uses pyproject.toml default: -m "not slow"

# Full suite including slow tests (~3 min)
pytest --run-slow -m ""
```

---

## Key Results Summary

| Experiment | Key Finding |
|---|---|
| Exp 1 | Baseline equilibrium converges in ~14–17 outer iterations; all admissibility checks pass |
| Exp 2 | ~First-order spatial convergence (EOC 1.2–1.6); x\*=0.18, y\*=0.045 at 1601 nodes |
| Exp 3 | Robin BC reduces truncation error by **100×** vs zero Dirichlet at right tail |
| Exp 4 | Higher σ → higher storage premium; higher r → wider immediate-sale region |
| Exp 5 | Normalized curves f/b vs y collapse to machine precision across proportional (a,b) pairs |
| Exp 6 | MC-FD agreement within 1–2% (O(dt) bias at dt=0.05); zero censoring at T\_max=60 |
| Exp 7 | Mean selling time 3.3–3.6 across σ; higher σ broadens the τ\* distribution |

See `results/RESULTS.md` for full tables, paper-target comparisons, and figure references.

---

## Numerical Method

| Component | Choice |
|---|---|
| Spatial discretization | Monotone upwind finite differences on uniform grid |
| Inner solve | Policy iteration (active-set) with sparse direct `spsolve` |
| Left BC | Strong Dirichlet: V₀ = b |
| Right BC | Asymptotic Robin: −V_{N−1} + (1 − ξ₋ Δx/X\_max) V\_N = 0 |
| Outer iteration | Fixed-point: h^(k+1) = T h^(k), tolerance 10⁻¹⁰ |
| MC simulation | Log-Euler with piecewise-linear f interpolation |

---

<!-- qca-links:start -->
**Verdict:** partially reproduced ([full report](https://qca.limex.pro/file/01a0d727-221c-7301-9a8a-802a91492e33--storage-options-and-endogenous-commodity-prices-in-continuous-time)) · **Paper:** [arXiv:2609.29700](https://arxiv.org/abs/2609.29700v1) · **More:** [Quant Finance Papers with Code](https://github.com/QuantCodeAutomata/quant-finance-papers-with-code)
<!-- qca-links:end -->

Generated by [QuantCode Automata](https://qca.limex.pro).
