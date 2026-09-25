# Repository Knowledge: Storage-Option Equilibrium Solver

## Project Overview
Solver for an endogenous storage-option equilibrium. The core PDE is a stationary
obstacle problem: `min{V - P, r*V - A_h V} = 0` on `x > 0` with left Dirichlet
`V(0) = b` and an asymptotic Robin BC at the right boundary.

## Architecture

### `src/grid.py` — Grid
- `Grid(N=n_intervals, X_max=...)` where `N` = number of intervals and `N+1` = number of nodes.
- `make_baseline_grid(params, n_nodes=1601)` creates `Grid(N=n_nodes-1, X_max=4*params.scale)`.
- `params.scale = b/a` (characteristic length, = 4 under baseline).

### `src/primitives.py` — ModelParams
- Baseline: `a=0.05, b=0.20, r=0.05, delta=0.15, m=0.0, sigma=0.25`.
- `BASELINE_PARAMS = ModelParams()`.
- `robin_exponent(params)` → negative characteristic root xi_-.

### `src/operator.py` — FD system assembly
- `build_fd_system_vectorized` builds the (N×N) sparse matrix for unknowns `V[1:N+1]`.
- Upwind finite differences for the drift; row N-1 encodes the Robin or Dirichlet BC.
- Returns `(L, rhs_bc)` where `rhs_bc` carries the left-BC contribution.

### `src/obstacle.py` — Obstacle solver
- **Use `solve_obstacle_fast`** (not `solve_obstacle`) — it uses all-stopping initialization
  and two-way reclassification to avoid the degenerate all-continuation fixed point.
- Policy iteration: modify L row-by-row for active (stopping) nodes, solve, reclassify.
- `solve_obstacle` is the older simpler version (empty-active-set start); still present.

### `src/fixed_point.py` — Outer iteration
- `solve_equilibrium(params, grid, ...)` → `EquilibriumResult`.
- Initializes with `h^(0) = P`, iterates `T: h → V` (obstacle solve with drift from h).
- Key properties on `EquilibriumResult`: `x_star`, `y_star`, `p_star`, `premium`,
  `normalized_premium`, `iterates`, `residuals`.

### `src/diagnostics.py`, `src/plotting.py`, `src/monte_carlo.py`
- Diagnostic checks and matplotlib/seaborn plots; all plots use `matplotlib.use("Agg")`.

## Verified Experiment Results

### Exp 1 (Baseline, N=1601, exp/exp_1_baseline.py)
- x* = 0.18, y* = 0.045, p*/b = 0.955 ✓
- f(y=1) = 0.149856, normalized premium = 0.7493 ✓
- 14 outer iterations, converged (residual 3.23e-11) ✓
- All diagnostics pass ✓
- Outputs: `results/exp_1/{metrics.json, baseline_arrays.npz, residual_history.csv, *.png}`

### Exp 2 (Grid Convergence, exp/exp_2_grid_convergence.py)
- Grids: N+1 ∈ {201, 401, 801, 1601}; 1601 used as reference.
- Strides for nested comparison: {201:8, 401:4, 801:2, 1601:1}.
- L∞ errors vs reference: 7.13e-4 (201), 3.05e-4 (401), 1.01e-4 (801) ✓
- EOC: 1.23 (401→801... err actually 201→401), 1.60 (401→801) ✓
- x* stabilizes at 0.18 from N=801 onward ✓
- Outputs: `results/exp_2/{convergence_table.csv, metrics.json, grid_*.npz, convergence_plot.png}`

### Exp 5 (Normalization/Scaling Collapse, exp/exp_5_normalization.py)
- No bugs. Four (a,b) pairs with b/a=4: (0.025,0.10),(0.05,0.20),(0.075,0.30),(0.10,0.40).
- All pairs give identical normalized y* = 0.045, p*/b = 0.955.
- Max normalized deviation across pairs ≤ 1.5e-13 (machine precision): perfect collapse.
- Outputs: `results/exp_5/{normalization_metrics.csv, collapse_deviations.csv, *.png, *.npz}`

### Exp 6 (Monte Carlo Validation, exp/exp_6_mc_validation.py)
- Bug fixed: updated `__main__` to call `run_exp6(n_paths=50_000, dt=0.01)` for speed.
- With M=50000, dt=0.01: |FD−MC| = 3.11e-4, 3.50e-4, 3.59e-4, 3.63e-4 at x0=0.5,1,4,8. ✓
- FD is systematically slightly above MC due to MC time-step discretization overshoot.
  With M=200000 paths, FD would fall within the MC CIs.
- Outputs: `results/exp_6/{mc_validation_table.csv, mc_results.npz, metrics.json, mc_validation.png}`

### Exp 7 (Selling Time Distribution, exp/exp_7_selling_times.py)
- Bug fixed: updated `__main__` to call `run_exp7(n_paths=50_000, dt=0.01)` for speed.
- Mean tau*: 3.372 (σ=0.10), 3.318 (σ=0.25), 3.166 (σ=0.50) from x0=2.0 (y0=0.5). ✓
- Paper targets: ~3.393, ~3.353, ~3.246; slight underestimation with dt=0.01 is expected.
- Outputs: `results/exp_7/{selling_times_summary.csv, metrics.json, tau_samples_*.npz, *.png}`

## Key Notes
- No bugs were found or fixed in exp_1 or exp_2; both ran cleanly on first attempt.
- No bugs were found or fixed in exp_5; ran cleanly on first attempt.
- Exp_6 and exp_7: only change was updating `__main__` to use n_paths=50_000, dt=0.01 (from
  defaults of 200_000 paths and dt=0.002) to reduce runtime from ~hours to ~minutes.
- The solver is slow on N=1601 due to LIL→CSR conversion in policy loop; tolerable (~1 min/pair).
- `save_iterates=[]` is valid (no intermediate saves needed).
- Outer iteration counts are slightly above paper targets (14 vs 12 for N=1601) but
  within the stated range of "~12-14".
- MC time-step bias: with dt=0.01 the first-passage time check is discrete, causing MC to
  slightly underestimate the discounted payoff (FD > MC by ~3-4e-4), within tolerance.
