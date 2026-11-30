# Unified chemistry solver (`unified.jl`) — branch `high-density`

`evolve_cell_unified` (CPU/CUDA, Float32 per-cell state, no Float64 anywhere in the kernel) and
`solve_chem_device!(...; solver = :unified, rtol = 1e-3)`.  One integrator for primordial gas (H, He, D)
from n_H ~ 1e-4 to 1e16 cm^-3; no `dense`/`highdens`/`planck`/stiff-pair/Saha branches.  The regime-switched
`evolve_cell` is untouched (default).  Full inventory of the gates it replaces and the validation:
Vespa `docs/zoomlpt/reports/chem_unified.md`.

## Model (always on)
* State y = (HI, HII, H2, [DI, HD], e, zeta = ln(1+z)), cm^-3 and erg/g.  H-, H2+, D+, He stages and n_e are
  algebraic closures of y (n_e from charge neutrality: bracketed Newton + one implicit-function Newton step so the
  closure is differentiated exactly).  T from e with H2 rotation + vibration always on (`_temp_unified`, the exact
  inverse of e = kT(1.5 n + Gamma_H2^-1(T) n_H2)/rho; no x_H2 threshold) with two passes resolving T <-> n_e.
* Rates: network fits + k22 = k_HHH (1 + ratio n_H2/n_HI) (:abn02/:pss83/:fh07/:forrey13 via `highdens`, default
  `HighDensity()` = ABN02 + Jeans opacity + CIE), density-dependent k13 -> detailed-balance LTE limit, k1r three-body
  recombination.  `highdens` selects *parametrisations*, never regimes.
* Energy: optically thin cooling (+He) with H2/HD lines weighted by the Jeans escape probability, CIE, Compton, Hubble;
  chemical heating charged from the reaction RATES (4.48 eV x dn_H2/dt minus the radiated part; 13.6 eV k1r term).
  There is no Saha / H2-equilibrium closure: LTE is the fixed point the implicit solve finds.
* Integrator: adaptive L-stable ROS2 (Verwer, gamma = 1 + 1/sqrt 2) with embedded error, rtol the only accuracy knob;
  Jacobian by forward-mode AD (ForwardDiff; new dependency, with StaticArrays) of the same RHS; solves in variables scaled
  by |y_i|.  H and D nuclei are linear invariants of the stoichiometric RHS => conserved to round-off by the method.
  Positivity: a non-positive trial state is a rejected step.  Error weights include a round-off term
  8 eps (1 + gamma h |J_i|_1), capped at 10 rtol.

## Remaining non-smooth operations (all continuous unless noted)
T >= 1 K floor; T <= 7000 K cap inside the RA04 CIE fit (kink); `log(0)` guard in `k13_dense` (k13 fit is exactly 0
below 3480 K -> floored at 1e-8 k_H); Taylor series of (1-e^-x)/x for x < 1e-4 (two forms of one function);
`k1r` power-law below 1e4 K (fit validity); the fit breakpoints inside the rate coefficients (k22 at 300 K continuous;
k11-k13 cut at 3480 K, k14 at 0.04 eV are *steps* in the published fits); step-size controller limits [0.2, 5];
`itcap` watchdog; input domain guard (rho >= 1e-35, e >= 1e-20, species >= 1e-20 cm^-3).
Not covered: dust, metals, `planck_radiation` (host RT), rate/cooling tables, u16 kernels (use `:full_f32`).

## Use
```julia
solve_chem_device!(rho, e, HII, H2; a_value, dt, density_units, length_units, time_units,
                   solver = :unified, rtol = 1e-3, highdens = HighDensity(three_body = :abn02), backend = :cuda, precision = Float32)
# BlockAMR: chem_level!(hier, l, dt; ..., mode = :full_f32, solver = :unified, unified_rtol = 1e-3)
```
Float32: use rtol <= 1e-3 (at 1e-2 the capped round-off weight no longer protects the LTE-stiff core).

## Tests / benchmarks
`test/test_unified.jl` (in runtests): J.v finite-difference gate, conservation, one-zone free fall vs the subcycler and
R02, Float32 vs Float64, LTE limits, IGM z = 200 -> 20 vs CAMB/RECFAST (`fixtures/recfast_v2_lowz.csv`,
`gen_recfast_lowz.py`).  `test/test_unified_cuda.jl` CPU == CUDA (run under the GPU lock).
`benchmarks/unified_vs_subcycle.jl` (CPU), `benchmarks/unified_gpu.jl` (GPU), `prototypes/unified_collapse.jl`.

## Speed pass 2
Invariant-eliminated 5x5 Rosenbrock solve (H, D nuclei conserved by construction; f32 D drift 27 % -> 3e-7), W-method Jacobian reuse
(`jmax` = 8, `lag = true` keyword toggles the lagged n_e closure), one non-throwing LU per step.  IGM/halo/core on A6000 f32, 32k cells:
81.6 / 387 / 130 ms (was 242 / 949 / 332; old default 0.54 / 6.1 / 56).  Target (<= 2 / 20 ms) not met; `:unified` remains opt-in.
`src/rosenbrock.jl` (branch ros2-integrator) is included as the speed/accuracy baseline.
