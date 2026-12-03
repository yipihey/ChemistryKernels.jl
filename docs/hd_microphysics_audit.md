# HD / H2 microphysics audit: deuterium chemistry, CMB-coupled cooling, opacity, production proposal

Branch `hd-microphysics` of ChemistryKernels-hd (cut from `high-density`, 3 Dec 2026). CPU only, Float64, no production code changed.
Everything below is reproducible from `microphysics/` (scripts, tests, data, results, figures); commands are in the last section.
Every literature number is quoted from a source named in place; bibcodes are in the reference list, each checked on SciX with
`scix` on 3 Dec 2026 and marked refereed (REF) or not.  Where I could not obtain a number from a verified source, I say so.

## 0. Summary

1. **Tom's derivation is correct** (sec. 2), with one addition: the closed form holds with the *actual* lower-level population
   `n_l`, and `n_l` is itself shifted by CMB pumping.  Including that shift, the exact two-level result differs from the
   subtraction form `Λ(T) − Λ(T_CMB)` by the T-independent factors `1/(1+g e^{-y})` (n ≪ n_crit; 0.725 for HD J=1-0 at 62 K) and
   `(1+g e^{-y})/(1−e^{-y})` (n ≫ n_crit; 1.579 at 62 K), not 1 and `(1+η)` = 1.145.  Real HD is not two-level: the two-level
   form is wrong by up to a factor 16 at 3 T_CMB (table 2.2).
2. **Cooling error (z = 21.8, T_CMB = 62.1 K, n_H = 1e2-1e12, T = 0.3-5 T_CMB).**
   * Below T_CMB the production HD term is gated to zero.  The exact multi-level result is a *net heating* that dominates H2
     by ≥ 4 decades: at n_H = 1e5, T = 0.58 T_CMB, Λ_exact = −7.8e-22 erg cm⁻³ s⁻¹ (HD) vs −1.8e-25 (H2).  Error of the production
     total: **+100 % (heating absent; ≥ +97 % at every grid point with T < T_CMB, z = 15-30)**.
   * Just above T_CMB (T/T_CMB = 1.02) the gated HD term is the *gross* rate: production/exact = **26-35×** (all n_H).
   * 1.05 < T/T_CMB < 1.5: median error +140 % (range +48 % … +490 %; up to +660 % at z = 30).  1.5-5 T_CMB: −19 % … +125 %,
     median −1 %, 81 % of the points off by > 10 %.  Overall |error| > 10 % at 92 % of the grid.
   * The HD *subtraction form* (GA08 eq. 41) removes the sign error, but is still > 10 % off at 84 % of the grid at z = 21.8
     (median −15 % below T_CMB, +5 % at 1.05-1.5, −14 % at 1.5-5) because `HDlte`/`HDlow` are not the multi-level answer
     (sec. 4).  The exact heating time is 1.4e4 yr at 0.36 T_CMB (n-independent for n_H ≳ 1e6) and 2.8e4 yr at 0.58 T_CMB:
     **t_heat < t_ff for n_H ≲ 1e7** (ratio 0.10, 0.31, 0.98 at 1e5, 1e6, 1e7 for 0.36 T_CMB).  The 50-60 % of L28 gas at
     0.35-0.9 T_CMB at n_H = 1e5-1e7 is therefore an artifact of the gate (unless adiabatic expansion cooling outruns it).
3. **Chemistry (sec. 3).**  Rates implemented are the GP02/GA08/Savin set and are internally consistent to ≲ 10 % where it matters
   (D+/H+ charge exchange ±6 %, D+ + H2 ⇌ HD + H+ ±10 % for 35-2000 K, forward rate inside the recent quantum range 1.3-2.0e-9
   at 20-100 K).  Defects: (i) `k54`/`k55` (D + H2 ⇌ HD + H) violate detailed balance by up to 6.4× (200 K), 3.2× (300 K), 1.7× (500 K)
   — irrelevant below ~400 K; (ii) **DTOH_SEED = 6.8e-5 (D/H = 3.4e-5) is 35 % above Cooke et al. 2018 (2.527e-5)**; Tom's
   x_HD ≈ 4e-5 exceeds both and cannot be n_HD/n_H; (iii) the default solver ties the D budget to *neutral* H (`Dt = 3.4e-5·n_HI + n_HD`),
   so D nuclei are lost when H goes molecular (x_H2 > 0.1) and D+ is double counted at O(x_e); (iv) missing channels (D−, HD+, HD
   collisional dissociation) are < 1e-4 of the D+ + H2 route at 60-400 K, but HD + e/H/H2/He dissociation matters for T ≳ 3000 K.
   Checked and correct: `k56 = 0.5 k8` and the mass-equivalent factors; D nuclei are conserved exactly in `network_step`,
   `rosenbrock`, `unified` (derivation in 3.3).
4. **Cooling data (sec. 4).**  `HDlow` (HD + H only) is within 7 % of the multi-level data for 70-1000 K but **too low by 1.3-3.4×
   at 10-40 K**; `HDlte` is within ±20 % for T ≤ 500 K (0.80 at 200-300 K) and cannot be checked above (my ladder is J ≤ 8);
   `H2LTE` agrees with an independent rovibrational A-value sum to −12 … +17 % over 50-3000 K (1.5-14× too low below 40 K, immaterial; my sum matches Cloudy's own LTE file to 0.3 %
   at 1000-2000 K); `GAHI` is zero below 100 K.  Collision partners He (+6-9 % of the HD rate at 50-300 K) and H2 (+0.3 %) are missing;
   no HD + H+ / e⁻ data exist, bounded < 2 % by scaling tests.  The uncommitted `1e-32` floor in `_two_level_cooling` changes the
   H2 term by ≤ 0.17 % anywhere on the grid; it is a gate, not a fix (sec. 4.3).
5. **Optical depth (sec. 6).**  HD J=1-0 becomes optically thick at n_H ≈ 2e7 (60 K), 2e8 (150 K), 5e9 (400 K) for Sobolev with
   dv/dr = 1/t_ff, and at 4.5e7 / 2e8 (r = 0.005 pc, thermal width) or 10× lower for r = 0.05 pc.  The thick/thin cooling ratio is
   0.57 (1e8), 0.29 (1e9), 0.11 (1e10) at 60 K and 0.76 / 0.49 / 0.23 at 150 K.  H2 lines stay thin (S(0) τ < 0.01 at 1e10;
   cooling ratio ≥ 0.98 at 1e10, 0.83-0.92 at 1e12).  The production RA04/Jeans β is applied to H2 and HD alike; it is wrong for both.
6. **Proposal (sec. 7).**  `Λ_gas = [B(T) − B(T_CMB)]·Φ(log n_H, log T/T_CMB, log T_CMB)` with `B(T) = exp(−E_*/T)`, `Φ > 0` smooth,
   tabulated per molecule from this reference solver (53×100×20 nodes, 424 kB Float32 each): exact zero at T = T_CMB by construction,
   no gate, no floor; validated to ≤ 1 % (HD) and ≤ 4 % (H2) on 3000 random points.  Cost ≈ 1 texture fetch + 3 exp per cell and molecule
   (vs ~2 kflop for a per-cell 9-level GTH solve).

## 1. Repos and the uncommitted edit

* `EmissionKernels.jl/src/emission.jl` has an **uncommitted** edit (`git diff`, lines 39-45): `_two_level_cooling` returns 0 unless
  both `lte` and `low_density` exceed `ε = 1e-32`.  Not committed, not built on (the comparison calls the working tree, where it is
  active; I also evaluated the HEAD form: max |Δ| = 0.17 % of the H2 term, at 315 of 1953 grid points; worst case T = 0.64 T_CMB, z = 15, n_H = 100).
  It is a gate (discontinuity at 1e-32) and a floor; the overflow it guards is the `lte/low` division, which the algebraically identical
  product form `lte·low/(lte + low)` avoids without a threshold (`0/0` only when both vanish).
* `emission.jl:196`: `if T > Tc; hd = nHD·_two_level_cooling(HDlte(T), nHI·HDlow(T))` (gate, gross rate, H-only partner);
  `emission.jl:171-194`: H2 = `nH2·(cool(T) − cool(Tc))`, `fudge` = RA04-like β when `ih2optical`.
  The default solver calls `cooling_edot` with `nH2 = nHD = 0` and adds `highdens_edot_direct` (`subcycle_full.jl:63`,
  `highdens.jl:140-147`), which evaluates `emiss_H2 + emiss_HD` (`emission.jl:47, 63`) times −β.

## 2. The derivation

### 2.1 Check

Two levels, `g = g_u/g_l`, `x = E/kT`, `y = E/kT_CMB`, `η = 1/(e^y − 1)`, `C = n k_ul`, `D = A(1+η) + C`.
Steady state `n_l(gAη + g C e^{-x}) = n_u(A(1+η) + C)` gives `n_u/n_l = g(Aη + C e^{-x})/D`.  The collisional energy transfer
`Λ = E (n_l C_lu − n_u C_ul) = E C (g n_l e^{-x} − n_u)` reduces to

`Λ = E n_l A g C (1+η)(e^{-x} − e^{-y}) / D`,   `(1+η) = 1/(1 − e^{-y})`,

which **is Tom's expression** with the true `n_l = [1 + g(Aη + C e^{-x})/D]⁻¹ N`.  Verified numerically to 1e-12 against the
nine-level solver restricted to two levels, and against the closed form (`test_multilevel.jl`, "two-level analytic limits").
Consequences, all T-independent:

| limit | exact (with n_l shift) | exact / subtraction form `Λ₂(T) − Λ₂(T_c)` | HD J=1-0 at 62.1 K |
|---|---|---|---|
| n ≪ n_crit | `E g C N (e^{-x} − e^{-y}) / (1 + g e^{-y})` | `1/(1 + g e^{-y})` | 0.725 |
| n ≫ n_crit | `E A g N (e^{-x} − e^{-y}) / [(1 − e^{-y})(1 + g e^{-x})]` | `(1 + g e^{-y})/(1 − e^{-y})` | 1.579 |
| n ≫ n_crit, n_l held fixed | | `(1+η)` | 1.145 |

(η = 0.145.)  The 0.725 → 1.579 transition is at n ≈ n_crit; computed ratios: 0.72 (n = 1e-3), 0.74 (1e2), 1.53 (1e5), 1.579 (1e9-1e14), for
T/T_CMB = 0.5-3.  So the subtraction form is exact only for the J=1 *excitation rate out of an undepleted ground state*; it ignores that the
CMB-pumped J=1 population depletes J=0 (reducing low-density cooling by 28 %) and that stimulated emission lengthens the effective
upper-level lifetime at high density (+58 %).

### 2.2 Multi-level effects

Nine-level (J ≤ 8) vs two-level (J = 0, 1) net HD cooling per molecule, z = 21.8 (`sensitivity.txt`):

| n_H \ T/T_CMB | 0.5 | 0.9 | 1.1 | 1.5 | 3.0 |
|---|---|---|---|---|---|
| 1e2 | 0.93 | 0.88 | 0.86 | 0.81 | 0.67 |
| 1e5 | 0.93 | 0.66 | 0.51 | 0.31 | 0.087 |
| 1e7-1e11 | 0.94 | 0.61 | 0.45 | 0.26 | 0.061 |

Collisions out of CMB-pumped levels, and J = 2, 3 populations, dominate for T > T_CMB: **a two-level HD closure is not acceptable**.

## 3. Deuterium chemistry audit

### 3.1 Reaction table (CK = `src/rates_deuterium.jl`, T in K, cm³ s⁻¹)

| reaction | CK | literature | result |
|---|---|---|---|
| D + H⁺ → D⁺ + H  (k50) | Savin 2002: `2.0e-10 T^0.402 e^{-37.1/T} − 3.31e-17 T^1.48` (T ≤ 2e5), clipped ≥ 0 | GA08 k34 same; GP02 Table 1 same | identical.  Detailed balance vs `exp(−42.9 K/T)` (ΔIP from CODATA reduced masses, 42.94 K): 0.94-1.04 over 10-2000 K |
| H + D⁺ → D + H⁺  (k51) | Savin 2002 (`+2.03e-9 T^-0.332`) | GA08 k35 same.  *The arXiv text of GP02 Table 1 has a typo (`−2.03e-9`); the `+` form is the one satisfying detailed balance (checked: 1.35e-9 vs 4.8e-10 at 100 K)* | OK |
| D⁺ + H2 → HD + H⁺  (k52) | `1e-9(0.417 + 0.846 log T − 0.137 log²T)`, T ≤ 1e4; 1.609e-9 above | GP02 fit to Gerlich 1982 (**not refereed**, `1982sasp.nasa..304G`); GA08 k39.  Recent quantum/RPMD: 1.34-2.01e-9 for 20-100 K (Bhowmick 2018), temperature-flat above 20 K (Honvault 2013; González-Lezana 2013) | CK 1.29 (20 K) → 1.56 (100 K) e-9: inside / 4 % below; OK.  Not ortho/para resolved (Honvault 2013: the low-temperature rate coefficients decrease below ~20 K) |
| HD + H⁺ → D⁺ + H2  (k53) | `1.1e-9 e^{-488/T}` | GP02 / GA08 k41.  GP02 ΔH₀/R = 462 K; Lepers 2019 compute the state-resolved rate to 1e4 K | (k52/k53)/K_eq (K_eq from my H2/HD partition functions, 462 K, nuclear spins): 0.90-1.04 for 35-2000 K; 2.4× at 15 K, 5× at 10 K (irrelevant: HD survives).  **Not checked above 1000 K against Lepers 2019 (I could not obtain its rate numbers).** |
| D + H2 → HD + H  (k54) | polynomial in log T (`-56.4737 + 5.88886 l + …`), T ≤ 2000; `3.17e-10 e^{-5207/T}` above | GA08 k37 (fit to Mielke 2003, 167-2112 K); GP02 Table 1 gives `1.69e-10 e^{-4680/T+198800/T²}` | vs GP02/Mielke-1994 form: 1.20 (200 K), 1.13 (300), 1.04 (500), 1.02 (1000), 1.12 (1500), 1.46 (2000); 0.107 at 100 K.  6 % jump at the 2000 K switch (2.50e-11 → 2.35e-11).  Polynomial is extrapolated below ~100 K (k54(50 K) = 6e-29) |
| HD + H → D + H2  (k55) | Shavitt: `5.25e-11 e^{-4430/T+173900/T²}` (T > 200); C¹ Arrhenius tail below (GA08 uses `e^{-4430/T}` alone) | GP02 Table 1 (Shavitt 1959) | **inconsistent with k54 by detailed balance**: k55 / (k54/K_eq) = 4.4 (100 K), 6.4 (200), 3.2 (300), 1.7 (500), 1.0 (1000).  Harmless below ~400 K (HD + H⁺ dominates by 15× at 300 K for x_p = 1e-5); matters at 400-1000 K |
| D + e⁻ → D⁺ + 2e⁻ | uses k1 (H) | GA08 k45 = k12 (H) | same convention |
| D⁺ + e⁻ → D + γ | uses k2 (H, Peebles-C weighted) | GA08 k33 = k13 | same convention; reduced-mass difference < 0.1 % |
| D + H⁻ → HD + e⁻  (k56) | `0.5·k8`, k8 = Kreckel 2010 H + H⁻ rate; multiplies `n_D n_HM` | GA08 k54 = 0.5 k2 (“uniform branching”); Miller 2012 measured only H⁻+H and D⁻+D (homonuclear) | **OK**.  Mass-equivalent bookkeeping: source in `yHD` = `3·k56·(yDI/2)·yHM` = `1.5 k56 yDI yHM` ✓ (`network_step.jl:281`) |
| H + D⁻ → HD + e⁻; D + e⁻ → D⁻; D⁻ + H ⇌ D + H⁻ | absent | GA08 k51-55 | missing; HD source ≤ 3e-5 of the D⁺ + H2 route at 60-400 K (table 3.2) |
| D + H2⁺ → HD + H⁺; HD⁺, H2D⁺, D2, D2⁺ channels | absent | GA08 k38, 42-44, 48-50, 60-96 | missing; D + H2⁺ ≤ 5e-7 of the D⁺ + H2 route at 60-400 K |
| H + D → HD + γ | absent | GA08 k36 (Dickinson 2005; Stancil & Dalgarno 1997 in GP02) | missing; ~3e-26 cm³ s⁻¹ at 100 K, negligible |
| HD + H / H2 / He → D + H + (H, H2, He) | absent | GA08 k108-110 (scaled from the H2 rates, n_cr × 100) | missing; matters at T ≳ 3000 K only |
| HD + e⁻ → H + D + e⁻ | absent | GA08 k111 (Trevisan & Tennyson 2002) | missing; T ≳ 3000 K |
| 3-body / high-n HD formation | absent | none in GA08, GP02, SLD98 | no source; HD/H2 is set by the exchange reactions (k54, k55) once T ≳ 400 K |
| CMB photo-processes | only H⁻ (k27) and H2⁺ (k28) | | no D⁻/HD⁺ CMB terms; D⁻ and HD⁺ are absent anyway.  HD photodissociation by CMB photons is irrelevant at T_CMB < 100 K |

### 3.2 HD formation channels (n_H = 1e6, x_e = x_p = 1e-5, x_H2 = 2e-3; rates per D nucleus)

| T [K] | D⁺/D | D⁺ + H2 | D + H2 | D + H⁻ (k56) | missing: D + H2⁺ | missing: H + D⁻ |
|---|---|---|---|---|---|---|
| 60 | 5.0e-6 | 1.5e-11 | 4.7e-24 | 3.2e-16 | 6.5e-19 | 2.6e-16 |
| 100 | 6.5e-6 | 2.0e-11 | 7.4e-20 | 5.2e-16 | 1.3e-18 | 3.7e-16 |
| 200 | 7.9e-6 | 2.6e-11 | 4.0e-15 | 1.0e-15 | 4.2e-18 | 5.6e-16 |
| 400 | 8.8e-6 | 3.0e-11 | 1.0e-11 | 1.9e-15 | 1.5e-17 | 7.4e-16 |

(s⁻¹; crude steady-state H⁻/H2⁺/D⁻ from CK's k7-k18 and GA08 k48, k52; `scripts/chem_audit.jl`.)  HD forms through D⁺ + H2 below ~400 K;
the neutral exchange (k54) takes over above.  The missing D⁻/HD⁺ channels are irrelevant for L28.

### 3.3 Conventions and nuclei bookkeeping

* Units: all rates are CGS cm³ s⁻¹ (units = 1); no stray factors.  Mass-equivalent variables `yDI = 2n_D`, `yDII = 2n_D⁺`,
  `yHDI = 3n_HD`, `yH2I = 2n_H2` are used consistently.
* **D nuclei conservation (derived).**  With `N_D = yDI/2 + yDII/2 + yHDI/3` and the right-hand sides of `rosenbrock.jl:139-144`,
  `network_step.jl:273-283`, `unified.jl:199-202` plus `equilibrium_DII` (`equilibrium.jl:95-97`, D⁺ source `2/3 k53 n_H⁺ yHD`), the k1, k2, k50-k56
  terms cancel pairwise in `dN_D/dt`; nuclei are conserved exactly.  H nuclei: HD carries one H (`yHD/3` subtracted from the H budget).
* **Default solver (`subcycle_full.jl:256-257`).**  `Dt = DTOH_SEED·yHI0/2 + yHD/3`, with `yHI0` the *neutral-H* density and D⁺ eliminated
  algebraically from `DI = 2(Dt − HD/3)`.  (a) D/H is applied to n_HI, not to H nuclei, and is re-derived at each call, so the free D
  budget shrinks as H goes molecular: at x_H2 = 0.5 half of it is gone.  (b) `DI` is used as neutral D although it includes D⁺: error
  D⁺/D ≈ 1e-5 in L28 conditions (3.2), O(1) in ionised gas.  Fix: carry `D_tot/H_tot` against total H nuclei (state or constant).
* **D/H value.**  `DTOH_SEED = 6.8e-5` = 2 × 3.4e-5.  Cooke et al. 2018 (abstract): (D/H)_P = (2.527 ± 0.030)e-5.  The seed is 35 % too high (3.4/2.527).
  Pitrou et al. 2018 / Planck Collaboration 2020 are the theory counterpart (BBN with the CMB baryon density); I did not extract a number from them.
  And n_HD/n_H ≤ D/H, so x_HD ≈ 4e-5 is not possible as n_HD/n_H (it would be for n_HD/n_H2 ≳ 0.02, or with the wrong D/H).

## 4. Cooling data audit

### 4.1 What the fits are

| function | `EmissionKernels/src/cooling_*.jl` | source named in the file | T range |
|---|---|---|---|
| `HDlte` | `cooling_hd.jl:22` quintic in log10 T | Coppola et al. 2011 (LTE per molecule, includes rovibrational levels) | clamp 10-3e4 K; `min(poly,0)` clamp |
| `HDlow` | `cooling_hd.jl:39` quintic in log10(T/1e3) | file header: Wrathmall, Gusdorf & Flower 2007 (HD + H collisions) | clamp 10-6e3 K; **H partner only** |
| `H2LTE` | `cooling_h2.jl:122` | Glover & Abel 2008 (their fit to the LTE sum); `7e-27 T^1.5 e^{-512/T}` below 100 K | clamp 10-1e4 K |
| `GAHI` | `cooling_h2.jl:26` | Lique 2015 H2 + H; **returns 0 for T < 100 K** | 100-1e4 K |
| `GAH2`, `GAHe`, `GAHp`, `GAel` | | Glover & Abel 2008 | 10-1e4 K (`GAel` 0 below 100 K) |

Not found in these files and not available to me: the HD + H⁺, HD + e⁻ rates (GA08 sec. 2.3.7 also state that none exist); HD + H2 and HD + He
are not used by `emiss_HD` (H only).  The HD level populations are two-level-interpolated (`lte/(1+lte/low)`) with CMB handled by a gate.

### 4.2 Comparison with the reference solver (figure `fig3_data_checks.png`)

Reference data (verified sources, sec. 5): HD J ≤ 8 with A from CDMS (via LAMDA), HD + H from Desrousseaux et al. 2018 (10-1000 K), HD + H2 from Wan et al.
2019, HD + He from Roueff & Zeippen 1999; H2 v ≤ 3, J ≤ 15, energies Komasa et al. 2011, A from Wolniewicz et al. 1998 + Pachucki & Komasa 2011, collisions Lique 2015,
Wan et al. 2018, Le Bourlot et al. 1999, Gerlich 1990.

| T [K] | HDlte / ML | HDlow / ML(H) | HDlow / ML(H+He+H2) | H2LTE / ML |
|---|---|---|---|---|
| 10 | 1.19 | 0.29 | 0.28 | 0.07 |
| 20 | 0.81 | 0.41 | 0.39 | 0.22 |
| 30 | 0.89 | 0.59 | 0.56 | 0.41 |
| 50 | 1.13 | 0.86 | 0.80 | 0.88 |
| 100 | 0.99 | 1.07 | 0.98 | 1.16 |
| 200 | 0.80 | 1.04 | 0.95 | 1.03 |
| 300 | 0.80 | 0.99 | 0.90 | 0.97 |
| 500 | 0.96 | 0.95 | 0.86 | 1.02 |
| 1000 | (1.8, J ≤ 8 truncation) | 1.00 | 0.89 | 0.96 |
| 2000 | (6.1, truncation) | 0.87 | 0.80 | 1.01 |

* `HDlow` (the low-density limit that sets HD cooling and CMB heating for T < T_CMB) is **too low by 1.3× at 40 K, 2.4× at 20 K, 3.4× at 10 K**
  relative to the Desrousseaux et al. rates; at 70-1000 K it is within 7 % of them.  Adding the He partner (ML He rates / H rates = 0.9-1.4 at 50-1000 K, x_He = 0.079)
  lowers fit/ML to 0.80-0.98 at 50-300 K and 0.86-0.89 at 500-1000 K (+7-11 % cooling); H2 at x = 2e-3 adds 0.3 %.
* `HDlte` is 20 % below the A-value sum at 200-300 K (0.80) and at 20 K (0.81).  CDMS A(1-0) = 5.44e-8 s⁻¹ is 6 % above Abgrall et al. 1982 (5.1e-8, as quoted by Flower et al. 2000);
  the A-value uncertainty alone scales Λ by 0.94 at n ≳ 1e5 (`sensitivity.txt` sec. 4).
* `H2LTE` agrees with the sum to −12 … +17 % for 50-3000 K (1.5-14× low below 40 K, where H2 cooling is < 1e-30 erg s⁻¹); once the M1 block is added to the quadrupole A values my LTE sum reproduces Cloudy 25's own `lte_cooling.dat` to 0.3 % at
  1000-2000 K (2.73e-21 and 4.80e-20 erg s⁻¹ per molecule).  (A first version of my loader overwrote the Q-branch A with the M1 A for duplicate (v,J) keys and was 27-33 % low
  at 1000-2000 K; fixed, additive.)
* Low-density H2 fits: `GAHI` / ML(H, even ΔJ only) = 1.0 (100-300 K), 1.2-1.5 above (ML omits the odd-ΔJ proton-exchange transitions that Lique 2015 includes); `GAHe` 0.9-1.2 (50-3000 K);
  `GAH2` 1.1-1.3 (≥ 100 K), 4× at 50 K, ≫ 10× below 30 K; `GAHp` 2.9× (100 K), 0.6-0.8 above 300 K.  All of that is H2 cooling at T < 100 K (< 1e-30 erg s⁻¹ per molecule): immaterial.

### 4.3 Range and floors

`HDlow` is used outside its data range at T < 10-70 K (clamped at 10 K: constant 3.8e-31 below).  `H2LTE(T < 100 K)` is a power-law extrapolation, `GAHI = GAel = 0` below 100 K (hard gates).
The 1e-32 floor: see sec. 1; it triggers only for the H2 term at T ≲ 30 K.

## 5. Reference multi-level solvers (`microphysics/src/MultiLevel.jl`)

Physics: levels with energies `E_i` and weights `g_i`; collisional de-excitation `C_ul = Σ_p n_p k_ul^p(T)`; excitation by detailed balance at the **gas** T;
spontaneous emission `A`; CMB stimulated emission `Aη`, absorption `A g η`, `η = 1/(exp(E/T_CMB) − 1)`; optional escape factor `β_ul` on `A`.
Steady state by the subtraction-free Grassmann-Taksar-Heyman state reduction (every population has full relative accuracy, no pivoting).
`Λ_gas = Σ_{u>l} E_ul k_B [n_u βA(1+η) − n_l βA g η]` (the molecule's net radiative loss, identical in exact arithmetic to the collisional form
`Σ E (n_l C_lu − n_u C_ul)` but without its n/n_crit cancellation: at n = 1e14 the collisional form lost 6 digits).  Interpolation: log k linear in log T per transition,
end-interval linear extrapolation outside each table (no clamps).

Data (all in `microphysics/data/`, untrusted downloads read as data):

| item | source | T range | bibcode (REF) |
|---|---|---|---|
| HD levels, A (J ≤ 8) | LAMDA `hd.dat` (CDMS spectroscopy, Dec 2011) | | 2005A&A...432..369S (REF), 2020Atoms...8...15V (REF), 2005JMoSt.742..215M (REF) |
| HD + H | BASECOL 335, Desrousseaux et al. 2018 (J ≤ 10) | 10-1000 K | 2018JPCA..122.8390D (REF); BASECOL 2024A&A...683A..40D (REF) |
| HD + o/p-H2 | BASECOL 478/479, Wan et al. 2019 (J ≤ 8) | 1-10000 K | 2019MNRAS.488..381W (REF) |
| HD + He | BASECOL 228, Roueff & Zeippen 1999 (u > l entries) | 80-2000 K | 1999A&A...343.1005R (REF) |
| HD + H cross-check | BASECOL 226 (Roueff & Flower 1999; J=1→0 at 100 K 1.50e-11 vs 1.48e-11 Desrousseaux, 1 %) | 100-2000 K | 1999MNRAS.305..353R (REF) |
| H2 levels | Komasa et al. 2011 | | 2011JCTC....7.3105K (REF) |
| H2 A | Wolniewicz, Simbotin & Dalgarno 1998 (E2) + Pachucki & Komasa 2011 (M1) | | 1998ApJS..115..293W (REF), 2011PhRvA..83c2501P (REF) |
| H2 + H | Lique 2015 (even ΔJ) | 100-5000 K | 2015MNRAS.453..810L (REF) |
| H2 + o/p-H2 | v=0: Wan et al. 2018; v>0: Le Bourlot et al. 1999 | 1-10000 / 100-6000 K | 2018ApJ...862..132W (REF), 1999MNRAS.305..802L (REF) |
| H2 + He | v=0: ORNL file in Cloudy 25 (header “Lee et al. 2007, in preparation”: **no refereed paper found**; the refereed Lee 2008 ApJ 689, 1105 is H2+H2); v>0: Le Bourlot et al. 1999 | | 2008ApJ...689.1105L (REF, not the He data), 1999MNRAS.305..802L (REF) |
| H2 + H⁺ | Gerlich 1990 (v = 0, even ΔJ; 6 temperatures) | 3-6000 K | 1990JChPh..92.2377G (REF) |
| Cloudy 25 distribution (file provenance) | | | 2023RMxAA..59..327C (REF) |

No data: HD + H⁺, HD + e⁻, H2 + e⁻, H2 vibrational + H⁺, odd-ΔJ H2 transitions (ortho-para conversion is not modelled: o:p fixed at 3:1, two independent ladders).

**Gates** (`microphysics/test/test_multilevel.jl`, stdlib only, `julia microphysics/test/test_multilevel.jl`; all pass: 23 + 63 + 8 tests):
1. `Λ = 0` at `T = T_CMB` for HD, para- and ortho-H2, T_CMB ∈ {30, 62, 85, 400} K, n ∈ 1e-2…1e12: |Λ|/Λ_LTE ≤ 1e-13 in Float64; ≤ 1e-60 in 256-bit BigFloat
   (the exact algebraic zero; requires E_ul computed from BigFloat-converted level energies so cycle detailed balance is exact).
2. Two-level analytic limits and Tom's closed form with the actual n_l: ≤ 1e-10 rel (23 combinations of T, T_CMB, n = 1e-2…1e14), and the two limits of 2.1.
3. n → ∞, T_CMB → 0.5 K: Λ → `lte_cooling` to 1e-6 (HD, para-H2), T = 50-1000 K.  Against the *production* LTE functions: within the data uncertainty
   (±20 % for HDlte at T ≤ 500 K, −12 … +17 % for H2LTE at 50-3000 K) — table 4.2; HDlte is 1.8×/6× above my J ≤ 8 sum at 1000/2000 K because the ladder is truncated (not a defect of the fit).

## 6. Optical depth (`scripts/optical_depth.jl`, `results/optical_depth.csv`, `fig5_optical_depth.png`)

Setup: z = 21.8, x_HD = 2.5e-5 (BBN D/H: all D in HD), x_H2 = 2e-3, T = 60/150/400 K.  `τ_Sobolev = A g_u c³/(8π ν³ g_l) n_l (1 − g_l n_u/g_u n_l)/(dv/dr)` with
dv/dr = 1/t_ff, `t_ff = sqrt(3π/(32 G ρ))`, μ = 1.22; static: `τ_0 = A g_u λ²/(8π g_l) · n_l (1−…) R φ(ν_0)`, thermal Doppler width, R = r_core.
β_ul = (1 − e^{−τ})/τ is iterated self-consistently inside the level solve (damped fixed point), applied to `A(1+η)` and `Aη g` alike.

| n_H | HD 1-0 τ_S (60 K) | (150 K) | (400 K) | static τ (r = 0.005 pc, 60 K) | Λ_thick/Λ_thin HD (60 / 150 / 400 K) | H2 S(0) τ_S (150 K) | Λ_thick/Λ_thin H2 (150 K) |
|---|---|---|---|---|---|---|---|
| 1e7 | 0.69 | 0.23 | 0.044 | 0.22 | 0.81 / 0.91 / 0.97 | 2.5e-4 | 0.9994 |
| 1e8 | 2.2 | 0.71 | 0.14 | 2.2 | 0.57 / 0.76 / 0.90 | 8.0e-4 | 0.998 |
| 1e9 | 6.9 | 2.3 | 0.44 | 22 | 0.29 / 0.49 / 0.73 | 2.5e-3 | 0.994 |
| 1e10 | 22 | 7.1 | 1.4 | 220 | 0.11 / 0.23 / 0.46 | 8.0e-3 | 0.98 |
| 1e12 | 220 | 71 | 14 | 2.2e4 | 0.015 / 0.037 / 0.097 | 0.080 | 0.83 |

* HD 1-0 is thick (τ > 1) for n_H ≳ 2e7 / 2e8 / 5e9 at 60 / 150 / 400 K (Sobolev; τ ∝ n^½ because dv/dr ∝ n^½) and 4.5e7 (60 K) with the static thermal-width column at 0.005 pc; for r = 0.05 pc, 10× lower density.
  The result depends on the assumed velocity structure (static thermal width ↔ Sobolev differ by `L (dv/dr)/b`, ≈ 10 at 1e9); L28's actual dv/dr and core radius are needed to fix it.
* x_HD = 4e-5 would raise τ by 1.6 (not physically allowed, 3.3).
* H2 rovibrational lines (v ≤ 3, T ≤ 400 K) stay thin; the production β (RA04 `(ρ/1.34e-14)^-0.45`: 0.83 at n_H = 1e10, 0.10 at 1e12; or the Jeans form with N_crit = 6.5e25 cm⁻²)
  is applied to both H2 and HD.  It thins H2 line cooling that my line-by-line estimate finds thin (RA04 includes the full radiative transfer of overlapping lines
  and CIA, which I did not recompute; I only claim the line-centre depths above) and it under-thins HD: at n_H = 1e10 production β = 0.83, HD thick/thin = 0.11-0.46.

## 7. Proposal for production

**One formulation, valid in all limits, no gates, no floors:**

`Λ_X(n_H, T, T_CMB) = [B_X(T) − B_X(T_CMB)] · Φ_X(log n_H, log(T/T_CMB), log T_CMB)`, `B_X(T) = exp(−E_*/T)`
(`E_*` = 128.4 K for HD, 509 K for H2), `X ∈ {HD, H2}`, per molecule; volumetric rate `n_X Λ_X`.

* I verified on the whole comparison grid that `sign Λ = sign(T − T_CMB)` (and log Φ is finite at every table node), and `Λ = 0` exactly at T = T_CMB (gate 1); `Φ = Λ/ΔB > 0` is smooth through T = T_CMB (the table's
  f = T/T_CMB axis is offset so no node sits on f = 1).  Exact zero at T = T_CMB and the correct sign (heating below, cooling above) hold by construction.
  `ΔB` is evaluated as `exp(−E/T_c)·expm1(E/T_c − E/T)` (stable).  n → 0: Φ → const·n (low-density limit incl. the 1/(1+g e^{−y}) depletion); n → ∞: Φ → LTE-with-CMB form;
  Φ is clamped (constant extrapolation) outside 1 ≤ n_H ≤ 1e13, 0.1 ≤ T/T_CMB ≤ 100, 25 ≤ T_CMB ≤ 120 K.
* **Validation** (`scripts/table_prototype.jl`; 53 × 100 × 20 nodes, trilinear in log Φ, Float64 reference): 3000 random points, n_H = 1e2-1e12, T/T_CMB = 0.3-8, T_CMB = 38-120 K:
  HD median 0.09 %, 99 % 0.7 %, max 1.0 %;  H2 median 0.14 %, 99 % 2.0 %, max 4.1 % (includes x_H2 varying log-uniformly 2e-4 … 2e-2 against a table built at 2e-3;
  interpolation-only error: max 1.0 %).  Composition dependence: HD per molecule changes by < 0.8 % for x_H2 ≤ 0.1 (HD + H2 rates are only 1.5-2× HD + H); H2 per molecule by ≤ 3 % for
  x_H2 2e-4 → 0.5 and ≤ 4 % for x_e ≤ 1e-4 (12 % at 1e-3; the table includes H⁺ via Gerlich rates at x_e = 1e-5); He fixed at the production n_He/n_H = 0.0789.  HD + H⁺/e⁻ scaled to 1000× the H rate at x = 1e-4:
  ≤ 1.6 %.  A-value uncertainty 6 % (sec. 4.2) and the missing-data items of sec. 5 dominate the error budget, not the table.
* **Opacity** as a 4th axis `ℓ = log(n_H x_X /(dv/dr))` through the self-consistent Sobolev β (as in sec. 6), with a coarser grid (≈ 40 × 64 × 12 × 12 nodes, 1.5 MB Float32) — replaces the
  RA04/Jeans factor for both molecules; `ℓ` from the cell's own `dv/dr` (or `1/t_ff`), the host's choice.
* **Cost per cell** (Float32 GPU): table `Λ`: one 3-D texture fetch with hardware trilinear interpolation of log Φ (or 8 loads + 7 lerps), 3 `exp`, 1 `expm1`: ~40 flop; with the gradient
  `∂Λ/∂T`: + 8 loads, still ≲ 100 flop.  Two tables (HD, H2) = 848 kB Float32 total; fits the A6000's 6 MB L2.  For a C¹ model (Newton-Krylov / FD J·v gate) use a tricubic (Catmull-Rom,
  64 loads) lookup, or ForwardDiff through the trilinear form (C⁰: derivative jumps at node faces; at 0.03-0.2 dex spacing the jump is ≲ 1 %).
  The alternative, a **per-cell 9-level HD GTH solve**: 36 transitions × (1 exp, 1 expm1, 4 table interpolations) + ≈ 280 flop reduction ≈ 1.5-2 kflop and ~150 loads per cell, 13 µs in my
  unoptimised Float64 Julia (Dict lookups); at 38 Mcell/s that is ≈ 70 GFlop/s, 0.2 % of the card.  The 31-level H2 ladders (2 of them, ~20 kflop each, 961-float matrices) are too heavy for registers: tabulate H2.
  Per-cell Float32 near T_CMB loses digits through `n_u Rdn − n_l Rup` (relative 1e-7 × gross/net), which the Φ factorisation avoids; hence tables for production, per-cell solves for validation.
* Table build: 53 × 100 × 20 × (HD 13 µs + H2 270 µs) = 40 s single-threaded; re-run when data change.  Not done here: coupling to the implicit solver, Float32 storage of log Φ (error 1e-7 expected), the o:p ratio as a table axis.

Recommended order: (1) replace the HD gate by the subtraction form immediately as a stop-gap (removes the +100 % sign error and the 26-35× discontinuity; leaves 15-30 % level errors from `HDlow`/`HDlte`),
(2) fix `DTOH_SEED`/D budget bookkeeping, (3) switch to the tabulated Φ with opacity axis.

## 8. Caveats and what I could not verify

* HD + H⁺ and HD + e⁻ excitation, H2 + e⁻, H2 vibrational + H⁺: no data found in any verified source; bounds only (sec. 5, 7).
* BASECOL-derived rate tables are cited as BASECOL entries (citation-required by the site); the Cloudy ORNL H2 + He file has no refereed publication (header: “in preparation”).
* Lepers et al. 2019 and the HD + H⁺ high-T behaviour were not compared numerically; Gerlich 1982 (GP02's source for k52/k53) is not refereed (`1982sasp.nasa..304G`); the refereed confirmation is Honvault 2013 / Bhowmick 2018 / González-Lezana 2013 for k52 only.
* Pitrou et al. 2018 BBN D/H value not extracted; the Cooke et al. 2018 value (2.527e-5) is from the SciX abstract.
* Optical-depth results depend on dv/dr and r_core (not measured from L28); H2 CIA / continuum opacity not included.
* The o:p ratio is fixed (3:1) and was not varied; H2 is a minor coolant at T < ~200 K in these conditions (sec. 0.2), so this affects only the H2 part of the total.
* T_CMB = 2.725 (1 + z) as in `comp2_cmb`.

## 9. Reproduce

```bash
cd ~/Projects/ChemistryKernels-hd        # branch hd-microphysics
julia microphysics/test/test_multilevel.jl                      # gates (stdlib only)
for s in compare data_checks optical_depth sensitivity table_prototype chem_audit; do
  numactl --physcpubind=0-15 julia --project=test -t 4 microphysics/scripts/$s.jl; done
(cd microphysics && /home/tabel/.local/share/anaconda3/bin/python3 scripts/make_figs.py)
```
(`--project=test` is the repo's test environment, with EmissionKernels from the sibling working tree, including the uncommitted floor.)  Outputs: `microphysics/results/*.csv|txt`, `microphysics/figs/*.png`.

Figures: `microphysics/figs/fig1_cooling_maps.png` (exact Λ and relative errors of the production form, the HD subtraction form and H2 alone; z = 21.8),
`fig2_curves.png` (Λ(T/T_CMB) at four densities), `fig3_data_checks.png` (fit functions vs reference), `fig4_detailed_balance.png` (rate pairs vs equilibrium constants), `fig5_optical_depth.png`.

## 10. Implemented (branch `hd-microphysics`, EmissionKernels branch `net-cooling-cmb`)

Design note of the cooling side: `EmissionKernels.jl/docs/level_tables.md`.  Versions: EmissionKernels 0.2.0, ChemistryKernels 0.3.0 (compat `EmissionKernels = "0.2"`).

**ChemistryKernels (reaction network and solver)**

| item | change | check |
|---|---|---|
| D bookkeeping (`subcycle_full.jl`) | D + D+ + HD = (D/H) n_H carried against the TOTAL H nuclei, independent of the H state; D+ no longer double counted (neutral D = 2(Dt - HD/3) - D+); analytic Jacobian pieces updated; unified solver seeds the same way | `test_onezone_hd`: molecular cell (x_H2 = 0.45) reaches > 50 % of the D budget and HD/3 <= (D/H) n_H to 1e-12 (old: capped at (D/H) n_HI) |
| D/H | `DTOH_NUMBER = 2.527e-5` (Cooke et al. 2018, `2018ApJ...855..102C`, refereed), `DTOH_SEED = 2 DTOH_NUMBER` (was 3.4e-5) | `test_detailed_balance` |
| k54/k55 | `k55 = k54 / K_eq`, K_eq from the H2/HD partition functions (Chebyshev fit, 1.6 %, `scripts/fit_keq_neutral.jl`), DeltaH0/R = 412 K (Galli & Palla 2002) | k54/k55 vs exact K_eq within 3 % for 30-4000 K |
| cooling | `HighDensity{L,F}` carries the EmissionKernels level tables; `opacity = :tab` is the new default (net, CMB-coupled, per-molecule escape probability); `:ref` is a CPU-only validation hook (type-level dispatch, nothing in GPU code); tables are moved to the device once per backend (`_hd_to_backend`) | below |
| He as HD partner | enters cooling only (EmissionKernels: He is in the HD tables and in `HDlowHe`); no chemistry rate involves He + HD, so nothing changed in the network | |

**EmissionKernels (all cooling physics)**: reference multi-level solvers and data (`ref/`), the Phi tables and generator (`scripts/build_level_tables.jl`),
`Lambda = [B(T) - B(T_CMB)] Phi(ln n_H, ln T/T_CMB, ln T_CMB, w, sqrt f_H2)` (Float32, exact zero and correct sign at T_CMB by construction, no gate, no floor),
HD gate and 1e-32 floor removed (`_two_level_cooling` = `(lte/s)*low`, guarded only by the number format's `floatmin`; HD net of the CMB, He partner, `HDlow` refit for 10-40 K).
The 1e-32 edit in the EmissionKernels main working tree is NOT part of the branch (and is superseded by it).

**Opacity**: Sobolev, line by line, self-consistent with the populations, separately for HD and H2; `xi = n_X/|dv/dr|` with `|dv/dr| = sqrt(32 G rho/(3 pi))`
(local free-fall gradient: needs only the cell density; a host with |div v| passes `dvdr_scale`).  `xi = 0` is a table node: the thin limit is continuous.
Replaces the single RA04/Jeans beta that was applied to both molecules.

**Gates** (all CPU Float64/Float32 unless stated)

| gate | result |
|---|---|
| table vs reference multi-level, 300 random points (n_H 1e2-1e12, T/T_CMB 0.3-8, opacity 0 or 1e8-1e18, f_H2 4e-4-4e-3...1) | HD median 0.33 %, p99 4 %, max 7 %; H2 median 1.1 %, p99 8.7 %, max 17 % (corner: optically thick H2 at xi ~ 1e20, coarse opacity axis) |
| Lambda = 0 at T_CMB, sign below / above | exact (`level_deltaB`); 438 sign/zero checks pass, Float32 and Float64 |
| C^1: AD derivative vs central FD across node faces and table edges; unified-solver J.v gate (existing suite) | pass (< 2e-4) |
| one-zone free-fall collapse n_H 1e3 -> 1e12 through the SAME solver, tables vs on-the-fly multi-level reference with the cell's own composition | z = 21.8: T(e) <= 0.9 %, x_H2 <= 0.2 %, x_HD <= 1.8 %; z = 0 (no CMB): T <= 0.9 %, x_H2 <= 0.3 %, x_HD <= 1.9 % (after bounding the lookup T_c, below) |
| IGM history z = 200 -> 20 in Float32 and Float64 (existing suite) | pass (the product form needed the `floatmin` guard: a Float32 AD Jacobian went NaN at T ~ 10 K) |
| R02 central shell (Ripamonti & Abel 2004) | T within 12 % at 4 of 5 points; at n_H = 1.1e11 T = 1109 K vs 913 K (21 %): the multi-level reference with the same Sobolev gives 1100 K, so the difference is R02's own radiative-transfer opacity model, not the tables (tolerance there set to 25 %, documented in the tests) |
| cost per cell, default solver, deuterium, Float32, 1 thread | 169 / 345 us at n_H 1e4-1e7 / 1e7-1e10 vs baseline 168 / 345 us (high-density) |
| existing ChemistryKernels and EmissionKernels suites | pass (frozen cooling values regenerated for the intentional HDlow/He change) |
| CPU == CUDA parity (`test/test_hd_cuda.jl`) | A6000, 256 cells per class, Float32, deuterium, tables on the device: CPU vs CUDA e max 5.3e-7 / 5.0e-7 (n_H 1e4-1e7 / 1e7-1e10), HD p99 4.7e-7 / 4.0e-7 (run under gpu.lock, ~1 min) |

Findings during implementation: (i) a 4-D opacity-only table was insufficient: at n_H ~ 1e11 the gas is molecular and H2-H2 collisions change the vibrational cooling,
so the H2 table has a fifth axis sqrt(f_H2); (ii) linear interpolation in T_c needed 21 nodes (0.1 dex) for 0.3 % median error; (iii) for T/T_c above the table or T_c below it the CMB has no effect on any line,
so Phi is looked up at the nearest tabulated T_c with T/T_c <= 100 while B(T) - B(T_c) keeps the actual T_c; (iv) a type-unstable validation hook (`Ref{Any}`) had doubled the cost of every chemistry call.

Not changed / limits: HD ladder J <= 8 and no v > 0 (HD table underestimates above ~1000 K, where H2 dominates by > 100x); no HD + H+/e- data; o:p fixed 3:1; table composition baked as in the EmissionKernels note; H2 table valid for f_H2 in [0, 1] (linear in sqrt f_H2); x_e = 1e-5 baked (H2 per-molecule dependence <= 4 % for x_e <= 1e-4).

## References (SciX bibcodes; REF = refereed per SciX, checked 3 Dec 2026)

Galli & Palla 1998 `1998A&A...335..403G` (REF); Galli & Palla 2002 `2002P&SS...50.1197G` (REF); Galli & Palla 2013 `2013ARA&A..51..163G` (REF, ARA&A review; not used for numbers);
Stancil, Lepp & Dalgarno 1998 `1998ApJ...509....1S` (REF); Glover & Abel 2008 `2008MNRAS.388.1627G` (REF); Savin 2002 `2002ApJ...566..599S` (REF); Shavitt 1959 `1959JChPh..31.1359S` (REF);
Mielke et al. 2003 `2003PhRvL..91f3201M` (REF); Gerlich 1982 `1982sasp.nasa..304G` (**not refereed**); Honvault et al. 2013 `2013JPCA..117.9778H` (REF); Bhowmick et al. 2018 `2018PCCP...2026752B` (REF);
González-Lezana et al. 2013 `2013JChPh.139e4301G` (REF); Lepers et al. 2019 `2019MNRAS.488.4732L` (REF; erratum `2021MNRAS.500..430L` not flagged REF); Kreckel et al. 2010 `2010Sci...329...69K` (REF);
Miller et al. 2012 `2012PhRvA..86c2714M` (REF); Trevisan & Tennyson 2002 `2002PPCF...44.2217T` (REF); Cooke et al. 2018 `2018ApJ...855..102C` (REF); Pitrou et al. 2018 `2018PhR...754....1P` (REF);
Planck Collaboration 2020 `2020A&A...641A...6P` (REF); Lipovka et al. 2005 `2005MNRAS.361..850L` (REF); Coppola et al. 2011 `2011MNRAS.415..487C` (REF); Wrathmall et al. 2007 `2007MNRAS.382..133W` (REF);
Roueff & Flower 1999 `1999MNRAS.305..353R` (REF); Flower et al. 1999 (Flower & Roueff) `1999MNRAS.309..833F` (REF); Flower et al. 2000 `2000MNRAS.314..753F` (REF); Roueff & Zeippen 1999 `1999A&A...343.1005R` (REF);
Desrousseaux et al. 2018 `2018JPCA..122.8390D` (REF); Wan et al. 2019 `2019MNRAS.488..381W` (REF); Wan et al. 2018 `2018ApJ...862..132W` (REF); Abgrall et al. 1982 `1982A&AS...50..505A` (REF);
Schaefer 1990 `1990A&AS...85.1101S` (REF; quoted via GP02 only); Lique 2015 `2015MNRAS.453..810L` (REF); Le Bourlot et al. 1999 `1999MNRAS.305..802L` (REF); Gerlich 1990 `1990JChPh..92.2377G` (REF);
Komasa et al. 2011 `2011JCTC....7.3105K` (REF); Wolniewicz et al. 1998 `1998ApJS..115..293W` (REF); Pachucki & Komasa 2011 `2011PhRvA..83c2501P` (REF); Lee et al. 2008 `2008ApJ...689.1105L` (REF);
Ripamonti & Abel 2004 `2004MNRAS.348.1019R` (REF); Schöier et al. 2005 `2005A&A...432..369S` (REF); van der Tak et al. 2020 `2020Atoms...8...15V` (REF); Müller et al. 2005 `2005JMoSt.742..215M` (REF);
Dubernet et al. 2024 `2024A&A...683A..40D` (REF); Chatzikos et al. 2023 `2023RMxAA..59..327C` (REF).
