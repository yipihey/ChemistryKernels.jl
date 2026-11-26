# High-density primordial chemistry (`highdens.jl`) — branch `high-density`

Opt-in (`highdens = HighDensity(...)`, requires `dense = true`); `nothing` is bit-identical.
Plumbed through `evolve_cell`, `solve_chem!`, `solve_chem_device!` (CPU/CUDA, Float32).

## Survey (before this work)
Had: k22 (H+H+H, ABN02-type, 1.3e-32 (T/300)^-0.38 | ^-1), `dense=true` closure (K_H2/Saha, k13 LTE
partner k22*K_H2, formation heating charged from actual dn_H2), `ih2optical` (RA04 n^-0.45 on H2
only, EmissionKernels; not wired into evolve_cell), H2LTE/HDlte cooling (Glover&Abel08, Coppola11),
gas_temperature with H2 gamma(T).
Gaps: no selectable 3-body rate; no H+H+H2 channel; no HD opacity; no local-length opacity; no CIE;
no CIE/line thick-thin transition; hydro-gamma(x_H2) not available to hosts.

## Added
| piece | choice | reference (all verified refereed on ADS/SciX) |
|---|---|---|
| k_HHH | `:abn02` (default = k22), `:pss83` 5.5e-29/T, `:fh07` 1.44e-26 T^-1.54, `:forrey13` 6e-32 T^-1/4 + 2e-31 T^-1/2 | ABN02 (2002Sci...295...93A), PSS83 (1983ApJ...271..632P), FH07 (2007MNRAS.377..705F), Forrey13 (2013ApJ...773L..25F); forms via Glover&Abel08 (2008MNRAS.388.1627G) eq 21-22, RA04 eq 31 |
| H+H+H2 | k = k_HHH/8 (option `hhh2_ratio`), folded into effective k22 so the LTE partner follows | PSS83; GA08 |
| line opacity | `:ra04` min(1,(rho/1.34e-14)^-0.45); `:jeans` beta=(1-e^-tau)/tau, tau = n_H2 min(L_J,Lmax)/Ncrit | Ripamonti & Abel 2004 (2004MNRAS.348.1019R) eq 22; Jeans form fitted (Ncrit=6.5e25 cm^-2) to RA04 at 1e12 |
| CIE | 0.054 rho T^4 rho_H2 (1-e^-tau_c)/tau_c, tau_c=(rho/3.3e-8)^2.8, T<=7000 K | RA04 eq 5 + App. A |
| HD | same beta as H2 (approximation; HD is a trace coolant at these n) | — |
| gamma(T,x_H2) | `gamma_eff` | already in gas_temperature |

`:jeans` uses only (rho,T,n_H2) of the cell, so it needs no extra field; a host Sobolev/core length
can be supplied as `Lmax`.  Unverified on ADS: Turk et al. 2011 (ApJ 726, 55; bibcode 2011ApJ...726...55T,
found but not checked for refereed flag).  Forrey 2013 PRA (2013PhRvA..88e2709F) is the theory paper;
the fit is the ApJL letter.

## Validation
`prototypes/highdens_collapse.jl` (free-fall one-zone, n=1 -> 1e16), `test/test_highdens.jl`,
figure `docs/highdens_collapse.jpg`.  PSS83 + Jeans opacity + CIE reproduces the Ripamonti+2002
radiative-transfer central-shell track (RA04 Table 2) within ~3 % in T and ~0.05 in f_H2 from 1e11 to 1e15.
ABN02 puts the H2 transition ~0.5 dex higher in n, FH07 0.5 dex lower (the literature spread).
Without opacity the gas cools back to ~850 K at 1e12 (unphysical).
