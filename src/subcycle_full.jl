# subcycle_full.jl — the DEFAULT fast chemistry solver (`solve_chem_device!(...; solver = :subcycle)`).
#
# A sub-cycler with ONE scheme for every limit and ALL physics always on (no density gate):
#   * physics = the unified solver's RHS (unified.jl): selectable three-body H2 (k22 incl. H+H+H2), density-dependent k13
#     (LTE detailed-balance limit), k1r, Jeans-length H2/HD opacity (underflow-free `jeans_length`), CIE, helium CIE stages,
#     Compton, gamma_eff in the T inversion (`_temp_unified`), chemical heating/cooling of the H2 formation/dissociation
#     channels (H-, H2+, 3-body, HeH+) and 13.6 eV ionisation heating, all charged from the reaction rates.
#   * integrator = ROS2 (Verwer; L-stable Rosenbrock-W, second order for ANY Jacobian) on the stiff, energy-coupled state (HII, H2, e, HD),
#     with an exact Jacobian formed lazily (only after a failed step, then reused for _FULL_JMAX sub-steps): the chain rule J = dF/d(x,y,HD)|_T
#     + dF/dT (dT/du)^T evaluated in two cheap dual-number passes (3 abundance partials with T plain; 1 T partial with plain abundances) and the
#     implicit derivative of the T inversion (`_full_jac_2p`; the 4-partial one-pass AD `_full_jac_ad4` is kept as the test oracle).
#     The H2 <-> 3H pair, the ionisation pair, the Compton coupling and the D <-> HD exchange relax to their equilibria AUTOMATICALLY: no
#     equilibrium closure, no Saha closure, no implicit/explicit Compton switch.
#   * step control = the embedded first-order solution (y + k1): error estimate (k1 + k2)/2 in units of the scales of (HII, H2 above 1e-4 H,
#     e, HD above _FULL_HDFLOOR of the D nuclei) <= etol; a rejected step is re-solved smaller (no fixed number of shrinks: unstable H2 growth
#     modes of the three-body regime need lambda*dt < ~0.5).  The old rule "relative change <= dtfrac" accepted steps that sat on a period-2
#     limit cycle of the linearly-implicit Euler step (5000 sub-steps = the itcap) and, after 6 failed shrinks, held a clamped state for the
#     whole call (H2 -> 0, e wrong by 30 %): both were invisible to a change-based controller.
#   * deuterium: D nuclei conserved (DI = 2 (D_t - HD/3)), D+ eliminated algebraically; D + H- -> HD uses the network's mass-equivalent
#     convention (1.5 k56 yDI yHM) and k56 = 0.5 k8 (Glover & Abel 2008, MNRAS 388, 1627; see rates_deuterium.jl).
# H nuclei are conserved exactly (HI is the remainder).  Pure, allocation-free, GPU-safe.

using StaticArrays: SVector, SMatrix, lu
using ForwardDiff

export evolve_cell_default

const _FULL_JREF = 0.3             # relative state change (ln e, x/sx, y/sy) after which the Jacobian is rebuilt (Rosenbrock-W: staleness costs steps, not order)
const _FULL_EFAC = 10.0           # the error of ln e is held to etol / _FULL_EFAC per sub-step (accumulating variable)
const _FULL_DLNMAX = 0.1          # |Delta ln e| per sub-step allowed at etol = 1 unit of error: the limit is |k1_e| <= dlnmax (fdl = etol/dlnmax scales it into rc)
const _FULL_STIFF = 100.0          # a failed step with error estimate > _FULL_STIFF * etol (or inadmissible) triggers a Jacobian
const _FULL_NTRY = 6              # step-size re-solves per sub-step (Jacobian reused)
const _FULL_HDFLOOR = 1.0e-8     # HD below this fraction of the D budget is not resolved by the step control
const _FULL_TINY = 1.0e-20
const _DT_FD     = 0.02           # relative T step of the finite difference dF/dT (only a Jacobian: any value gives the same fixed point)

# T inversion of unified.jl's `_temp_unified`, iterated to convergence (the fixed point is contractive: gamma_eff changes slowly with T)
# instead of a fixed 10 passes: same fixed point to 4 eps, typically 2-3 passes (each pass = exp + expm1, also differentiated under AD).
@inline function _temp_default(rho, e, n_no_h2, nH2)
    R = typeof(e); kB = R(KBOLTZ)
    T = rho * e / (kB * (R(1.5) * n_no_h2 + R(2.5) * nH2))
    T = max(T, R(MIN_TEMPERATURE))
    for _ in 1:10
        Tn = max(rho * e / (kB * (R(1.5) * n_no_h2 + _cv_h2(T) * nH2)), R(MIN_TEMPERATURE))
        done = abs(_val(Tn) - _val(T)) <= R(4) * eps(R) * _val(Tn)
        T = Tn
        done && break
    end
    return T
end

# rates with the deuterium switch carried in the TYPE (Val), so the NamedTuple type is concrete on the GPU (unified.jl's `p.deut` is a value)
@inline function _rates_full(T, yHI, nH2, Hz, cr, p, ::Val{DD}) where {DD}
    R = typeof(T)
    K0 = _build_rates_cr(T, yHI, Hz, cr; deuterium = DD)
    k22e = _k3b_eff(T, yHI, nH2, p.hd, R(p.fh) * p.d)
    k13d = k13_dense(T, R(p.fh) * p.d, K0.k13, k22e)
    return merge(K0, (; k22 = k22e, k13 = k13d, k1r = k1r_db(T, K0.k1)))
end

# radiative + opacity + CIE energy rate (erg cm^-3 s^-1) of the cell: a function of (n_HI, n_HII, n_e, n_H2, n_HD, n_tot, T) only
@inline function _full_cool(h, x, ne, nH2, nHD, ntot, T, c)
    R = typeof(T); z = zero(R)
    edot = cooling_edot(h, x, c.nHeI, ne, z, z, T, c.zt; nH = c.nHp, metals = nothing, cool_tables = nothing,
                        nHeII = c.nHeII, nHeIII = c.nHeIII)
    return edot + highdens_edot_direct(c.hd, c.rho, T, h, x, c.nHeI, ne, nH2, nHD, ntot, c.zt)
end

# ── right-hand side of the stiff triple and its analytic species Jacobian (rates, T and the algebraic closure frozen) ──
@inline function _full_fxyg(x, y, h, HD, T, K, c, Dv::Val{DD}) where {DD}
    R = typeof(x)
    ne = x + c.ne0; h = max(h, R(_FULL_TINY))     # positivity guard (a stage can step past zero)
    k1=K.k1; k2=K.k2; k8=K.k8; k9=K.k9; k10=K.k10; k11=K.k11; k12=K.k12; k13=K.k13
    k16=K.k16; k17=K.k17; k19=K.k19; k22=K.k22; k57=K.k57; k58=K.k58; kb=K.k_beta1s; k28=K.k28; k1r=K.k1r
    # algebraic intermediaries at THIS (x, y, T): recomputed in every evaluation so that the finite difference in T sees their
    # response (the fast H-/H2+ and D+ cycles nearly cancel in the net rates; a frozen value would leave a spurious imbalance)
    HM, H2II = _molecular_intermediates(h, x, ne, y, K)
    nH2II = H2II / R(2); nHeI = c.nHeI
    nHeH = equilibrium_HeH(nHeI, x, ne, h, K.kHeH_ra, K.kHeH_H, K.kHeH_e, K.gamma_HeH)
    cH = K.kHeH_H * nHeH                         # d rHeH / d h
    rHeH = cH * h
    z = zero(R)
    R52 = z; R53 = z; R54 = z; R55 = z
    dR52 = z; dR53 = z; dR54 = z; dR55 = z
    DNET = z                                     # net H+ source of the D charge-exchange cycle at quasi-steady D+: (k1 DI - k2 D+) ne / 2
    Fhd = z; dFhddHD = -one(R); dFydHD = z
    if DD
        # c.Dt = total D nuclei per cm^3 = (D/H) n_H (Cooke et al. 2018), carried against the TOTAL H-nucleus density, so it is
        # independent of the H state (HI / H2 / H+).  D + D+ + HD = Dt exactly:  n_D + n_D+ = Dt - HD/3.
        DI2 = R(2) * max(c.Dt - HD / R(3), z)                                  # y(D) + y(D+) = 2 (n_D + n_D+)
        aa = k1*ne + K.k50*x; bb = R(2)*K.k53*x/R(3); cc = k2*ne + K.k51*h + K.k52*y/R(2)
        DII = (aa*DI2 + bb*HD) / (cc + aa)                                       # D+ from charge-exchange / ionisation balance
        DI = DI2 - DII                                                           # neutral D (no D+ double counting)
        DNET = ne * (k1 * DI - k2 * DII) / R(2)
        R52 = K.k52 * DII * y / R(4);  dR52 = K.k52 * DII / R(4)          # d/dy
        R53 = K.k53 * x * HD / R(3);   dR53 = K.k53 * HD / R(3)           # d/dx
        R54 = K.k54 * DI * y / R(4);   dR54 = K.k54 * DI / R(4)           # d/dy
        R55 = K.k55 * HD * h / R(3);   dR55 = K.k55 * HD / R(3)           # d/dh
        R56 = K.k56 * DI * HM / R(2)
        Fhd = R(3)*(R52 + R54 + R56) - (K.k53*x + K.k55*h)*HD
        dDII = (-R(2)/R(3)*aa + bb) / (cc + aa)
        dDI = -R(2)/R(3) - dDII
        dFhddHD = R(3)*(K.k52*y/R(4)*dDII + (K.k54*y/R(4) + K.k56*HM/R(2))*dDI) - (K.k53*x + K.k55*h)
        dFydHD = R(2)*(-K.k52*y/R(4)*dDII + K.k53*x/R(3) - K.k54*y/R(4)*dDI + K.k55*h/R(3))
    end
    A = k1*ne + k57*h + k58*nHeI + kb
    B = k2*ne + k9*h + k11*y/R(2) + (k16 + k17)*HM + k1r*ne*ne
    Fx = A*h + k10*H2II*h/R(2) + k28*nH2II - B*x - rHeH + DNET
    dFxdx = (k1 - k57)*h - A - k10*H2II/R(2) - B - x*(k2 - k9 + R(2)*k1r*ne) + cH
    dFxdy = -k57*h - A - k10*H2II/R(2) - x*(k11/R(2) - k9) + cH
    L = k13*h + k11*x + k12*ne
    srcH = k8*HM + k10*H2II/R(2) + cH + R(3)*k22*h*h                 # d(source/2)/d(-h)
    Fy = R(2)*(k8*HM*h + k10*H2II*h/R(2) + k19*nH2II*HM + rHeH + k22*h*h*h) - L*y - R(2)*R52 + R(2)*R53 - R(2)*R54 + R(2)*R55
    dFydy = -R(2)*srcH - L + k13*y - R(2)*dR52 - R(2)*dR54 - R(2)*dR55
    dFydx = -R(2)*srcH + y*(k13 - k11 - k12) + R(2)*dR53 - R(2)*dR55
    # energy (volumetric, erg cm^-3 s^-1) without the H2-binding charge: radiative sum + opacity + CIE + radiated parts of the
    # formation channels + 13.6 eV from three-body recombination (the collisional-ionisation cooling is inside cooling_edot)
    fcr = c.nHp / (c.nHp + R(1.0e8))
    eV = R(_ERG_PER_EV)
    a1 = R(4.48) - fcr*R(3.53); a2 = R(4.48) - fcr*R(1.83); a3 = (one(R) - fcr)*R(4.48)
    Q = eV*(a1*k8*HM*h + a2*(k10*nH2II + cH)*h + a3*k22*h*h*h + R(4.48)*k19*nH2II*HM - R(2.65)*k11*x*y/R(2))
    dQdh = eV*(a1*k8*HM + a2*(k10*nH2II + cH) + R(3)*a3*k22*h*h)
    dQdx = -dQdh - eV*R(2.65)*k11*y/R(2)
    dQdy = -dQdh - eV*R(2.65)*k11*x/R(2)
    nHD = DD ? HD / R(3) : z
    ntot = c.nHe + h + x + ne + y/R(2) + HM + nH2II
    edot = _full_cool(h, x, ne, y/R(2), nHD, ntot, T, c)
    EI = R(E_H_ION)
    edot += -Q + EI*k1r*ne*ne*x
    # no cooling at the temperature floor (nothing left to radiate; keeps cold-vacuum cells from taking thousands of sub-steps)
    edot = ifelse((T <= R(1.01) * R(MIN_TEMPERATURE)) & (edot < z), zero(edot), edot)
    dGdx = -dQdx + EI*(k1r*(ne*ne + R(2)*ne*x) - k1*(h - ne))
    dGdy = -dQdy + EI*k1*ne
    return (; Fx, Fy, Fhd, G = edot, dFxdx, dFxdy, dFydx, dFydy, dFhddHD, dFydHD, dGdx, dGdy)
end

# ── the sub-cycler ─────────────────────────────────────────────────────────────────────────────────────────────────────────
"""
    evolve_cell_default(rho, e, HII_m, H2I_m, HDI_m, dt, z; hubble, Om, OL, fh, deuterium, hubble_expansion,
                        adot_over_a, highdens = HighDensity(), itcap, etol) -> (e, HII_m, H2I_m, HDI_m, consumed)

Primordial gas (H, He, D), all physics always on, one linearly-implicit scheme in every limit (see the file header).
Same contract as `evolve_cell`.  `etol` = tolerance of the embedded error estimate of one ROS2 step, in units of the scales of (HII, H2 above
1e-4 of the H nuclei, e, HD above 1e-4 D): the accuracy knob (error vs the converged solution ~ etol/5 .. etol; 0.02 default).
"""
@inline function evolve_cell_default(rho, e, HII_m, H2I_m, HDI_m, dt, z;
                                     hubble = 71.0, Om = 0.27, OL = 0.73, fh = FH_DEFAULT,
                                     deuterium::Bool = false, hubble_expansion::Bool = false,
                                     adot_over_a = NaN, highdens::HighDensity = _hd_default(),
                                     itcap::Int = _SUB_ITMAX, etol::Real = 0.02, dlnmax::Real = _FULL_DLNMAX)
    R = typeof(e); mh = R(MH); tiny = R(_FULL_TINY)
    rho = ifelse(rho > R(1.0e-35), rho, R(1.0e-35))
    e   = ifelse(e > tiny, e, tiny)
    HII_m = ifelse(HII_m > zero(R), HII_m, zero(R)); H2I_m = ifelse(H2I_m > zero(R), H2I_m, zero(R))
    deuterium && (HDI_m = ifelse(HDI_m > zero(R), HDI_m, zero(R)))
    return _full_core(rho, e, HII_m, H2I_m, HDI_m, dt, z, hubble, Om, OL, fh, Val(deuterium), hubble_expansion,
                      adot_over_a, highdens, itcap, etol, dlnmax)
end

# right-hand side as a function of the stiff state u = (x, y, h, e, HD) with T, the rates and the algebraic closure re-evaluated at u
# (He stages, Hrem, ne0 frozen at the sub-step start): the function the forward-mode AD Jacobian differentiates.  h (atomic H) is a STATE
# variable with its own scale: in a fully ionised gas (h ~ 1e-7 H) or a molecular core (h ~ 1e-3 H) it cannot be formed as the remainder
# H - x - y of f32 numbers (eps * H resolution), nor advanced through the increments of x (ulp(x) > h).  The H nuclei budget
#   x + y + h + yHD/3 = const          (F_h = -F_x - F_y - F_HD/3: a linear invariant, preserved exactly by every Rosenbrock step)
# is therefore the check (not the definition) of h; its rows make J singular, which (I - gam dt J) tolerates.
@inline function _full_F(u::SVector{5,R}, c, Hz, cr, p, rho, hexp, Hz_ad, Dv::Val{DD}) where {R,DD}
    x = u[1]; y = u[2]; h = max(u[3], R(_FULL_TINY)); e = u[4]; hd = u[5]
    T = _temp_default(rho, e, c.nHe + h + x + (x + c.ne0), y / R(2))
    K = _rates_full(T, h, y / R(2), Hz, cr, p, Dv)
    r = _full_fxyg(x, y, h, hd, T, K, c, Dv)
    Fe = r.G / rho + R(E_H2_BIND) * r.Fy / (R(2) * rho)
    hexp && (Fe -= R(2) * Hz_ad * e)
    Fhd = DD ? r.Fhd : zero(R)
    return SVector{5,R}(r.Fx, r.Fy, -(r.Fx + r.Fy + Fhd / R(3)), Fe, Fhd)
end

# Jacobian of (F_x, F_y, F_h, F_e, F_HD) w.r.t. (x, y, h, e, HD) in the unscaled variables, by forward-mode AD of `_full_F` (T, rates and the
# algebraic closure re-evaluated) with ONE pass of 5 partials (the test oracle; the default is the two-pass form below).
@inline function _full_jac_ad4(x, y, h, yHD, e, c, Hz, cr, p, rho, hexp, Hz_ad, Dv::Val{DD}) where {DD}
    R = typeof(x); z = zero(R); o = one(R)
    TG = typeof(ForwardDiff.Tag(_full_F, R))
    D5(v, j) = ForwardDiff.Dual{TG}(v, ForwardDiff.Partials{5,R}(ntuple(k -> k == j ? o : z, Val(5))))
    F = _full_F(SVector{5}(D5(x, 1), D5(y, 2), D5(h, 3), D5(e, 4), D5(yHD, 5)), c, Hz, cr, p, rho, hexp, Hz_ad, Dv)
    pa(i, j) = ForwardDiff.partials(F[i], j)
    J = SMatrix{5,5,R}(ntuple(k -> pa((k - 1) % 5 + 1, (k - 1) ÷ 5 + 1), Val(25)))
    DD && return J
    return hcat(J[:, 1:4], SVector{5,R}(z, z, z, z, -o))
end
# ── two-pass Jacobian (default): J = dF/d(x, y, h, HD)|_T  +  (dF/dT) (dT/du)^T ────────────────────────────────────────────────────────
# F depends on the state u = (x, y, h, e, HD) through the abundances (x, y, h, HD) and through T(u) only (e enters ONLY through T).  Hence
#   pass A: 4 partials w.r.t. (x, y, h, HD) with T a PLAIN number  -> every T-fit (rates, cooling coefficients) is a plain scalar;
#   pass B: 1 partial w.r.t. T with plain abundances              -> the derivative of every fit costs one extra dual component;
#   dT/du:  the (cheap) temperature inversion.
# This is the exact total derivative (chain rule, no step size, no approximation) and equals the full 5-partial AD to round-off.
@inline function _full_FT(x, y, h, hd, T, c, Hz, cr, p, rho, Dv::Val{DD}) where {DD}
    R = typeof(rho)
    K = _rates_full(T, max(h, R(_FULL_TINY)), y / R(2), Hz, cr, p, Dv)
    r = _full_fxyg(x, y, h, hd, T, K, c, Dv)
    Fhd = DD ? r.Fhd : zero(R)
    return SVector(r.Fx, r.Fy, -(r.Fx + r.Fy + Fhd / R(3)), r.G / rho + R(E_H2_BIND) * r.Fy / (R(2) * rho), Fhd)
end
# pass A: abundances dual (4 partials), T plain.  Out of line: each pass keeps its own register footprint.
@noinline function _jac_passA(x, y, h, yHD, T, c, Hz, cr, p, rho, Dv::Val{DD}) where {DD}
    R = typeof(x); z = zero(R); o = one(R)
    D4(v, j) = ForwardDiff.Dual{:ck_jacA}(v, ForwardDiff.Partials{4,R}((j == 1 ? o : z, j == 2 ? o : z, j == 3 ? o : z, j == 4 ? o : z)))
    F = _full_FT(D4(x, 1), D4(y, 2), D4(h, 3), D4(yHD, 4), T, c, Hz, cr, p, rho, Dv)
    pa(i, j) = ForwardDiff.partials(F[i], j)
    return SMatrix{5,4,R}(ntuple(k -> pa((k - 1) % 5 + 1, (k - 1) ÷ 5 + 1), Val(20)))
end
# pass B: T dual (1 partial), abundances plain
@noinline function _jac_passB(x, y, h, yHD, T, c, Hz, cr, p, rho, Dv::Val{DD}) where {DD}
    F = _full_FT(x, y, h, yHD, ForwardDiff.Dual{:ck_jacB}(T, one(typeof(x))), c, Hz, cr, p, rho, Dv)
    return SVector(ntuple(i -> ForwardDiff.partials(F[i], 1), Val(5)))
end
@inline function _full_jac_2p(x, y, h, yHD, e, c, Hz, cr, p, rho, hexp, Hz_ad, Dv::Val{DD}) where {DD}
    R = typeof(x); z = zero(R); o = one(R)
    # T and dT/du by implicit differentiation of  rho e / kB = T (1.5 n + cv(T) n_H2),  n = n_He + h + 2 x + n_e0  (= 0 where the 1 K floor is active)
    hh = max(h, R(_FULL_TINY))
    nn = c.nHe + hh + x + (x + c.ne0); n2 = y / R(2)
    T = _temp_default(rho, e, nn, n2)
    cv = _cv_h2(T)
    dcv = ForwardDiff.partials(_cv_h2(ForwardDiff.Dual{:ck_cv}(T, o)), 1)
    kB = R(KBOLTZ)
    den = R(1.5) * nn + (cv + T * dcv) * n2
    dh = ifelse(h > R(_FULL_TINY), o, z)
    tT = ifelse(T > R(MIN_TEMPERATURE), o, z)
    dTx = -tT * T * R(1.5) * R(2) / den
    dTy = -tT * T * (cv * R(0.5)) / den
    dTh = -tT * T * R(1.5) * dh / den
    dTe = tT * (rho / kB) / den
    FA = _jac_passA(x, y, h, yHD, T, c, Hz, cr, p, rho, Dv)     # 5x4 matrix dF/d(x, y, h, HD) at fixed T
    FB = _jac_passB(x, y, h, yHD, T, c, Hz, cr, p, rho, Dv)     # dF/dT
    colj(j, dTj) = SVector{5,R}(ntuple(i -> FA[i, j] + FB[i] * dTj, Val(5)))
    cx = colj(1, dTx); cy = colj(2, dTy); ch = colj(3, dTh)
    ce = SVector{5,R}(FB[1] * dTe, FB[2] * dTe, FB[3] * dTe, FB[4] * dTe - (hexp ? R(2) * Hz_ad : z), DD ? FB[5] * dTe : z)
    chd = DD ? SVector{5,R}(FA[1, 4], FA[2, 4], FA[3, 4], FA[4, 4], FA[5, 4]) : SVector{5,R}(z, z, z, z, -o)
    return hcat(cx, cy, ch, ce, chd)
end
# out of line: its register footprint (dual numbers) then does not enlarge the main loop
@noinline _full_jac(x, y, h, yHD, e, c, Hz, cr, p, rho, hexp, Hz_ad, Dv::Val{DD}) where {DD} =
    _full_jac_2p(x, y, h, yHD, e, c, Hz, cr, p, rho, hexp, Hz_ad, Dv)

@inline _full_admissible(x, y, h, e, hd, Dt, ::Type{R}) where {R} =
    isfinite(x) & isfinite(y) & isfinite(h) & isfinite(e) & isfinite(hd) & (x >= zero(R)) & (y >= zero(R)) & (h > zero(R)) & (e > zero(R)) &
    (hd >= zero(R)) & (hd <= R(3) * Dt * R(1.0000001))

@inline function _full_core(rho, e, HII_m, H2I_m, HDI_m, dt, z, hubble, Om, OL, fh, Dv::Val{DD}, hexp,
                            adot_over_a, hd, itcap, etol, dlnmax) where {DD}
    R = typeof(e); mh = R(MH); tiny = R(_FULL_TINY); f = R(etol); fdl = R(etol) / R(dlnmax)
    d = rho / mh
    nHp = R(fh) * d; nHe = (one(R) - R(fh)) * d / R(4)
    z0 = R(z); Hz0 = hubble_z_of(z0; hubble = hubble, Om = Om, OL = OL)
    Hz_ad = isnan(adot_over_a) ? Hz0 : R(adot_over_a)
    evolve_z = !isnan(adot_over_a)
    p = (; deut = DD, hd, fh = R(fh), d)
    x = HII_m / mh; y = H2I_m / mh; yHD = DD ? HDI_m / mh : zero(R)
    x = ifelse(x > tiny, x, tiny)
    # total D nuclei (D + D+ + HD) = (D/H) x total H nuclei, independent of the H state; D+ and D are algebraic in _full_fxyg
    Dt = DD ? R(DTOH_NUMBER) * nHp : zero(R)
    ne_lag = x
    ttot = zero(R); iter = 0; njac = 0; nrs = 0
    cr0 = cmb_rates(comp2_cmb(z0))     # T_rad is frozen unless the host evolves z: build the (HyRec-EMLA-bearing) CMB rate set once
    dt_next = R(dt)
    one_ = one(R)
    Jc = zero(SMatrix{5,5,R}); jage = 0; jvalid = false; jfresh = false
    h = max(nHp - yHD / R(3) - x - y, tiny)        # atomic H (+ the fast intermediates until the first closure): a STATE variable from here on
    eJ = e; xJ = x; yJ = y; hJ = h; Ipre = zero(R)
    while ttot < dt && iter < itcap
        iter += 1
        rem = dt - ttot
        if evolve_z
            zt = (one_ + z0) * exp(-Hz_ad * ttot) - one_
            Tc = comp2_cmb(zt); Hz = hubble_z_of(zt; hubble = hubble, Om = Om, OL = OL); cr = cmb_rates(Tc)
        else
            zt = z0; Hz = Hz0; cr = cr0
        end
        # algebraic closure at the start of the sub-step (H-, H2+, He stages from the previous n_e; lagged one sub-step)
        hcur = h + Ipre          # atomic H + the nuclei currently held by the fast intermediates = the pool the closure draws from
        T = _temp_default(rho, e, nHe + hcur + x + ne_lag, y / R(2))
        K = _rates_full(T, hcur, y / R(2), Hz, cr, p, Dv)
        nHeI, nHeII, nHeIII = helium_equilibrium(K.she1, K.she2, K.k3, K.k4, K.k5, K.k6, ne_lag, nHe)
        HM, H2II = _molecular_intermediates(hcur, x, ne_lag, y, K)
        Hrem = max(nHp - yHD/R(3) - HM - H2II, tiny)
        # the fast intermediates (H-, H2+) re-closed at this sub-step exchange nuclei with the atomic pool: advance h by the CHANGE of
        # their content (compensated bookkeeping: no Hrem - x - y remainder)
        Iint = min(HM + H2II, hcur)             # (the pool cannot lend more nuclei than it holds: keeps the bookkeeping exact)
        h = max(hcur - Iint, tiny); Ipre = Iint
        e1K = R(KBOLTZ) * R(MIN_TEMPERATURE) * (R(1.5) * (nHe + h + x + ne_lag) + R(1.25) * y) / rho   # energy at the 1 K floor: below it e is not resolved
        ne0 = nHeII + R(2)*nHeIII - HM + H2II/R(2)
        c = (; Hrem, ne0, nHeI, nHeII, nHeIII, nHp, nHe, hd, rho, zt, Dt)
        # RHS (every sub-step) and Jacobian (W-method: re-evaluated every _FULL_JMAX sub-steps or after a re-solve, otherwise reused)
        r0 = _full_fxyg(x, y, h, yHD, T, K, c, Dv)
        rho_i = one_ / rho
        eb2 = R(E_H2_BIND) * rho_i / R(2)
        Fe = r0.G * rho_i + eb2 * r0.Fy
        hexp && (Fe -= R(2) * Hz_ad * e)
        sx = max(x, R(1.0e-12)*Hrem)
        # y is SOLVED in units of itself (floor 1e-10 H) so that the round-off of the linear solve (~eps x the largest increment) cannot push a
        # tiny y (fully ionised gas: y ~ 1e-20) negative; the error CONTROL still sees it in units of max(y, 1e-4 H) (unresolved below that)
        sy = max(y, R(1.0e-10)*Hrem); syc = max(y, R(1.0e-4)*Hrem)
        sh = max(h, R(1.0e-10)*Hrem)
        sd = max(yHD, R(_FULL_HDFLOOR) * R(3) * Dt + tiny)
        # the Jacobian is only formed when the step it would serve is not already accurate without it (a step whose relative change
        # is <= dtfrac as an explicit Euler step needs no linearisation; a stiff one fails that test and gets the AD Jacobian)
        # refresh on STATE change (not age): the stale Jacobian is replaced when e has moved by more than _FULL_JREF in ln, or x or y by
        # more than _FULL_JREF of their scale; in quasi-steady cells nothing moves and it is never rebuilt, along a cooling front every step
        if jvalid & ((abs(log(e / eJ)) > R(_FULL_JREF)) | (abs(x - xJ) > R(_FULL_JREF) * sx) | (abs(y - yJ) > R(_FULL_JREF) * max(y, R(0.01) * Hrem)) | (abs(h - hJ) > R(_FULL_JREF) * sh))
            Jc = _full_jac(x, y, h, yHD, e, c, Hz, cr, p, rho, hexp, Hz_ad, Dv); njac += 1
            jage = 0; eJ = e; xJ = x; yJ = y; hJ = h
        end
        jage += 1
        jfresh = jvalid & (jage == 1)
        Fd = DD ? r0.Fhd : zero(R)
        se = e
        Fh = -(r0.Fx + r0.Fy + Fd / R(3))
        Fv = SVector{5,R}(r0.Fx / sx, r0.Fy / sy, Fh / sh, Fe / se, Fd / sd)
        sv = SVector{5,R}(sx, sy, sh, se, sd)
        dtt = min(rem, dt_next)
        xn = x; yn = y; hn = h; en = e; hdn = yHD
        rc = zero(R); stuck = false; okl = false
        gam = one_ + one_ / sqrt(R(2))                 # ROS2 (Verwer): L-stable, second order for ANY J (Rosenbrock-W)
        for itry in 1:_FULL_NTRY
            Js = _scale_jac(Jc, sv)
            Wlu = lu(_ident(Val(5), R) - (gam * dtt) * Js; check = false)
            k1 = _lusolve(Wlu, dtt * Fv)
            x1 = x + k1[1]*sx; y1 = y + k1[2]*sy; h1 = h + k1[3]*sh; e1 = e + k1[4]*se; d1 = DD ? yHD + k1[5]*sd : yHD
            ok = _full_admissible(x1, y1, h1, e1, d1, Dt, R)
            xn = x; yn = y; en = e; hdn = yHD; rc = R(1.0e30)
            if ok
                F1 = _full_F(SVector{5,R}(x1, y1, h1, e1, d1), c, Hz, cr, p, rho, hexp, Hz_ad, Dv)
                k2 = _lusolve(Wlu, dtt * SVector{5,R}(F1[1] / sx, F1[2] / sy, F1[3] / sh, F1[4] / se, DD ? F1[5] / sd : zero(R)) - R(2) * k1)
                du = R(1.5) * k1 + R(0.5) * k2
                xn = x + du[1]*sx; yn = y + du[2]*sy; hn = h + du[3]*sh; en = e + du[4]*se; hdn = DD ? yHD + du[5]*sd : yHD
                ok = _full_admissible(xn, yn, hn, en, hdn, Dt, R)
                # embedded first-order solution y + k1: error estimate (k1 + k2) / 2, in units of the scales
                rcx = max(abs(k1[1] + k2[1]), abs(k1[2] + k2[2]) * (sy / syc), abs(k1[3] + k2[3]), DD ? abs(k1[5] + k2[5]) : zero(R)) / R(2)
                rce = abs(k1[4] + k2[4]) * (e / max(e, e1K)) / R(2)
                # The energy is the INTEGRATED variable: its per-step errors accumulate (N sub-steps: N etol, i.e. the arrival time of a cooling
                # front is off by 40-100 x etol at ~50 sub-steps), whereas x, y, HD relax onto the slow manifold and forget theirs.  So the
                # error of ln e is bounded by etol / _FULL_EFAC per sub-step.
                rc = ok ? max(rcx, R(_FULL_EFAC) * rce) : R(1.0e30)
                # Jacobian-based limit on the change of ln e per sub-step (the linearly implicit increment k1[4]) so a cooling front whose
                # (k1+k2)/2 vanishes on a stiff decay is not crossed in a few steps
                rc = max(rc, abs(k1[4]) * fdl)
                isfinite(rc) || (rc = R(1.0e30); ok = false)
            end
            okl = ok
            (ok & (rc <= f)) && break
            nrs += 1
            if itry == _FULL_NTRY
                stuck = true               # not accepted after _FULL_NTRY shrinks: keep shrinking in the next pass (below)
                break
            end
            if jfresh | (ok & (rc < R(_FULL_STIFF) * f))    # a mild error is cured by a smaller step: the Jacobian is for stiff failures
                dtt = dtt * (ok ? max(R(0.1), R(0.9) * sqrt(f / rc)) : R(0.2))
            else
                njac += 1; Jc = _full_jac(x, y, h, yHD, e, c, Hz, cr, p, rho, hexp, Hz_ad, Dv)    # first failure: linearise and re-solve at the same dtt
                jvalid = true; jage = 1; jfresh = true; eJ = e; xJ = x; yJ = y; hJ = h
            end
        end
        if stuck
            if dtt > R(1.0e-10) * dt
                dt_next = R(0.2) * dtt     # state and time unchanged; the next pass retries a 5x smaller step (the unstable H2/HD growth
                continue                   # modes of the three-body regime need lambda*dt < ~0.5: no fixed number of shrinks suffices)
            end
            okl || (dtt = rem)             # last resort (dtt < 1e-10 dt, no admissible step): hold the clamped state for the rest;
        end                                # an admissible step whose error estimate is still > tolerance is accepted
        # final safeguard (positivity / conservation: the only clamps)
        xn = clamp(isfinite(xn) ? xn : x, tiny, Hrem); yn = clamp(isfinite(yn) ? yn : y, zero(R), Hrem - xn)
        en = (isfinite(en) & (en > tiny)) ? en : e
        hdn = DD ? clamp(isfinite(hdn) ? hdn : yHD, zero(R), R(3)*Dt) : yHD
        ne_lag = xn + ne0
        hn = isfinite(hn) & (hn > tiny) ? hn : h
        h = hn
        x = xn; y = yn; e = en; yHD = hdn
        ttot = _advance_subcycle_time(ttot, dtt, dt)
        dt_next = dtt * min(R(4), max(R(0.5), R(0.9) * sqrt(f / max(rc, R(1.0e-6)))))
    end
    return e, x*mh, y*mh, (DD ? yHD*mh : HDI_m), ttot, iter, njac, nrs
end

