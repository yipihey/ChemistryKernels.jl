# subcycle_full.jl — the DEFAULT fast chemistry solver (`solve_chem_device!(...; solver = :subcycle)`).
#
# A sub-cycler with ONE scheme for every limit and ALL physics always on (no density gate):
#   * physics = the unified solver's RHS (unified.jl): selectable three-body H2 (k22 incl. H+H+H2), density-dependent k13
#     (LTE detailed-balance limit), k1r, Jeans-length H2/HD opacity (underflow-free `jeans_length`), CIE, helium CIE stages,
#     Compton, gamma_eff in the T inversion (`_temp_unified`), chemical heating/cooling of the H2 formation/dissociation
#     channels (H-, H2+, 3-body, HeH+) and 13.6 eV ionisation heating, all charged from the reaction rates.
#   * integrator = linearly-implicit (Rosenbrock-Euler / W-method) steps on the stiff, energy-coupled triple u = (HII, H2, e)
#     with a 3x3 Jacobian (analytic in the species, one finite difference in T for the rates and the cooling), so the stiff
#     H2 <-> 3H pair (three-body formation vs H-impact dissociation), the ionisation pair (collisional ionisation vs
#     three-body recombination = Saha) and the Compton coupling relax to their equilibria AUTOMATICALLY: there is no
#     equilibrium closure, no Saha closure and no implicit/explicit Compton switch.
#   * step control = relative change of (HII, H2 above a floor, e) per sub-step <= dtfrac, by re-solving the same linear
#     system with a smaller step (the Jacobian is reused); a non-positive trial state is just a too-large step.
#   * deuterium: (DI, HD) is a 2x2 linear system (D+ eliminated algebraically) solved backward-Euler: stiff D<->HD exchange
#     tends to its equilibrium; D + H- -> HD uses the network's mass-equivalent convention (the old factor 2 is gone).
# H nuclei are conserved exactly (HI is the remainder).  Pure, allocation-free, GPU-safe.

using StaticArrays: SVector, SMatrix, lu

export evolve_cell_default

const _FULL_JMAX = 4              # sub-steps a Jacobian is reused (Rosenbrock-W)
const _FULL_NTRY = 6              # step-size re-solves per sub-step (Jacobian reused)
const _FULL_TINY = 1.0e-20
const _DT_FD     = 0.02           # relative T step of the finite difference dF/dT (only a Jacobian: any value gives the same fixed point)

# rates with the deuterium switch carried in the TYPE (Val), so the NamedTuple type is concrete on the GPU (unified.jl's `p.deut` is a value)
@inline function _rates_full(T, yHI, nH2, Hz, cr, p, ::Val{DD}) where {DD}
    R = typeof(T)
    K0 = _build_rates_cr(T, yHI, Hz, cr; deuterium = DD)
    k22e = _k3b_eff(T, yHI, nH2, p.hd, R(p.fh) * p.d)
    k13d = k13_dense(T, R(p.fh) * p.d, K0.k13, k22e)
    return merge(K0, (; k22 = k22e, k13 = k13d, k1r = k1r_db(T, K0.k1)))
end

# ── right-hand side of the stiff triple and its analytic species Jacobian (rates, T and the algebraic closure frozen) ──
@inline function _full_fxyg(x, y, HD, T, K, c, Dv::Val{DD}) where {DD}
    R = typeof(x)
    ne = x + c.ne0; h = max(c.Hrem - x - y, R(_FULL_TINY))     # positivity guard (a finite-difference stencil can step past the H budget)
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
        DI = R(2) * max(c.Dt - HD / R(3), z)     # D nuclei conserved: DI/2 + HD/3 = Dt
        # D+ eliminated: D+ = (a DI + b HD)/cc
        aa = k1*ne + K.k50*x; bb = R(2)*K.k53*x/R(3); cc = k2*ne + K.k51*h + K.k52*y/R(2)
        DII = (aa*DI + bb*HD) / cc
        DNET = ne * (k1 * DI - k2 * DII) / R(2)
        R52 = K.k52 * DII * y / R(4);  dR52 = K.k52 * DII / R(4)          # d/dy
        R53 = K.k53 * x * HD / R(3);   dR53 = K.k53 * HD / R(3)           # d/dx
        R54 = K.k54 * DI * y / R(4);   dR54 = K.k54 * DI / R(4)           # d/dy
        R55 = K.k55 * HD * h / R(3);   dR55 = K.k55 * HD / R(3)           # d/dh
        R56 = K.k56 * DI * HM / R(2)
        Fhd = R(3)*(R52 + R54 + R56) - (K.k53*x + K.k55*h)*HD
        dDII = (-R(2)/R(3)*aa + bb) / cc
        dFhddHD = R(3)*(K.k52*y/R(4)*dDII - R(2)/R(3)*(K.k54*y/R(4) + K.k56*HM/R(2))) - (K.k53*x + K.k55*h)
        dFydHD = R(2)*(-K.k52*y/R(4)*dDII + K.k53*x/R(3) + R(2)/R(3)*K.k54*y/R(4) + K.k55*h/R(3))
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
    edot = cooling_edot(h, x, nHeI, ne, z, z, T, c.zt; nH = c.nHp, metals = nothing, cool_tables = nothing,
                        nHeII = c.nHeII, nHeIII = c.nHeIII)
    edot += highdens_edot_direct(c.hd, c.rho, T, h, x, nHeI, ne, y/R(2), nHD, ntot, c.zt)
    EI = R(E_H_ION)
    edot += -Q + EI*k1r*ne*ne*x
    # no cooling at the temperature floor (nothing left to radiate; keeps cold-vacuum cells from taking thousands of sub-steps)
    edot = ifelse((T <= R(1.01) * R(MIN_TEMPERATURE)) & (edot < z), z, edot)
    dGdx = -dQdx + EI*(k1r*(ne*ne + R(2)*ne*x) - k1*(h - ne))
    dGdy = -dQdy + EI*k1*ne
    return (; Fx, Fy, Fhd, G = edot, dFxdx, dFxdy, dFydx, dFydy, dFhddHD, dFydHD, dGdx, dGdy)
end

# ── the sub-cycler ─────────────────────────────────────────────────────────────────────────────────────────────────────────
"""
    evolve_cell_default(rho, e, HII_m, H2I_m, HDI_m, dt, z; hubble, Om, OL, fh, deuterium, hubble_expansion,
                        adot_over_a, highdens = HighDensity(), itcap, dtfrac) -> (e, HII_m, H2I_m, HDI_m, consumed)

Primordial gas (H, He, D), all physics always on, one linearly-implicit scheme in every limit (see the file header).
Same contract as `evolve_cell`.  `dtfrac` = largest relative change of HII, H2 (above 1e-4 of the H nuclei) and e per sub-step.
"""
@inline function evolve_cell_default(rho, e, HII_m, H2I_m, HDI_m, dt, z;
                                     hubble = 71.0, Om = 0.27, OL = 0.73, fh = FH_DEFAULT,
                                     deuterium::Bool = false, hubble_expansion::Bool = false,
                                     adot_over_a = NaN, highdens::HighDensity = _HD_DEFAULT,
                                     itcap::Int = _SUB_ITMAX, dtfrac::Real = 0.1)
    R = typeof(e); mh = R(MH); tiny = R(_FULL_TINY)
    rho = ifelse(rho > R(1.0e-35), rho, R(1.0e-35))
    e   = ifelse(e > tiny, e, tiny)
    HII_m = ifelse(HII_m > zero(R), HII_m, zero(R)); H2I_m = ifelse(H2I_m > zero(R), H2I_m, zero(R))
    deuterium && (HDI_m = ifelse(HDI_m > zero(R), HDI_m, zero(R)))
    return _full_core(rho, e, HII_m, H2I_m, HDI_m, dt, z, hubble, Om, OL, fh, Val(deuterium), hubble_expansion,
                      adot_over_a, highdens, itcap, dtfrac)
end

# right-hand side as a function of the stiff state u = (x, y, e, HD) with T, the rates and the algebraic closure re-evaluated at u
# (He stages, Hrem, ne0 frozen at the sub-step start): the function the forward-mode AD Jacobian differentiates
@inline function _full_F(u::SVector{4,R}, c, Hz, cr, p, rho, hexp, Hz_ad, Dv::Val{DD}) where {R,DD}
    x = u[1]; y = u[2]; e = u[3]; hd = u[4]
    h = max(c.Hrem - x - y, R(_FULL_TINY))
    T = _temp_unified(rho, e, c.nHe + h + x + (x + c.ne0), y / R(2))
    K = _rates_full(T, h, y / R(2), Hz, cr, p, Dv)
    r = _full_fxyg(x, y, hd, T, K, c, Dv)
    Fe = r.G / rho + R(E_H2_BIND) * r.Fy / (R(2) * rho)
    hexp && (Fe -= R(2) * Hz_ad * e)
    return SVector{4,R}(r.Fx, r.Fy, Fe, DD ? r.Fhd : zero(R))
end

# unscaled 4x4 Jacobian of (F_x, F_y, F_e, F_HD) w.r.t. (x, y, e, HD): CENTRAL finite differences of the same RHS (`_full_F`: T, rates and
# closure re-evaluated), relative step cbrt(eps(R)) (AGENTS.md rule).  Forward-mode AD gives the same J but needs ~255 registers and
# local memory on the GPU (the unified solver's problem); a one-sided or 2 % step leaves an O(10 %) error in the stiff eigen-direction,
# i.e. a wrong slow-manifold drift in the LTE regime (verified), which the central difference does not.
@inline function _full_jac(x, y, yHD, e, sx, sy, sd, c, Hz, cr, p, rho, hexp, Hz_ad, Dv::Val{DD}) where {DD}
    R = typeof(x)
    a = cbrt(eps(R))
    tn = R(_FULL_TINY)
    hx = a * max(x, tn); hy = a * max(y, tn); he = a * e; hd = a * max(yHD, tn)      # relative to the variable itself: x +- h stays >= 0
    F(u1, u2, u3, u4) = _full_F(SVector{4,R}(u1, u2, u3, u4), c, Hz, cr, p, rho, hexp, Hz_ad, Dv)
    cx = (F(x + hx, y, e, yHD) - F(x - hx, y, e, yHD)) / (R(2) * hx)
    cy = (F(x, y + hy, e, yHD) - F(x, y - hy, e, yHD)) / (R(2) * hy)
    ce = (F(x, y, e + he, yHD) - F(x, y, e - he, yHD)) / (R(2) * he)
    if DD
        cd = (F(x, y, e, yHD + hd) - F(x, y, e, yHD - hd)) / (R(2) * hd)
        return SMatrix{4,4,R}(cx[1], cx[2], cx[3], cx[4], cy[1], cy[2], cy[3], cy[4], ce[1], ce[2], ce[3], ce[4], cd[1], cd[2], cd[3], cd[4])
    end
    return SMatrix{4,4,R}(cx[1], cx[2], cx[3], zero(R), cy[1], cy[2], cy[3], zero(R), ce[1], ce[2], ce[3], zero(R),
                          zero(R), zero(R), zero(R), -one(R))
end

@inline function _full_core(rho, e, HII_m, H2I_m, HDI_m, dt, z, hubble, Om, OL, fh, Dv::Val{DD}, hexp,
                            adot_over_a, hd, itcap, dtfrac) where {DD}
    R = typeof(e); mh = R(MH); tiny = R(_FULL_TINY); f = R(dtfrac)
    d = rho / mh
    nHp = R(fh) * d; nHe = (one(R) - R(fh)) * d / R(4)
    z0 = R(z); Hz0 = hubble_z_of(z0; hubble = hubble, Om = Om, OL = OL)
    Hz_ad = isnan(adot_over_a) ? Hz0 : R(adot_over_a)
    evolve_z = !isnan(adot_over_a)
    p = (; deut = DD, hd, fh = R(fh), d)
    x = HII_m / mh; y = H2I_m / mh; yHD = DD ? HDI_m / mh : zero(R)
    x = ifelse(x > tiny, x, tiny)
    yHI0 = max((nHp*mh - HII_m - H2I_m - (DD ? HDI_m / R(3) : zero(R))) / mh, tiny)
    Dt = DD ? (R(DTOH_SEED) * yHI0 / R(2) + yHD / R(3)) : zero(R)     # D nuclei (DI/2 + HD/3); D+ is algebraic
    ne_lag = x
    ttot = zero(R); iter = 0
    dt_next = R(dt)
    one_ = one(R)
    Jc = zero(SMatrix{4,4,R}); jage = 0; jvalid = false; jfresh = false
    while ttot < dt && iter < itcap
        iter += 1
        rem = dt - ttot
        if evolve_z
            zt = (one_ + z0) * exp(-Hz_ad * ttot) - one_
            Tc = comp2_cmb(zt); Hz = hubble_z_of(zt; hubble = hubble, Om = Om, OL = OL); cr = cmb_rates(Tc)
        else
            zt = z0; Hz = Hz0; cr = cmb_rates(comp2_cmb(z0))
        end
        # algebraic closure at the start of the sub-step (H-, H2+, He stages from the previous n_e; lagged one sub-step)
        Hrem0 = max(nHp - yHD/R(3), tiny)
        hcur = max(Hrem0 - x - y, tiny)
        T = _temp_unified(rho, e, nHe + hcur + x + ne_lag, y / R(2))
        K = _rates_full(T, hcur, y / R(2), Hz, cr, p, Dv)
        nHeI, nHeII, nHeIII = helium_equilibrium(K.she1, K.she2, K.k3, K.k4, K.k5, K.k6, ne_lag, nHe)
        HM, H2II = _molecular_intermediates(hcur, x, ne_lag, y, K)
        Hrem = max(nHp - yHD/R(3) - HM - H2II, tiny)
        h = max(Hrem - x - y, tiny)
        e1K = R(KBOLTZ) * R(MIN_TEMPERATURE) * (R(1.5) * (nHe + h + x + ne_lag) + R(1.25) * y) / rho   # energy at the 1 K floor: below it e is not resolved
        ne0 = nHeII + R(2)*nHeIII - HM + H2II/R(2)
        c = (; Hrem, ne0, nHeI, nHeII, nHeIII, nHp, nHe, hd, rho, zt, Dt)
        # RHS (every sub-step) and Jacobian (W-method: re-evaluated every _FULL_JMAX sub-steps or after a re-solve, otherwise reused)
        r0 = _full_fxyg(x, y, yHD, T, K, c, Dv)
        rho_i = one_ / rho
        eb2 = R(E_H2_BIND) * rho_i / R(2)
        Fe = r0.G * rho_i + eb2 * r0.Fy
        hexp && (Fe -= R(2) * Hz_ad * e)
        sx = max(x, R(1.0e-12)*Hrem); sy = max(y, R(1.0e-4)*Hrem)
        sd = max(yHD, R(1.0e-4) * R(3) * Dt + tiny)
        # the Jacobian is only formed when the step it would serve is not already accurate without it (a step whose relative change
        # is <= dtfrac as an explicit Euler step needs no linearisation; a stiff one fails that test and gets the AD Jacobian)
        if jvalid & (jage >= _FULL_JMAX)
            Jc = _full_jac(x, y, yHD, e, sx, sy, sd, c, Hz, cr, p, rho, hexp, Hz_ad, Dv)
            jage = 0
        end
        jage += 1
        jfresh = jvalid & (jage == 1)
        Fd = DD ? r0.Fhd : zero(R)
        se = e
        Fv = SVector{4,R}(r0.Fx / sx, r0.Fy / sy, Fe / se, Fd / sd)
        sv = SVector{4,R}(sx, sy, se, sd)
        dtt = min(rem, dt_next)
        xn = x; yn = y; en = e; hdn = yHD
        rc = zero(R)
        for itry in 1:_FULL_NTRY
            Js = _scale_jac(Jc, sv)
            W = _ident(Val(4), R) - dtt * Js
            du = _lusolve(lu(W; check = false), dtt * Fv)
            xn = x + du[1]*sx; yn = y + du[2]*sy; en = e + du[3]*se; hdn = DD ? yHD + du[4]*sd : yHD
            ok = isfinite(xn) & isfinite(yn) & isfinite(en) & isfinite(hdn) & (xn >= zero(R)) & (yn >= zero(R)) & (en > zero(R)) &
                 (hdn >= zero(R)) & (hdn <= R(3)*Dt*R(1.0000001)) & (xn + yn <= Hrem)
            rc = ok ? max(abs(du[1]), abs(du[2]), abs(du[3]) * (e / max(e, e1K)), DD ? abs(du[4]) : zero(R)) : R(1.0e30)
            (ok & (rc <= f)) && break
            if itry == _FULL_NTRY
                ok || (dtt = rem)          # no admissible Newton step even at the smallest dtt: hold the (clamped) state for the rest of the step
                break
            end
            if jfresh
                dtt = dtt * (ok ? max(R(0.1), R(0.8) * f / rc) : R(0.2))
            else
                Jc = _full_jac(x, y, yHD, e, sx, sy, sd, c, Hz, cr, p, rho, hexp, Hz_ad, Dv)    # first failure: linearise and re-solve at the same dtt
                jvalid = true; jage = 1; jfresh = true
            end
        end
        # final safeguard (positivity / conservation: the only clamps)
        xn = clamp(isfinite(xn) ? xn : x, tiny, Hrem); yn = clamp(isfinite(yn) ? yn : y, zero(R), Hrem - xn)
        en = (isfinite(en) & (en > tiny)) ? en : e
        hdn = DD ? clamp(isfinite(hdn) ? hdn : yHD, zero(R), R(3)*Dt) : yHD
        ne_lag = xn + ne0
        x = xn; y = yn; e = en; yHD = hdn
        ttot = _advance_subcycle_time(ttot, dtt, dt)
        dt_next = dtt * min(R(4), max(R(0.5), R(0.9) * f / max(rc, R(1.0e-6))))
    end
    return e, x*mh, y*mh, (DD ? yHD*mh : HDI_m), ttot, iter
end

