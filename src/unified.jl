# unified.jl — ONE gate-free chemistry+cooling integrator for primordial gas (H, He, D),
# valid from n_H ~ 1e-4 to 1e16 cm^-3.  `evolve_cell_unified` is a drop-in for `evolve_cell`
# (same arguments/return) for primordial gas (no dust, no metals).
#
# DESIGN (see docs/unified.md and Vespa docs/zoomlpt/reports/chem_unified.md)
#  * ONE right-hand side F(y) with every physics term always on: three-body H2 (k22 effective incl.
#    H+H+H2), density-dependent k13 with its LTE detailed-balance limit, three-body recombination k1r,
#    H2/HD line cooling with Jeans-length escape probability, CIE, helium CIE/Saha stages, Compton,
#    energy-exact H2 binding / ionisation heating charged from the reaction rates, gamma_eff(T) in the
#    temperature inversion (no x_H2 threshold).  There is no `dense`, `highdens`, `planck`, Saha-closure
#    or stiff-pair branch: LTE / Saha / H2 equilibrium are limits the implicit solve reproduces.
#  * State y = (HI, HII, H2, [DI, HD], e, zeta=ln(1+z)); H-, H2+, D+, He stages, n_e are algebraic closures
#    of y (n_e solved from charge neutrality, root-finder + one implicit-function Newton step so the
#    closure is differentiated exactly).
#  * Integrator: adaptive L-stable 2-stage Rosenbrock-W (ROS2, gamma = 1+1/sqrt2) with an embedded error
#    estimate and a forward-mode AD Jacobian (ForwardDiff).  Conservation of H, D nuclei is a LINEAR
#    invariant of the stoichiometric RHS and is therefore preserved by the method to round-off (no clamps);
#    positivity is enforced by step REJECTION (a non-positive trial state is just an over-large step).
# Remaining non-smooth operations (all continuous, documented in docs/unified.md): temperature floor
# T >= 1 K, the CIE T<=7000 K fit-validity cap, the log(0) guard in k13_dense, Taylor series for
# (1-e^-x)/x at x<1e-4, the step-size controller limits, the itcap watchdog, input domain guard.

using StaticArrays: SVector, SMatrix
using ForwardDiff

export evolve_cell_unified

const _HD_DEFAULT = HighDensity()
const _UF_TINY    = 1.0e-20     # input domain guard only (rho, e, HI >= tiny)

@inline _val(x::Real) = x
@inline _val(x::ForwardDiff.Dual) = ForwardDiff.value(x)

# ── temperature: exact inversion of e = k T (1.5 n + Gamma_H2^-1(T) n_H2)/rho, H2 vibration always on ──
@inline function _cv_h2(T)
    R = typeof(T); x = R(6100) / T
    return R(2.5) + x * x * exp(-x) / (-expm1(-x))^2
end
@inline function _temp_unified(rho, e, n_no_h2, nH2)
    R = typeof(e); kB = R(KBOLTZ)
    T = rho * e / (kB * (R(1.5) * n_no_h2 + R(2.5) * nH2))
    T = max(T, R(MIN_TEMPERATURE))
    for _ in 1:10
        T = rho * e / (kB * (R(1.5) * n_no_h2 + _cv_h2(T) * nH2))
        T = max(T, R(MIN_TEMPERATURE))
    end
    return T
end

# k_HHH (1 + ratio n_H2/n_HI) with a smooth denominator n_HI + delta (delta = 1e-12 n_H) instead of max(n_HI, 1e-30):
# the product k22e*n_HI^3 is finite as n_HI -> 0, but its n_HI-derivative must stay finite in Float32 too.
@inline function _k3b_eff(T, nHI, nH2, hd, nHtot)
    R = typeof(T)
    return k3b_hhh(T, hd.tb) * (one(R) + R(hd.ratio) * nH2 / (nHI + R(1.0e-12) * nHtot))
end

@inline function _rates_u(T, yHI, nH2, Hz, cr, p)
    R = typeof(T)
    K0 = _build_rates_cr(T, yHI, Hz, cr; deuterium = p.deut)
    k22e = _k3b_eff(T, yHI, nH2, p.hd, R(p.fh) * p.d)
    k13d = k13_dense(T, R(p.fh) * p.d, K0.k13, k22e)
    return merge(K0, (; k22 = k22e, k13 = k13d, k1r = k1r_db(T, K0.k1)))
end

# charge-neutrality map Phi(ne): electrons supplied by H+, He stages, H2+ minus H-
@inline function _phi_ne(ne, yHI, yHII, yH2I, K, nHe)
    R = typeof(ne)
    _, nHeII, nHeIII = helium_equilibrium(K.she1, K.she2, K.k3, K.k4, K.k5, K.k6, ne, nHe)
    HM, H2II = _molecular_intermediates(yHI, yHII, ne, yH2I, K)
    return yHII + nHeII + R(2) * nHeIII - HM + H2II / R(2), HM, H2II, nHeII, nHeIII
end

# n_e from charge neutrality.  g(ne) = ne - Phi(ne) is increasing (Phi decreases with ne), so a bracketed Newton
# iteration (12 fixed steps; Newton step if it stays inside the bracket, else bisection in ln ne) converges
# unconditionally; Phi' comes from a 1-partial Dual.  The iteration runs on plain values; one final
# implicit-function Newton step in the caller's (Dual) arithmetic makes the derivative exact and polishes the value.
@inline function _ne_closure(Kfull, yHI, yHII, yH2I, nHe)
    R = typeof(yHII)
    # only the fields the closure uses (map over the full ~35-field NamedTuple exceeds inference's tuple limit)
    K = (; she1 = Kfull.she1, she2 = Kfull.she2, k3 = Kfull.k3, k4 = Kfull.k4, k5 = Kfull.k5, k6 = Kfull.k6,
         k7 = Kfull.k7, k8 = Kfull.k8, k9 = Kfull.k9, k10 = Kfull.k10, k11 = Kfull.k11, k14 = Kfull.k14,
         k15 = Kfull.k15, k16 = Kfull.k16, k17 = Kfull.k17, k18 = Kfull.k18, k19 = Kfull.k19,
         k27 = Kfull.k27, k28 = Kfull.k28)
    Kv = map(_val, K); a = _val(yHI); b = _val(yHII); c = _val(yH2I); nh = _val(nHe)
    Rv = typeof(a); tinyne = Rv(1.0e-30)
    D1(x) = ForwardDiff.Dual{:ne}(x, zero(x))
    Dk = map(D1, Kv); da = D1(a); db = D1(b); dc = D1(c); dnh = D1(nh)
    lo = tinyne; hi = b + Rv(2) * nh + a + c + tinyne          # g(lo) < 0 < g(hi)
    ne = max(b, tinyne)
    gp = one(Rv)
    for _ in 1:12
        ph = _phi_ne(ForwardDiff.Dual{:ne}(ne, one(Rv)), da, db, dc, Dk, dnh)[1]
        g = ne - ForwardDiff.value(ph); gp = one(Rv) - ForwardDiff.partials(ph)[1]
        g > zero(Rv) ? (hi = ne) : (lo = ne)
        nn = ne - g / gp
        ne = (nn > lo) & (nn < hi) ? nn : sqrt(lo * hi)
    end
    ph = _phi_ne(ForwardDiff.Dual{:ne}(ne, one(Rv)), da, db, dc, Dk, dnh)[1]
    gp = one(Rv) - ForwardDiff.partials(ph)[1]
    nec = R(ne)
    gd  = nec - _phi_ne(nec, yHI, yHII, yH2I, K, nHe)[1]
    nee = nec - gd / gp
    _, HM, H2II, nHeII, nHeIII = _phi_ne(nee, yHI, yHII, yH2I, K, nHe)
    return (; ne = nee, HM, H2II, nHeII, nHeIII)
end

# T / rates / closure of a state (two fixed passes resolve the T <-> n_e circularity)
@inline function _closure_u(Y::SVector{N,R}, p) where {N,R}
    yHI = Y[1]; yHII = Y[2]; yH2I = Y[3]; e = Y[N-1]; ζ = Y[N]
    zt = expm1(ζ); Tc = comp2_cmb(zt); c1 = comp1_cmb(zt)
    Hz = hubble_z_of(zt; hubble = p.hubble, Om = p.Om, OL = p.OL)
    cr = cmb_rates(Tc)
    nHe = R(p.nHe)
    TA = _temp_unified(p.rho, e, nHe + yHI + R(2) * yHII, yH2I / R(2))
    KA = _rates_u(TA, yHI, yH2I / R(2), Hz, cr, p)
    A  = _ne_closure(KA, yHI, yHII, yH2I, nHe)
    T  = _temp_unified(p.rho, e, nHe + yHI + yHII + A.HM + A.ne, (yH2I + A.H2II) / R(2))
    K  = _rates_u(T, yHI, yH2I / R(2), Hz, cr, p)
    cl = _ne_closure(K, yHI, yHII, yH2I, nHe)
    return (; T, K, cl, zt, Tc, c1, Hz, nHe)
end

# ── the right-hand side dy/dt [per second] ───────────────────────────────────
@inline function _rhs_u(Y::SVector{N,R}, p) where {N,R}
    deut = N == 7
    yHI = Y[1]; yHII = Y[2]; yH2I = Y[3]; e = Y[N-1]
    yDI = deut ? Y[4] : zero(R); yHD = deut ? Y[5] : zero(R)
    c = _closure_u(Y, p)
    K = c.K; T = c.T; zt = c.zt; nHe = c.nHe
    ne = c.cl.ne; HM = c.cl.HM; H2II = c.cl.H2II; nHeII = c.cl.nHeII; nHeIII = c.cl.nHeIII
    nHeI = nHe - nHeII - nHeIII
    nH2II = H2II / R(2)
    rho = p.rho; d = p.d
    k1=K.k1; k2=K.k2; k7=K.k7; k8=K.k8; k9=K.k9; k10=K.k10; k11=K.k11; k12=K.k12; k13=K.k13
    k14=K.k14; k15=K.k15; k16=K.k16; k17=K.k17; k18=K.k18; k19=K.k19; k22=K.k22
    k28=K.k28; k57=K.k57; k58=K.k58; kb=K.k_beta1s; k1r=K.k1r
    nHeH = equilibrium_HeH(nHeI, yHII, ne, yHI, K.kHeH_ra, K.kHeH_H, K.kHeH_e, K.gamma_HeH)
    rHeH = K.kHeH_H * nHeH * yHI                       # He + H+ -> HeH+; HeH+ + H -> He + H2+ (-> H2)
    # deuterium reaction rates [cm^-3 s^-1] (zero without D) and their H-nucleus flows
    R50 = zero(R); R51 = zero(R); R52 = zero(R); R53 = zero(R); R54 = zero(R); R55 = zero(R); R56 = zero(R)
    DII = zero(R)
    if deut
        DII = equilibrium_DII(yDI, ne, yHI, yHII, yH2I, yHD, k1, k2, K.k50, K.k51, K.k52, K.k53)
        R50 = K.k50 * yHII * yDI / R(2);      R51 = K.k51 * DII * yHI / R(2)
        R52 = K.k52 * DII * yH2I / R(4);      R53 = K.k53 * yHII * yHD / R(3)
        R54 = K.k54 * yDI * yH2I / R(4);      R55 = K.k55 * yHD * yHI / R(3)
        R56 = K.k56 * yDI * HM / R(2)
    end
    scHI = k2*yHII*ne + k13*yHI*yH2I + k11*yHII*yH2I/R(2) + k12*ne*yH2I + k14*HM*ne + k15*HM*yHI +
           R(2)*k16*HM*yHII + k18*H2II*ne + k19*H2II*HM/R(2) + k28*nH2II + k1r*ne*ne*yHII
    acHI = k1*ne + K.k7*ne + k8*HM + k9*yHII + k10*H2II/R(2) + R(2)*k22*yHI*yHI + k57*yHI + k58*nHeI + kb
    dHI  = scHI - acHI*yHI - rHeH + R50 - R51 + R54 - R55 - R56
    scHII = k1*yHI*ne + k10*H2II*yHI/R(2) + k57*yHI*yHI + k58*yHI*nHeI + kb*yHI + k28*nH2II
    acHII = k2*ne + k9*yHI + k11*yH2I/R(2) + k16*HM + k17*HM + k1r*ne*ne
    dHII = scHII - acHII*yHII - rHeH - R50 + R51 + R52 - R53
    scH2 = R(2)*(k8*HM*yHI + k10*H2II*yHI/R(2) + k19*H2II*HM/R(2) + rHeH + ((k22*yHI)*yHI)*yHI)
    acH2 = k13*yHI + k11*yHII + k12*ne
    dH2  = scH2 - acH2*yH2I - R(2)*R52 + R(2)*R53 - R(2)*R54 + R(2)*R55
    # energy: radiative (optically thin cooling without H2/HD lines + escape-weighted lines + CIE),
    # Hubble, and chemical heating charged from the reaction rates
    nHD = yHD / R(3)
    ntot = nHe + yHI + yHII + ne + yH2I/R(2) + HM + nH2II
    edot = cooling_edot(yHI, yHII, nHeI, ne, zero(R), zero(R), T, zt; nH = R(p.fh)*d, metals = nothing,
                        cool_tables = nothing, nHeII = nHeII, nHeIII = nHeIII)
    edot += highdens_edot_direct(p.hd, rho, T, yHI, yHII, nHeI, ne, yH2I/R(2), nHD, ntot, zt)
    fcr   = R(p.fh)*d / (R(p.fh)*d + R(1.0e8))
    fform = k8*HM*yHI;  gform = k10*nH2II*yHI;  tform = ((k22*yHI)*yHI)*yHI
    xfer  = k11*yHII*(yH2I/R(2));  oform = k19*nH2II*HM
    eV = R(_ERG_PER_EV)
    edot += R(E_H2_BIND) * (dH2 / R(2)) -
            eV * ((R(4.48) - fcr*R(3.53))*fform + (R(4.48) - fcr*R(1.83))*(gform + rHeH) +
                  (one(R) - fcr)*R(4.48)*tform + R(4.48)*oform - R(2.65)*xfer) +
            R(E_H_ION) * k1r * ne * ne * yHII
    p.hexp && (edot -= R(2) * R(p.Hz_ad) * e * rho)
    de = edot / rho
    dζ = p.evolve_z ? -R(p.Hz_ad) : zero(R)
    if deut
        dDI = K.k2*DII*ne + K.k51*DII*yHI + R(2)*K.k55*yHD*yHI/R(3) -
              (k1*ne + K.k50*yHII + K.k54*yH2I/R(2) + K.k56*HM)*yDI
        dHD = R(3)*(R52 + R54 + R56) - (K.k53*yHII + K.k55*yHI)*yHD
        return SVector{7,R}(dHI, dHII, dH2, dDI, dHD, de, dζ)
    end
    return SVector{5,R}(dHI, dHII, dH2, de, dζ)
end

# per-variable scale |y_i| (floored at atol); the last (zeta) component is O(1).  A function, not a closure over the
# loop variable Y: a closure over a reassigned variable is boxed and does not compile for the GPU.
@inline _scales(Y::SVector{N,R}, atolv) where {N,R} =
    SVector{N,R}(ntuple(i -> i == N ? one(R) : max(abs(Y[i]), atolv[i]), Val(N)))

@inline _jac_u(Y::SVector{N,R}, p) where {N,R} = ForwardDiff.jacobian(y -> _rhs_u(y, p), Y)

@inline function _scale_jac(J::SMatrix{N,N,R}, s::SVector{N,R}) where {N,R}
    SMatrix{N,N,R}(ntuple(idx -> (i = (idx-1) % N + 1; j = (idx-1) ÷ N + 1; J[i,j]*s[j]/s[i]), Val(N*N)))
end
@inline _ident(::Val{N}, ::Type{R}) where {N,R} =
    SMatrix{N,N,R}(ntuple(idx -> ((idx-1) % N == (idx-1) ÷ N) ? one(R) : zero(R), Val(N*N)))
@inline _allpos(Y::SVector{N,R}) where {N,R} =
    all(ntuple(i -> (Y[i] > zero(R)) & isfinite(Y[i]), Val(N-1))) & isfinite(Y[N])

"""
    evolve_cell_unified(rho, e, HII_m, H2I_m, HDI_m, dt, z; hubble, Om, OL, fh, deuterium,
                        hubble_expansion, adot_over_a, highdens = HighDensity(), itcap = 2000,
                        rtol = 1e-3, diagnostics = Val(false)) -> (e, HII_m, H2I_m, HDI_m, consumed)

Primordial gas, all physics always on (see file header).  Same contract as `evolve_cell`.
`rtol` is the only accuracy knob.  `highdens` selects rate/opacity PARAMETRISATIONS (never regimes);
its opacity must be `:ra04` or `:jeans`.
"""
@inline function evolve_cell_unified(rho, e, HII_m, H2I_m, HDI_m, dt, z;
                                     hubble = 71.0, Om = 0.27, OL = 0.73, fh = FH_DEFAULT,
                                     deuterium::Bool = false, hubble_expansion::Bool = false,
                                     adot_over_a = NaN, highdens::HighDensity = _HD_DEFAULT,
                                     itcap::Int = 2000, rtol::Real = 1.0e-3,
                                     diagnostics::Val{D} = Val(false),
                                     trace::Val{TR} = Val(false)) where {D,TR}
    R = typeof(e); mh = R(MH); tiny = R(_UF_TINY)
    rho = ifelse(rho > R(1.0e-35), rho, R(1.0e-35))        # input domain guard (NaN-safe)
    e   = ifelse(e > tiny, e, tiny)
    HII_m = ifelse(HII_m > zero(R), HII_m, zero(R)); H2I_m = ifelse(H2I_m > zero(R), H2I_m, zero(R))
    deuterium && (HDI_m = ifelse(HDI_m > zero(R), HDI_m, zero(R)))
    d = rho / mh
    evolve_z = !isnan(adot_over_a)
    z0 = R(z)
    Hz_ad = evolve_z ? R(adot_over_a) : hubble_z_of(z0; hubble = hubble, Om = Om, OL = OL)
    p = (; rho, d, fh = R(fh), nHe = (one(R) - R(fh)) * d / R(4), deut = deuterium, hd = highdens,
           hubble = R(hubble), Om = R(Om), OL = R(OL), hexp = hubble_expansion, evolve_z,
           Hz_ad)
    # input domain guard: strictly positive species (a Float32 mass density ~ 1e-39 g/cm^3 flushes to 0)
    yHII = HII_m / mh; yH2I = H2I_m / mh; yHD = deuterium ? HDI_m / mh : zero(R)
    yHII = ifelse(yHII > tiny, yHII, tiny); yH2I = ifelse(yH2I > tiny, yH2I, tiny)
    deuterium && (yHD = ifelse(yHD > tiny, yHD, tiny))
    yHI  = (R(fh) * rho - HII_m - H2I_m - (deuterium ? HDI_m / R(3) : zero(R))) / mh
    yHI  = ifelse(yHI > tiny, yHI, tiny)                   # input domain guard
    ζ0 = log1p(z0)
    # absolute tolerances (error weights) relative to the density scale
    if deuterium
        Y0 = SVector{7,R}(yHI, yHII, yH2I, R(DTOH_SEED) * yHI, yHD, e, ζ0)
        at = SVector{7,R}(1e-12*d, 1e-12*d, 1e-12*d, 1e-15*d, 1e-15*d, 1e-10*e, 1)
    else
        Y0 = SVector{5,R}(yHI, yHII, yH2I, e, ζ0)
        at = SVector{5,R}(1e-12*d, 1e-12*d, 1e-12*d, 1e-10*e, 1)
    end
    return _unified_core(Y0, at, p, R(dt), R(rtol), itcap, HDI_m, mh, Val(D), Val(TR))
end

# type-stable integration loop (function barrier: N is a type parameter)
@inline function _unified_core(Y::SVector{N,R}, atolv, p, dt, rtol, itcap, HDI_m, mh, ::Val{D}, ::Val{TR}) where {N,R,D,TR}
    deuterium = N == 7
    γ = one(R) + one(R) / sqrt(R(2)); rt = rtol
    ttot = zero(R); h = dt; iter = 0; nrej = 0
    while ttot < dt && iter < itcap
        iter += 1
        h = min(h, dt - ttot)
        F0 = _rhs_u(Y, p); J = _jac_u(Y, p)
        s  = _scales(Y, atolv)
        Js = _scale_jac(J, s)
        W  = _ident(Val(N), R) - (γ * h) * Js
        k1h = W \ (h .* F0 ./ s); k1 = s .* k1h
        y1 = Y + k1
        ok = _allpos(y1)
        ynew = Y; err = zero(Y)
        if ok
            F1 = _rhs_u(y1, p)
            k2h = W \ (h .* F1 ./ s - R(2) .* k1h); k2 = s .* k2h
            ynew = Y + R(1.5) .* k1 + R(0.5) .* k2
            err  = R(0.5) .* (k1 + k2)
            ok = _allpos(ynew)
        end
        en = R(Inf)
        if ok
            acc = zero(R); worst = zero(R); iw = 0
            for i in 1:(N-1)
                # round-off-aware weight: solving W k = r has relative error ~ eps * cond(W) ~ eps (1 + gamma h |J_i|_1);
                # capped at 10 rtol so that a noise-dominated estimate can never make the test vacuous
                rown = zero(R)
                for j in 1:N; rown += abs(Js[i, j]); end
                sc = atolv[i] + (rt + min(R(8) * eps(R) * (one(R) + γ * h * rown), R(10) * rt)) * max(abs(Y[i]), abs(ynew[i]))
                acc += (err[i] / sc)^2
                if (err[i] / sc)^2 > worst; worst = (err[i] / sc)^2; iw = i; end
            end
            en = sqrt(acc / R(N - 1))
            TR && println("   worst comp ", iw, " frac ", worst / acc)
        end
        TR && println("step ", iter, " h/dt=", h / R(dt), " en=", en, " ok=", ok, " y=", Y)
        if isfinite(en) && en <= one(R)
            Y = ynew; ttot += h
            fac = en > zero(R) ? R(0.9) * en^R(-0.5) : R(5)
        else
            nrej += 1; fac = R(0.25)
        end
        h = h * clamp(fac, R(0.2), R(5))
    end
    HDo = deuterium ? Y[5] * mh : HDI_m
    if D
        return (; e = Y[N-1], HII_m = Y[2]*mh, H2I_m = Y[3]*mh, HDI_m = HDo, consumed = ttot,
                iterations = iter, rejected = nrej, HI = Y[1], DI = deuterium ? Y[4] : zero(R))
    end
    return Y[N-1], Y[2] * mh, Y[3] * mh, HDo, ttot
end
