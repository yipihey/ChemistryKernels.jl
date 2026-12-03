# Deuterium reaction rates k50–k56 (precision-generic, table-free).
# Formulas from the primary sources cited per rate below (the deuterium
# extension of the Abel/Anninos et al. 1997 network).
# Units = CGS (units=1.0 convention — divide by units is a no-op here).
# Every literal is wrapped in R(...) = typeof(T)(...) so the function
# compiles to the correct precision on any floating-point type T.

export k50, k50_grid
export k51, k51_grid
export k52, k52_grid
export k53, k53_grid
export k54, k54_grid
export k55, k55_grid
export k56, k56_grid

# ── k50  HII + DI --> HI + DII  (Savin 2002) ────────────────────────────────
@inline function k50(T::Real)
    R = typeof(T)
    T > zero(R) || return zero(R)
    if T <= R(2.0e5)
        # The difference fit becomes slightly negative below its useful range.
        # A rate coefficient cannot be negative; exact zero also matches the
        # table path's existing representation of non-positive nodes.
        val = R(2.0e-10) * T^R(0.402) * exp(-R(3.71e1)/T) -
              R(3.31e-17) * T^R(1.48)
        return max(zero(R), val)
    else
        return R(2.5e-8) * (T / R(2.0e5))^R(0.402)
    end
end
@scalarkernel k50

# ── k51  HI + DII --> HII + DI  (Savin 2002) ────────────────────────────────
@inline function k51(T::Real)
    R = typeof(T)
    return R(2.06e-10) * T^R(0.396) * exp(-R(3.30e1)/T) +
           R(2.03e-9)  * T^R(-0.332)
end
@scalarkernel k51

# ── k52  H2I + DII --> HDI + HII  (Galli & Palla 2002 / Gerlich 1982) ───────
@inline function k52(T::Real)
    R  = typeof(T)
    l  = log10(T)
    if T <= R(1.0e4)
        return R(1.0e-9) * (R(0.417) + R(0.846)*l - R(0.137)*l^2)
    else
        return R(1.609e-9)
    end
end
@scalarkernel k52

# ── k53  HDI + HII --> H2I + DII  (Galli & Palla 2002 / Gerlich 1982) ───────
@inline function k53(T::Real)
    R = typeof(T)
    return R(1.1e-9) * exp(-R(4.88e2)/T)
end
@scalarkernel k53

# ── k54  H2I + DI --> HDI + HI  (Clark et al 2011 / Mielke et al 2003) ──────
# Polynomial in log10(T) = log(T)/log(10), evaluated via Horner's method.
# Using log(T)*inv_ln10 rather than log10(T) keeps CPU↔Metal f32 agreement within
# RTOL_B = 1e-6 (Metal's log10 diverges from CPU libm more than its log does).
@inline function k54(T::Real)
    R = typeof(T)
    # log10(T) = log(T) / log(10); bake in log(10) as a constant
    l = log(T) * R(0.4342944819032518)   # ≡ log10(T)
    if T <= R(2.0e3)
        # Horner form of:
        #   -5.64737e1 + 5.88886·l + 7.19692·l² + 2.25069·l³
        #              - 2.16903·l⁴ + 3.17887e-1·l⁵
        expt = muladd(l, muladd(l, muladd(l, muladd(l, muladd(l,
                      R(3.17887e-1),
                      -R(2.16903)),
                      R(2.25069)),
                      R(7.19692)),
                      R(5.88886)),
                      -R(5.64737e1))
        return exp(expt * R(2.302585092994046))  # 10^expt = exp(ln(10)*expt)
    else
        return R(3.17e-10) * exp(-R(5.207e3)/T)
    end
end
@scalarkernel k54

# ── k55  HDI + HI --> H2I + DI  (reverse of k54 by DETAILED BALANCE) ────────────────────────────────────────
# k55 = k54 / K_eq,   K_eq(T) = [HD][H]/([H2][D]) = exp( g(T) + 412 K / T ),
#   g(T) = ln( 4 (m_HD m_H / (m_H2 m_D))^{3/2} Z_HD / Z_H2 ): translational mass factor, nuclear-spin weights, and rotational
#   (+ H2 vibrational) partition functions with thermal ortho-para; 412 K = Delta H0/R of D + H2 -> HD + H (Galli & Palla 2002,
#   2002P&SS...50.1197G).  g is a degree-9 Chebyshev fit (max error 1.6 % in K) on 10-6000 K (scripts/fit_keq_neutral.jl);
#   T is clamped to that interval inside g only.  The previous independent Shavitt (1959) expression
#   5.25e-11 exp(-4430/T + 173900/T^2) disagreed with k54 by 4.4x (100 K), 6.4x (200 K), 3.2x (300 K), 1.7x (500 K).
@inline function k55(T::Real)
    R = typeof(T)
    T > zero(R) || return zero(R)
    Tg = min(max(T, R(10)), R(6000))
    t = (R(2) * log(Tg) - R(2.302585092994046) - R(8.699514748210191)) / (R(8.699514748210191) - R(2.302585092994046))
    g = R(0.5065419966) + t*(R(-0.007231588306) + t*(R(1.381812687) + t*(R(-2.88888606) + t*(R(-2.62035001) +
        t*(R(7.617254678) + t*(R(0.6954960072) + t*(R(-9.203244179) + t*(R(0.2520314798) + t*R(3.743010845)))))))))
    return k54(T) * exp(-g - R(412) / T)
end
@scalarkernel k55

# ── k56  DI + HM --> HDI + e  (associative detachment, per D atom and H- ion; cm^3 s^-1) ──────────
#    k56 = 0.5 k8, with k8 (H + H- -> H2 + e, Kreckel et al. 2010, Science 329, 69) the H + H- rate.  Convention (Glover & Abel 2008,
#    MNRAS 388, 1627, 2008MNRAS.388.1627G, Table 3 reactions 54-55, "D + H- -> HD + e-: k54 = 0.5 k2"; table note 35: "same as the
#    corresponding H reaction, with branching ratio assumed uniform", the procedure of Stancil, Lepp & Dalgarno 1998, ApJ 509, 1,
#    1998ApJ...509....1S, for deuterated analogues where a deuteron adds distinguishable outcomes): the heteronuclear entrance
#    channels D + H- and H + D- each get half of the H + H- rate.  The isotope-independent total rate of Miller et al. 2012,
#    PhRvA 86, 032714 (2012PhRvA..86c2714M) is for the HOMONUCLEAR pairs H- + H and D- + D (-> H2, D2) and does not cover D + H-.
#    k56 multiplies n_D n_HM (number densities); in the network's mass-equivalent convention (n_D = yDI/2, yHD = 3 n_HD) the HD
#    source is 3 k56 n_D n_HM = 1.5 k56 yDI yHM (network_step / unified / default).
@inline function k56(T::Real)
    R = typeof(T)
    num = R(1.35e-9) * (T^R(9.8493e-2)  +
                         R(3.2852e-1) * T^R(5.5610e-1) +
                         R(2.771e-7)  * T^R(2.1826))
    den = R(1.0) + R(6.191e-3)  * T^R(1.0461) +
                   R(8.9712e-11) * T^R(3.0424) +
                   R(3.2576e-14) * T^R(3.7741)
    return R(0.5) * num / den
end
@scalarkernel k56
