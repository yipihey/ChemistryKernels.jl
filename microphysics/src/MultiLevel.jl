# MultiLevel.jl -- reference (Float64, CPU) optically thin multi-level statistical-equilibrium
# solver for the rotational ladders of HD and H2 in a CMB radiation field.
#
# Physics (per molecule, levels i with energies E_i [K], weights g_i):
#   collisional de-excitation  C_ul = sum_p n_p k_ul^p(T)               (tabulated, partner p)
#   collisional excitation     C_lu = C_ul (g_u/g_l) exp(-E_ul/T)       (detailed balance at the GAS T)
#   spontaneous emission       A_ul
#   CMB stimulated emission    A_ul eta,   eta = 1/(exp(E_ul/Tc) - 1)
#   CMB absorption             A_ul (g_u/g_l) eta
# Steady state  sum_j M_ij n_j = 0, sum_i n_i = 1.  The gas gains/loses energy ONLY through the
# collisional terms:
#   Lambda_gas = sum_{u>l} E_ul k_B ( n_l C_lu - n_u C_ul )              [erg s^-1 per molecule]
# (>0 cooling, <0 heating).  At T = Tc every level is Boltzmann at T and Lambda_gas = 0 exactly.
# Optional escape probability beta_ul (<= 1) multiplies A_ul(1+eta)... see `betas` keyword:
# the net radiative rate of a line is scaled as in the standard escape-probability method
# (A -> beta A, with the CMB term kept: spontaneous beta A, stimulated/absorbing beta A eta).
#
# Written generic over the float type (works in BigFloat for the exact-zero gate).

module MultiLevel

using LinearAlgebra, Printf

export Ladder, Partner, load_hd, load_h2, level_populations, net_cooling, net_cooling_coll, cooling_per_molecule,
       transition_rates, gth_stationary,
       lte_cooling, two_level_exact, two_level_subtraction, interp_k, KB_CGS, CM_TO_K,
       HD_PARTNERS_DEFAULT, extrapolation_flag

const KB_CGS = 1.380649e-16          # erg/K (CODATA 2018)
const CM_TO_K = 1.438776877          # hc/k_B [cm K]  (CODATA 2018)

"""One collision partner: de-excitation rate coefficients k[u,l](T) [cm^3 s^-1], each transition on its own
temperature grid:  tab[(u,l)] = (Tgrid, log k).  `source` names the data origin."""
struct Partner
    name::Symbol
    tab::Dict{Tuple{Int,Int},Tuple{Vector{Float64},Vector{Float64}}}
    source::String
end

struct Ladder
    name::String
    J::Vector{Int}
    E::Vector{Float64}            # [K] relative to the lowest level
    g::Vector{Float64}
    A::Matrix{Float64}            # A[u,l], u>l [s^-1]
    partners::Dict{Symbol,Partner}
    source::String
end

nlev(L::Ladder) = length(L.E)

"""
    interp_k(p, u, l, T) -> k [cm^3/s]   (0 if the transition is absent)

Linear interpolation of log k in log T inside the table; outside, linear extrapolation of log k in log T
using the two nearest nodes (flagged by `extrapolation_flag`).  No floors or clamps.
"""
function interp_k(p::Partner, u::Int, l::Int, T::Real)
    e = get(p.tab, (u, l), nothing)
    e === nothing && return zero(T)
    Tg, v = e
    n = length(Tg)
    lt = log(T)
    i = clamp(searchsortedlast(Tg, T), 1, n - 1)
    x0 = log(Tg[i]); x1 = log(Tg[i+1])
    y0 = v[i]; y1 = v[i+1]
    (isfinite(y0) && isfinite(y1)) || return zero(T)
    return exp(y0 + (lt - x0) / (x1 - x0) * (y1 - y0))
end

function extrapolation_flag(p::Partner, u::Int, l::Int, T::Real)
    e = get(p.tab, (u, l), nothing); e === nothing && return 0
    Tg = e[1]; return T < Tg[1] ? -1 : (T > Tg[end] ? 1 : 0)
end

# ------------------------------------------------------------------------------------------------
# Core solver
# ------------------------------------------------------------------------------------------------

"""
    transition_rates(L, T, Tc, dens; beta=nothing) -> (q, Cul, Rdown, Rup)

q[i,j] = total rate i -> j [s^-1] (off-diagonal generator entries, all >= 0), Cul[u,l] the collisional
de-excitation rate [s^-1], Rdown[u,l] = beta A (1+eta), Rup[l,u] = beta A g eta (CMB-coupled radiative terms).
`dens` :: NamedTuple partner name -> number density [cm^-3].  `beta[u,l]` optional escape probabilities.
"""
function transition_rates(L::Ladder, T::Real, Tc::Real, dens; beta=nothing)
    N = nlev(L)
    FT = float(promote_type(typeof(T), typeof(Tc)))
    q = zeros(FT, N, N)
    Cul = zeros(FT, N, N); Rdn = zeros(FT, N, N); Rup = zeros(FT, N, N)
    for (pname, nd) in pairs(dens)
        nd == 0 && continue
        p = get(L.partners, pname, nothing)
        p === nothing && continue
        for u in 2:N, l in 1:u-1
            Cul[u, l] += nd * interp_k(p, u, l, T)
        end
    end
    for u in 2:N, l in 1:u-1
        E = FT(L.E[u]) - FT(L.E[l])      # converted first so E_ul are exactly additive around cycles (exact detailed balance)
        gr = FT(L.g[u]) / FT(L.g[l])
        Clu = Cul[u, l] * gr * exp(-E / T)
        eta = inv(expm1(E / Tc))
        b = beta === nothing ? one(FT) : FT(beta[u, l])
        Aul = b * L.A[u, l]
        Rdn[u, l] = Aul * (1 + eta)
        Rup[l, u] = Aul * gr * eta
        q[u, l] = Cul[u, l] + Rdn[u, l]
        q[l, u] = Clu + Rup[l, u]
    end
    return q, Cul, Rdn, Rup
end

"""
    gth_stationary(q) -> pi

Stationary distribution of the continuous-time Markov chain with off-diagonal rates q[i,j] (i -> j) by the
Grassmann-Taksar-Heyman state-reduction algorithm.  Only additions, multiplications and divisions of
non-negative numbers: no subtraction, no pivoting, so every component (including n_u/n_l ~ 1e-30) has
high RELATIVE accuracy at any density contrast.  O(N^3).
"""
function gth_stationary(q0::AbstractMatrix{FT}) where {FT}
    N = size(q0, 1)
    q = copy(q0)
    s = zeros(FT, N)
    for n in N:-1:2
        sn = zero(FT)
        for j in 1:n-1; sn += q[n, j]; end
        s[n] = sn
        for i in 1:n-1
            f = q[i, n] / sn
            for j in 1:n-1
                i == j && continue
                q[i, j] += f * q[n, j]
            end
        end
    end
    p = zeros(FT, N); p[1] = one(FT)
    for n in 2:N
        acc = zero(FT)
        for i in 1:n-1; acc += p[i] * q[i, n]; end
        p[n] = acc / s[n]
    end
    return p ./ sum(p)
end

"""
    level_populations(L, T, Tc, dens; beta=nothing) -> n (sum = 1)
"""
function level_populations(L::Ladder, T::Real, Tc::Real, dens; beta=nothing)
    q, = transition_rates(L, T, Tc, dens; beta=beta)
    return gth_stationary(q)
end

"""
    net_cooling(L, T, Tc, dens; beta=nothing) -> (Lambda, n)

Net gas cooling per molecule [erg s^-1] (>0 cooling, <0 heating) and level populations.
Lambda is evaluated from the steady-state energy balance (collisional gain of the molecule = net radiative
emission into the CMB-coupled field),  Lambda = sum_{u>l} E_ul k_B [ n_u beta A (1+eta) - n_l beta A g eta ],
which is algebraically identical to the collisional form (`net_cooling_coll`) but free of the n/n_crit
cancellation of the latter.
"""
function net_cooling(L::Ladder, T::Real, Tc::Real, dens; beta=nothing)
    q, Cul, Rdn, Rup = transition_rates(L, T, Tc, dens; beta=beta)
    n = gth_stationary(q)
    N = nlev(L)
    lam = zero(eltype(n))
    for u in 2:N, l in 1:u-1
        lam += (eltype(n)(L.E[u]) - eltype(n)(L.E[l])) * KB_CGS * (n[u] * Rdn[u, l] - n[l] * Rup[l, u])
    end
    return lam, n
end

"""Collisional form  Lambda = sum E k_B (n_l C_lu - n_u C_ul)  (identical in exact arithmetic)."""
function net_cooling_coll(L::Ladder, T::Real, Tc::Real, dens; beta=nothing)
    q, Cul, = transition_rates(L, T, Tc, dens; beta=beta)
    n = gth_stationary(q)
    N = nlev(L)
    lam = zero(eltype(n))
    for u in 2:N, l in 1:u-1
        E = L.E[u] - L.E[l]
        lam += E * KB_CGS * Cul[u, l] * ((L.g[u] / L.g[l]) * exp(-E / T) * n[l] - n[u])
    end
    return lam
end

cooling_per_molecule(L, T, Tc, dens; kw...) = net_cooling(L, T, Tc, dens; kw...)[1]

"""LTE cooling per molecule (Tc -> 0, n -> infinity): Lambda = sum_u n_u^LTE sum_l A_ul E_ul (optically thin)."""
function lte_cooling(L::Ladder, T::Real)
    N = nlev(L)
    w = [L.g[i] * exp(-(L.E[i] - L.E[1]) / T) for i in 1:N]
    Z = sum(w)
    lam = zero(float(T))
    for u in 2:N, l in 1:u-1
        lam += (w[u] / Z) * L.A[u, l] * (L.E[u] - L.E[l]) * KB_CGS
    end
    return lam
end

# ------------------------------------------------------------------------------------------------
# Two-level analytic checks
# ------------------------------------------------------------------------------------------------
"""Exact optically thin two-level net cooling per molecule (all populations, CMB included).
Closed form derived in docs/hd_microphysics_audit.md sec. 2."""
function two_level_exact(E, g, A, C, T, Tc)
    x = E / T; y = E / Tc
    eta = inv(expm1(y))
    D = A * (1 + eta) + C
    # Lambda = E k C g n_l A (1+eta)(e^-x - e^-y)/D ,  n_l = 1/(1 + n_u/n_l),  n_u/n_l = g (A eta + C e^-x)/D
    return E * KB_CGS * A * g * C * (1 + eta) * (exp(-x) - exp(-y)) / (D + g * (A * eta + C * exp(-x)))
end

"""Subtraction form used by the production code:  Lambda2(T) - Lambda2(Tc) with the Galli-Palla
two-level interpolation  Lambda2 = lte/(1+lte/low)  (here evaluated from the same A, C)."""
function two_level_subtraction(E, g, A, C, T, Tc)
    f(Tx) = begin
        x = E / Tx
        low = E * KB_CGS * g * C * exp(-x)            # low-density limit per molecule (n_l = 1)
        lte = E * KB_CGS * A * g * exp(-x) / (1 + g * exp(-x))
        lte / (1 + lte / low)
    end
    return f(T) - f(Tc)
end

# ------------------------------------------------------------------------------------------------
# Data loaders
# ------------------------------------------------------------------------------------------------

const DATA = normpath(joinpath(@__DIR__, "..", "data"))

function _parse_basecol(fn)
    L = readlines(fn)
    k = findfirst(l -> startswith(strip(l), "order"), L)
    T = parse.(Float64, split(L[k+2]))
    rows = Dict{Tuple{Int,Int},Vector{Float64}}()
    for l in L[k+3:end]
        p = split(l)
        length(p) < 5 && continue
        rows[(parse(Int, p[1]), parse(Int, p[2]))] = parse.(Float64, p[5:end])
    end
    return T, rows
end

function _partner_from_basecol(name, fn, Jmax; deexc_only=true, source="")
    T, rows = _parse_basecol(fn)
    d = Dict{Tuple{Int,Int},Tuple{Vector{Float64},Vector{Float64}}}()
    for ((a, b), v) in rows
        a > b || continue                      # (initial > final) = de-excitation; level index = J + 1
        a - 1 <= Jmax || continue
        d[(a, b)] = (T, [x > 0 ? log(x) : -Inf for x in v])
    end
    return Partner(name, d, source)
end

const HD_PARTNERS_DEFAULT = (:H, :oH2, :pH2, :He)

"""
    load_hd(; Jmax=8) -> Ladder

HD rotational ladder v=0, J=0..Jmax.
 * levels and A_ul: LAMDA hd.dat (spectroscopy from CDMS, Dec 2011; LAMDA: Schoier et al. 2005 A&A 432, 369)
 * HD+H   : BASECOL 335, Desrousseaux et al. 2018 (10-1000 K, J<=10, FCI H3 PES + ABC), recommended set
 * HD+oH2 / HD+pH2 : BASECOL 478 / 479, Wan et al. 2019 (1-10000 K, J<=8)
 * HD+He  : BASECOL 228, Roueff & Zeippen 1999 (80-2000 K, J<=9), de-excitation (u>l) entries.
 No data exist for HD+H+ or HD+e- (flagged; see `docs/hd_microphysics_audit.md`).
"""
function load_hd(; Jmax::Int=8)
    # --- spectroscopy from the LAMDA file
    L = readlines(joinpath(DATA, "lamda", "hd_cdms_lamda.dat"))
    i0 = findfirst(l -> startswith(l, "!LEVEL"), L)
    levs = Tuple{Float64,Float64,Int}[]
    j = i0 + 1
    while !startswith(L[j], "!")
        p = split(L[j]); push!(levs, (parse(Float64, p[2]), parse(Float64, p[3]), parse(Int, p[4]))); j += 1
    end
    levs = levs[1:Jmax+1]
    E = [CM_TO_K * e[1] for e in levs]; g = [e[2] for e in levs]; Jv = [e[3] for e in levs]
    N = Jmax + 1
    A = zeros(N, N)
    i1 = findfirst(l -> startswith(l, "!TRANS + U + L"), L)
    j = i1 + 1
    while j <= length(L) && !startswith(L[j], "!")
        p = split(L[j]); length(p) >= 4 || break
        u = parse(Int, p[2]); l = parse(Int, p[3])
        u <= N && (A[u, l] = parse(Float64, p[4]))
        j += 1
    end
    bc = joinpath(DATA, "basecol_hd")
    partners = Dict{Symbol,Partner}()
    partners[:H]   = _partner_from_basecol(:H,   joinpath(bc, "rates_335.txt"), Jmax; source="BASECOL 335 Desrousseaux+2018")
    partners[:oH2] = _partner_from_basecol(:oH2, joinpath(bc, "rates_478.txt"), Jmax; source="BASECOL 478 Wan+2019")
    partners[:pH2] = _partner_from_basecol(:pH2, joinpath(bc, "rates_479.txt"), Jmax; source="BASECOL 479 Wan+2019")
    partners[:He]  = _partner_from_basecol(:He,  joinpath(bc, "rates_228.txt"), Jmax; source="BASECOL 228 Roueff&Zeippen 1999")
    return Ladder("HD", Jv, E, g, A, partners, "LAMDA/CDMS")
end

# ---- H2 (rovibrational ladders of one nuclear-spin modification; ortho J odd, para J even) ----
function _read_cloudy_levels(fn)
    d = Dict{Tuple{Int,Int},Float64}()
    for l in eachline(fn)
        (isempty(strip(l)) || startswith(l, "#")) && continue
        p = split(l); length(p) == 3 || continue
        iv = tryparse.(Int, p[1:2]); any(isnothing, iv) && continue
        d[(iv[1], iv[2])] = parse(Float64, p[3])
    end
    return d
end

function _read_cloudy_A(fn)
    d = Dict{NTuple{4,Int},Float64}()          # (vu, ju, vl, jl)
    for l in eachline(fn)
        (isempty(strip(l)) || startswith(l, "#")) && continue
        p = split(l); length(p) >= 7 || continue
        iv = tryparse.(Int, p[1:6]); any(isnothing, iv) && continue
        eu, vu, ju, el, vl, jl = iv
        (eu == 0 && el == 0) || continue
        # duplicate keys are ADDITIVE: the final block of transprob_X.dat lists the v=1->0 magnetic-dipole (M1, Pachucki & Komasa 2011)
        # rates at fixed J on top of the electric-quadrupole (Wolniewicz et al. 1998) Q-branch entries.
        d[(vu, ju, vl, jl)] = get(d, (vu, ju, vl, jl), 0.0) + parse(Float64, p[7])
    end
    return d
end

# returns Dict{(vu,ju,vl,jl)} => (Tgrid, logk)
function _read_cloudy_coll(fn)
    T = Float64[]
    d = Dict{NTuple{4,Int},Tuple{Vector{Float64},Vector{Float64}}}()
    for l in eachline(fn)
        s = strip(l)
        (isempty(s) || startswith(s, "#")) && continue
        p = split(s)
        if isempty(T)
            if length(p) > 2 && all(x -> occursin(r"^[0-9.eE+-]+$", x), p) && occursin(".", p[1]) && length(p) != 4
                T = parse.(Float64, p)
            end
            continue
        end
        length(p) >= 5 || continue
        iv = tryparse.(Int, p[1:4]); any(isnothing, iv) && continue
        v = tryparse.(Float64, p[5:end]); any(isnothing, v) && continue
        length(v) == length(T) || continue
        d[(iv[1], iv[2], iv[3], iv[4])] = (T, [x > 0 ? log(x) : -Inf for x in v])
    end
    return d
end

"""
    load_h2(; parity=:para|:ortho, vmax=3, Jmax=15, Emax=3.0e4) -> Ladder

H2 rovibrational ladder (v <= vmax, J <= Jmax, E <= Emax [K]) of ONE nuclear-spin modification
(no ortho<->para conversion).  Levels are ordered by energy; `lev` labels are (v,J).
 * levels: Komasa et al. 2011;  A_ul: Wolniewicz, Simbotin & Dalgarno 1998 (both via Cloudy energy_X/transprob_X)
 * H2+pH2 / H2+oH2 : pure rotational (v=0): Wan et al. 2018 (ORNL, 1-10000 K); any transition with v>0:
                     Le Bourlot, Pineau des Forets & Flower 1999 (Cloudy; 100-6000 K, 9 points)
 * H2+He            : v=0: ORNL (Lee et al.; Cloudy file, 1-10000 K); v>0: Le Bourlot et al. 1999
 * H2+H             : Lique 2015 (100-5000 K), Delta J even only (odd Delta J = reactive o-p conversion, DROPPED)
 * H2+H+            : Gerlich 1990, v=0, 6 temperatures 3-6000 K, even Delta J only; no vibrational data
 H2+e- : no state-resolved data available (flagged).
"""
function load_h2(; parity::Symbol=:para, vmax::Int=3, Jmax::Int=15, Emax::Float64=3.0e4)
    cl = joinpath(DATA, "cloudy_h2")
    en = _read_cloudy_levels(joinpath(cl, "energy_X.dat"))
    At = _read_cloudy_A(joinpath(cl, "transprob_X.dat"))
    E0 = en[(0, parity == :para ? 0 : 1)]
    lev = Tuple{Int,Int}[]
    for v in 0:vmax, J in 0:Jmax
        (parity == :para ? iseven(J) : isodd(J)) || continue
        haskey(en, (v, J)) || continue
        CM_TO_K * (en[(v, J)] - E0) <= Emax || continue
        push!(lev, (v, J))
    end
    sort!(lev, by = x -> en[x])
    N = length(lev)
    idx = Dict(lev[i] => i for i in 1:N)
    E = [CM_TO_K * (en[x] - E0) for x in lev]
    g = [(parity == :para ? 1.0 : 3.0) * (2x[2] + 1) for x in lev]
    A = zeros(N, N)
    for ((vu, ju, vl, jl), a) in At
        (haskey(idx, (vu, ju)) && haskey(idx, (vl, jl))) || continue
        u = idx[(vu, ju)]; l = idx[(vl, jl)]
        u > l && (A[u, l] = a)
    end
    function remap(d; vrest = nothing)
        dd = Dict{Tuple{Int,Int},Tuple{Vector{Float64},Vector{Float64}}}()
        for ((vu, ju, vl, jl), tv) in d
            (haskey(idx, (vu, ju)) && haskey(idx, (vl, jl))) || continue
            u = idx[(vu, ju)]; l = idx[(vl, jl)]
            u > l || continue
            vrest === nothing || vrest(vu, vl) || continue
            dd[(u, l)] = tv
        end
        return dd
    end
    pure_rot(vu, vl) = vu == 0 && vl == 0
    notpure(vu, vl) = !(vu == 0 && vl == 0)
    rd(fn) = _read_cloudy_coll(joinpath(cl, fn))
    partners = Dict{Symbol,Partner}()
    for (nm, fn_rot, fn_vib, src) in ((:pH2, "coll_rates_H2para_ORNL.dat", "coll_rates_H2para_LeBourlot.dat", "Wan+2018 (v=0), Le Bourlot+1999 (v>0)"),
                                      (:oH2, "coll_rates_H2ortho_ORNL.dat", "coll_rates_H2ortho_LeBourlot.dat", "Wan+2018 (v=0), Le Bourlot+1999 (v>0)"),
                                      (:He,  "coll_rates_He_ORNL.dat", "coll_rates_He_LeBourlot.dat", "ORNL/Lee (v=0), Le Bourlot+1999 (v>0)"))
        d = remap(rd(fn_rot); vrest = pure_rot)
        merge!(d, remap(rd(fn_vib); vrest = notpure))
        partners[nm] = Partner(nm, d, src)
    end
    partners[:H]  = Partner(:H,  remap(rd("coll_rates_H_15.dat")), "Lique 2015")
    partners[:Hp] = Partner(:Hp, remap(rd("coll_rates_Hp.dat")), "Gerlich 1990 (v=0 only)")
    return Ladder("H2-" * String(parity), [10 * x[1] + x[2] for x in lev], E, g, A, partners, "Komasa2011/Wolniewicz1998")
end

end # module
