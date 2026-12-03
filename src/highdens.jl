# highdens.jl — primordial chemistry/cooling for first-star collapse beyond n_H ~ 1e8 cm⁻³
# (opt-in via `highdens = HighDensity(...)` in evolve_cell / solve_chem_device!; `nothing`
# (the default) is bit-identical).  Requires `dense = Val(true)` (dense.jl supplies the
# detailed-balance H₂ dissociation partner, the energy-conserving H₂ formation heating and
# the Saha closure); this file adds
#
#  1. a selectable three-body H₂ formation rate, including the H + H + H₂ channel
#         k_HHH(T)  [cm⁶ s⁻¹] :  :abn02   1.14e-31 T^-0.38 (T≤300), 3.9e-30 T^-1 (T>300)
#                                         (Abel, Bryan & Norman 2002; the network default k22)
#                                :pss83   5.5e-29 T^-1            (Palla, Salpeter & Stahler 1983)
#                                :fh07    1.44e-26 T^-1.54        (Flower & Harris 2007)
#                                :forrey13 6e-32 T^-1/4 + 2e-31 T^-1/2   (Forrey 2013, ApJL 773 L25)
#     (the first three as quoted in Glover & Abel 2008 eqs. 21-22 and Ripamonti & Abel 2004
#     eq. 31).  k_{H+H+H2} = ratio·k_HHH with ratio = 1/8 (PSS83; Glover & Abel 2008).  The
#     two channels are folded into ONE effective k22 = k_HHH (1 + ratio·n_H₂/n_HI) so every
#     existing consumer (network_step, the H₂ pair limiter, the heating charge, the
#     k13_dense LTE partner k22·K_H2) sees a self-consistent formation/dissociation pair.
#  2. H₂ (and HD) line-cooling opacity.  :ra04 = Λ·min(1,(ρ/1.34e-14 g cm⁻³)^-0.45)
#     (Ripamonti & Abel 2004 eq. 22).  :jeans = escape probability β = (1-e^-τ)/τ with
#     τ = N_H₂/N_crit, N_H₂ = n_H₂·L, L = min(Jeans length from the cell's own (ρ,T), Lmax):
#     the local-length-scale form; N_crit is fitted so β matches :ra04 near 1e12 cm⁻³ in the
#     free-fall collapse (see docs/highdens.md); asymptotically β ∝ ρ^-1/2 like ra04's -0.45.
#  3. H₂ collision-induced emission:  Λ_CIE = A_CIE ρ T⁴ ρ_H₂ (1-e^-τc)/τc,  τc = (ρ/3.3e-8)^2.8,
#     A_CIE = 0.054 erg cm³ g⁻² K⁻⁴ s⁻¹ (Ripamonti & Abel 2004 eq. 5 with their R02-calibrated
#     normalisation and thick correction, App. A); T clamped to the 7000 K validity edge.
#  The adiabatic-index change with x_H₂ is already inside gas_temperature/_temperature_dense
#  (H₂ rotation+vibration γ); the hydro γ of the host is a separate matter (see report).

import EmissionKernels
import Adapt
import KernelAbstractions

export HighDensity, tab_cooling, k3b_hhh, k3b_effective, h2_escape_ra04, h2_escape_jeans, jeans_length,
       cie_cooling, highdens_edot_delta, highdens_edot_direct

const THREE_BODY_CHOICES = (:abn02, :pss83, :fh07, :forrey13)
# :ref = CPU-only validation hook: cooling from the user function `ref(rho, T, nHI, nHII, nH2, nHD, z)` given as `HighDensity(...; ref = f)` (net volumetric
# H2+HD cooling [erg cm^-3 s^-1]; must return a ForwardDiff Dual when its arguments are Duals), used by the one-zone gates to compare
# the tables with the reference multi-level solver.  Not for production / GPU.
@inline _ref_call(::Nothing, ::Type{Rt}, args...) where {Rt} = zero(Rt)          # production / GPU: no hook (type-level dispatch)
@inline _ref_call(f, ::Type{Rt}, args...) where {Rt} = convert(Rt, f(args...))::Rt
const OPACITY_CHOICES    = (:none, :ra04, :jeans, :tab, :ref)

"""
    HighDensity(; three_body=:abn02, hhh2_ratio=1/8, opacity=:jeans, cie=true,
                  Ncrit=6.5e25, Lmax=Inf)

isbits option bundle (GPU-safe).  `three_body ∈ (:abn02,:pss83,:fh07,:forrey13)`,
`opacity ∈ (:none,:ra04,:jeans)`; `Ncrit` [cm⁻²] is the :jeans escape column, `Lmax` [cm] an
optional host cap on the escape length (e.g. a collapse-core radius).
"""
struct HighDensity{L,F}
    tb::Int32
    ratio::Float32
    op::Int32
    cie::Bool
    Ncrit::Float32
    Lmax::Float32
    dvs::Float32          # :tab opacity: velocity-gradient scale (1 = local free-fall gradient 1/t_ff(rho))
    lt::L                 # EmissionKernels.LevelTables (Float32 tables; device arrays after `adapt`)
    reff::F               # validation hook function for opacity = :ref (nothing in production)
end
Adapt.@adapt_structure HighDensity
function HighDensity(; three_body::Symbol = :abn02, hhh2_ratio::Real = 1/8,
                       opacity::Symbol = :tab, cie::Bool = true,
                       Ncrit::Real = 6.5e25, Lmax::Real = Inf, dvdr_scale::Real = 1.0,
                       tables = EmissionKernels.default_level_tables(), ref = nothing)
    tb = findfirst(==(three_body), THREE_BODY_CHOICES)
    op = findfirst(==(opacity), OPACITY_CHOICES)
    tb === nothing && error("three_body must be one of $(THREE_BODY_CHOICES)")
    op === nothing && error("opacity must be one of $(OPACITY_CHOICES)")
    return HighDensity(Int32(tb), Float32(hhh2_ratio), Int32(op), cie, Float32(Ncrit), Float32(Lmax), Float32(dvdr_scale), tables, ref)
end

# device copy of a HighDensity (tables moved once per host table object); CPU backend: unchanged
const _HD_DEV_CACHE = IdDict{Any,Any}()
function _hd_to_backend(be, hd::HighDensity)
    be isa KernelAbstractions.CPU && return hd
    key = (typeof(be), hd.lt.hd.data)
    get!(_HD_DEV_CACHE, key) do
        HighDensity(hd.tb, hd.ratio, hd.op, hd.cie, hd.Ncrit, hd.Lmax, hd.dvs, EmissionKernels.adapt_level_tables(be, hd.lt), hd.reff)
    end
end

"""
    tab_cooling(hd, rho, T, nHI, nHII, nH2, nHD, z) -> Lambda_H2 + Lambda_HD  [erg cm^-3 s^-1, > 0 cooling]

Net (CMB-coupled, optically thick) H2 + HD line cooling from the EmissionKernels level tables.  Opacity: Sobolev with the
local free-fall velocity gradient |dv/dr| = hd.dvs * sqrt(32 G rho/(3 pi)) (available per cell from rho alone; a host that
has |div v| can pass it through `dvdr_scale`).  Reduces continuously to the thin limit; H2 and HD have separate escape
probabilities (line by line, inside the tables).
"""
@inline function tab_cooling(hd::HighDensity, rho, T, nHI, nHII, nH2, nHD, z)
    nH = nHI + nHII + 2 * nH2 + nHD
    dvdr = typeof(rho)(hd.dvs) * EmissionKernels.freefall_gradient(rho)
    return EmissionKernels.emiss_H2_net(hd.lt, nH, nH2, T, z, dvdr) + EmissionKernels.emiss_HD_net(hd.lt, nH, nHD, T, z, dvdr, nH2)
end

"""
    k3b_hhh(T, tb) -> k_HHH [cm⁶ s⁻¹]

H + H + H → H₂ + H, by choice index `tb` (1 :abn02, 2 :pss83, 3 :fh07, 4 :forrey13). Pure.
"""
@inline function k3b_hhh(T::R, tb::Integer) where {R<:Real}
    if tb == 1
        return k22(T)
    elseif tb == 2
        return R(5.5e-29) / T
    elseif tb == 3
        return R(1.44e-26) * T^R(-1.54)
    else
        return R(6.0e-32) * T^R(-0.25) + R(2.0e-31) * T^R(-0.5)
    end
end

"Effective k22 = k_HHH·(1 + ratio·n_H₂/n_HI) (H + H + H and H + H + H₂ channels)."
@inline function k3b_effective(T::R, nHI, nH2, hd::HighDensity) where {R<:Real}
    kh = k3b_hhh(T, hd.tb)
    return kh * (one(R) + R(hd.ratio) * nH2 / max(nHI, R(1.0e-30)))
end

"Ripamonti & Abel (2004) eq. 22 line-cooling thinning, β = min(1,(ρ/1.34e-14)^-0.45)."
@inline h2_escape_ra04(rho::R) where {R<:Real} = min(one(R), (rho / R(1.34e-14))^R(-0.45))

"Local Jeans length L_J = (π k T/(G ρ μ m_H))^½ [cm], μ from the number density `ntot`."
@inline function jeans_length(rho::R, T, ntot) where {R<:Real}
    # L_J² = π k T/(G ρ μ m_H) with μ m_H = ρ/ntot  ⇒  L_J = sqrt(π k T ntot / G) / ρ.  The original product
    # G·ρ·μ·m_H ~ 1e-46 at n_H ~ 1e9 UNDERFLOWS Float32 (min subnormal 1.4e-45): L_J = Inf, β = 0 and the
    # opacity-corrected H₂ cooling cancelled exactly (13 % energy error at n_H ~ 1e9).  Same value in Float64.
    return sqrt(R(PI_G) * R(KBOLTZ) * T * max(ntot, R(1.0e-30)) / R(GRAVCONST)) / rho
end

"Escape probability (1-e^-τ)/τ with τ = n_H₂·min(L_J, Lmax)/Ncrit."
@inline function h2_escape_jeans(rho::R, T, ntot, nH2, hd::HighDensity) where {R<:Real}
    L = min(jeans_length(rho, T, ntot), R(hd.Lmax))
    tau = nH2 * L / R(hd.Ncrit)
    return tau < R(1.0e-4) ? one(R) - tau / R(2) : -expm1(-tau) / tau
end

"H₂ CIE cooling [erg cm⁻³ s⁻¹] (Ripamonti & Abel 2004), see file header."
@inline function cie_cooling(rho::R, T, nH2) where {R<:Real}
    Te = min(T, R(7000))
    tauc = (rho / R(3.3e-8))^R(2.8)
    thick = tauc < R(1.0e-4) ? one(R) - tauc / R(2) : -expm1(-tauc) / tauc
    return R(0.054) * rho * Te^4 * (R(2) * nH2 * R(MH)) * thick
end

"""
    highdens_edot_delta(hd, rho, T, nHI, nHII, nHeI, nde, nH2, nHD, ntot, z) -> Δė

Correction (erg cm⁻³ s⁻¹) to be ADDED to the optically-thin `cooling_edot` (negative =
cooling): restores the part of the H₂/HD line cooling that does not escape, and subtracts the
CIE cooling.  Pure; returns 0 when everything is off.
"""
@inline function highdens_edot_delta(hd::HighDensity, rho::R, T, nHI, nHII, nHeI, nde,
                                     nH2, nHD, ntot, z) where {R<:Real}
    d = zero(R)
    if hd.op == Int32(5)           # :ref hook
        lam = EmissionKernels.emiss_H2(nHI, nHII, nHeI, nde, nH2, T, z) +
              EmissionKernels.emiss_HD(nHI, nHD, T, z; nHeI = nHeI)
        d += lam - _ref_call(hd.reff, typeof(lam), rho, T, nHI, nHII, nH2, nHD, z)
    elseif hd.op == Int32(4)           # :tab -- replace the legacy thin H2 + HD terms by the tabulated net thick cooling
        lam = EmissionKernels.emiss_H2(nHI, nHII, nHeI, nde, nH2, T, z) +
              EmissionKernels.emiss_HD(nHI, nHD, T, z; nHeI = nHeI)
        d += lam - tab_cooling(hd, rho, T, nHI, nHII, nH2, nHD, z)
    elseif hd.op != Int32(1)       # 1 == :none, 2 == :ra04, 3 == :jeans
        beta = hd.op == Int32(2) ? h2_escape_ra04(rho) : h2_escape_jeans(rho, T, ntot, nH2, hd)
        lam = EmissionKernels.emiss_H2(nHI, nHII, nHeI, nde, nH2, T, z) +
              EmissionKernels.emiss_HD(nHI, nHD, T, z; nHeI = nHeI)
        d += (one(R) - beta) * lam
    end
    hd.cie && (d -= cie_cooling(rho, T, nH2))
    return d
end

"""
    highdens_edot_direct(hd, rho, T, nHI, nHII, nHeI, nde, nH2, nHD, ntot, z) -> Δė

Cancellation-free companion of `highdens_edot_delta` for callers that evaluated the optically-thin
`cooling_edot` WITHOUT the H₂/HD line terms (n_H₂ = n_HD = 0): returns  −β·(Λ_H₂ + Λ_HD) − Λ_CIE,
so that `cooling_edot(…, nH2 = 0, nHD = 0) + highdens_edot_direct(…)` equals
`cooling_edot(…) + highdens_edot_delta(…)` algebraically but never forms the difference
Λ_thin − (1−β)Λ_thin (catastrophic in Float32 for β ≪ 1).  Requires an `opacity` ≠ `:none`.
"""
@inline function highdens_edot_direct(hd::HighDensity, rho::R, T, nHI, nHII, nHeI, nde,
                                      nH2, nHD, ntot, z) where {R<:Real}
    if hd.op == Int32(5)
        d = -_ref_call(hd.reff, typeof(rho * T * nHI * nH2), rho, T, nHI, nHII, nH2, nHD, z)
        hd.cie && (d -= cie_cooling(rho, T, nH2))
        return d
    end
    if hd.op == Int32(4)
        d = -tab_cooling(hd, rho, T, nHI, nHII, nH2, nHD, z)
        hd.cie && (d -= cie_cooling(rho, T, nH2))
        return d
    end
    beta = hd.op == Int32(2) ? h2_escape_ra04(rho) : h2_escape_jeans(rho, T, ntot, nH2, hd)
    lam = EmissionKernels.emiss_H2(nHI, nHII, nHeI, nde, nH2, T, z) +
          EmissionKernels.emiss_HD(nHI, nHD, T, z; nHeI = nHeI)
    d = -beta * lam
    hd.cie && (d -= cie_cooling(rho, T, nH2))
    return d
end

"""
    gamma_eff(T, n_other, nH2) -> Γ₁

Effective adiabatic index of a (H, He, e⁻, H₂) mixture: monatomic species γ = 5/3, H₂ with
rotation fully excited and vibration through the harmonic θ_v = 6100 K Einstein term (the
same relation `gas_temperature` inverts).  For a hydro host that stores γ as a constant:
at x_H₂ ≈ 1 and T ≲ 2000 K this is ≈ 1.4 and a constant 5/3 overestimates P/(ρe) by ~65 %.
"""
@inline function gamma_eff(T::R, n_other, nH2) where {R<:Real}
    x = R(6100) / T
    cv_h2 = x < R(10) ? R(0.5) * (R(5) + R(2) * x * x * exp(x) / expm1(x)^2) : R(2.5)
    cv_o  = R(1.5)
    return one(R) + (n_other + nH2) / (nH2 * cv_h2 + n_other * cv_o)
end
export gamma_eff
