# Compare the production fit functions (HDlte, HDlow, H2LTE, GAHI, GAH2, GAHe, GAHp) with the multi-level reference.
#   julia --project=test microphysics/scripts/data_checks.jl
using EmissionKernels, Printf, DelimitedFiles
include(joinpath(@__DIR__, "..", "src", "MultiLevel.jl")); using .MultiLevel
const ML = MultiLevel; const EK = EmissionKernels
hd = ML.load_hd(); h2p = ML.load_h2(parity = :para); h2o = ML.load_h2(parity = :ortho)
lte_h2(T) = 0.75 * ML.lte_cooling(h2o, T) + 0.25 * ML.lte_cooling(h2p, T)
function low_h2(T, partner; nd = 1e-6)      # per H2 molecule per partner density, Tc -> 0.5 K (no CMB), o:p = 3:1
    dens = partner == :H ? (H = nd,) : partner == :He ? (He = nd,) : partner == :Hp ? (Hp = nd,) :
           (oH2 = 0.75nd, pH2 = 0.25nd)
    lo, _ = ML.net_cooling(h2o, T, 0.5, dens); lp, _ = ML.net_cooling(h2p, T, 0.5, dens)
    return (0.75 * lo + 0.25 * lp) / nd
end
function low_hd(T, partner; nd = 1e-6)
    dens = partner == :H ? (H = nd,) : partner == :He ? (He = nd,) : (oH2 = 0.75nd, pH2 = 0.25nd)
    lam, _ = ML.net_cooling(hd, T, 0.5, dens); return lam / nd
end
Ts = [10.0, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000]
open(joinpath(@__DIR__, "..", "results", "data_checks.csv"), "w") do io
    println(io, "# T, HDlte_fit, HDlte_ML(J<=8), HDlow_fit(H), HDlow_ML(H), HDlow_ML(H2 3:1), HDlow_ML(He), H2LTE_fit, H2LTE_ML(v<=3), GAHI_fit, GAHI_ML, GAH2_fit, GAH2_ML, GAHe_fit, GAHe_ML, GAHp_fit, GAHp_ML")
    for T in Ts
        @printf(io, "%g,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e\n", T,
            EK.HDlte(T), ML.lte_cooling(hd, T), EK.HDlow(T), low_hd(T, :H), low_hd(T, :H2), low_hd(T, :He),
            EK.H2LTE(T), lte_h2(T), EK.GAHI(T), low_h2(T, :H), EK.GAH2(T), low_h2(T, :H2), EK.GAHe(T), low_h2(T, :He), EK.GAHp(T), low_h2(T, :Hp))
    end
end
println(read(joinpath(@__DIR__, "..", "results", "data_checks.csv"), String))
