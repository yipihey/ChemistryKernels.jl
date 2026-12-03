# Sensitivity / consistency studies of the HD ladder at z = 21.8 (Tc = 62.1 K).   julia --project=test microphysics/scripts/sensitivity.jl
using Printf
include(joinpath(@__DIR__, "..", "src", "MultiLevel.jl")); using .MultiLevel
const ML = MultiLevel
hd = ML.load_hd(Jmax = 8); hd2 = ML.load_hd(Jmax = 1)
Tc = 2.725 * 22.8; FHE = (1 - 0.76) / (4 * 0.76)
dens(nH; xH2 = 2e-3, xHD = 2.5e-5) = (H = nH * (1 - 2xH2 - xHD - 1e-5), He = FHE * nH, oH2 = 0.75xH2 * nH, pH2 = 0.25xH2 * nH)
open(joinpath(@__DIR__, "..", "results", "sensitivity.txt"), "w") do io
    pr(args...) = (println(args...); println(io, args...))
    pr("== 1. two-level (J=0,1) / nine-level (J<=8) net HD cooling per molecule, with CMB (Tc=", round(Tc, digits = 1), " K)")
    pr("   nH      T/Tc=0.5   0.9    1.1    1.5    3.0")
    for lg in (2, 4, 5, 6, 7, 9, 11)
        nH = 10.0^lg
        r = [ML.net_cooling(hd2, f * Tc, Tc, dens(nH))[1] / ML.net_cooling(hd, f * Tc, Tc, dens(nH))[1] for f in (0.5, 0.9, 1.1, 1.5, 3.0)]
        pr(@sprintf("  1e%-3d   %7.3f %7.3f %7.3f %7.3f %7.3f", lg, r...))
    end
    pr("== 2. HD net cooling per molecule vs x_H2 (nH=1e5, T=100 K): H2 (3:1) as extra partner")
    for xh2 in (0.0, 2e-4, 2e-3, 2e-2, 1e-1)
        pr(@sprintf("  xH2=%-7g  Lambda = %.4e  (heating if <0)", xh2, ML.net_cooling(hd, 100.0, Tc, dens(1e5; xH2 = xh2))[1]))
    end
    pr("== 3. Hypothetical HD+H+ and HD+e- rates (NO DATA EXIST): k(HD+X) = f k(HD+H), x_X = 1e-5 / 1e-4;  nH=1e5, T=50,100 K")
    pH = hd.partners[:H]
    for T in (50.0, 100.0), (xX, f) in ((1e-5, 1.0), (1e-5, 100.0), (1e-4, 100.0), (1e-4, 1000.0))
        L2 = ML.Ladder(hd.name, hd.J, hd.E, hd.g, hd.A, merge(hd.partners, Dict(:Hp => ML.Partner(:Hp, Dict(k => (v[1], v[2] .+ log(f)) for (k, v) in pH.tab), "hypothesis"))), "x")
        d0 = dens(1e5); d1 = merge(d0, (Hp = xX * 1e5,))
        l0 = ML.net_cooling(L2, T, Tc, d0)[1]; l1 = ML.net_cooling(L2, T, Tc, d1)[1]
        pr(@sprintf("  T=%5.0f  x=%.0e  f=%6.0f   Lambda(with)/Lambda(without) = %.4f", T, xX, f, l1 / l0))
    end
    pr("== 4. A-value uncertainty: A -> 0.94 A (Abgrall et al. 1982 / Flower et al. 2000 give A10 = 5.1e-8 vs CDMS 5.44e-8)")
    hdA = ML.Ladder(hd.name, hd.J, hd.E, hd.g, 0.94 .* hd.A, hd.partners, "x")
    for nH in (1e2, 1e5, 1e8, 1e11), f in (0.6, 1.5)
        pr(@sprintf("  nH=%.0e T/Tc=%.1f  Lambda(0.94A)/Lambda = %.4f", nH, f, ML.net_cooling(hdA, f * Tc, Tc, dens(nH))[1] / ML.net_cooling(hd, f * Tc, Tc, dens(nH))[1]))
    end
    pr("== 5. J truncation: J<=8 vs J<=5 (T = 300 K, nH = 1e8, Tc=62 K)")
    hd5 = ML.load_hd(Jmax = 5)
    pr(@sprintf("  Lambda(J<=5)/Lambda(J<=8) = %.5f", ML.net_cooling(hd5, 300.0, Tc, dens(1e8))[1] / ML.net_cooling(hd, 300.0, Tc, dens(1e8))[1]))
    pr("== 6. timing (single thread, Float64): 20000 HD solves")
    t = @elapsed for i in 1:20000; ML.net_cooling(hd, 80.0 + 1e-3i, Tc, dens(1e6)); end
    pr(@sprintf("  %.1f us per HD solve (9 levels, includes 36x4 table interpolations)", 1e6 * t / 20000))
    h2p = ML.load_h2(parity = :para)
    t = @elapsed for i in 1:2000; ML.net_cooling(h2p, 80.0 + 1e-3i, Tc, merge(dens(1e6), (Hp = 10.0,))); end
    pr(@sprintf("  %.1f us per para-H2 solve (%d levels)", 1e6 * t / 2000, length(h2p.E)))
end
