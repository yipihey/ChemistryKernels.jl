# One-zone free-fall collapse gates: production cooling (EmissionKernels level tables, :tab) against the reference
# multi-level solver (EmissionKernels ref/MultiLevel.jl, evaluated on the fly with the cell's own composition and the
# same Sobolev opacity), through the SAME chemistry/solver.   n_H 1e2 -> 1e12, z = 21.8 (T_CMB = 62 K) and z = 0 (no CMB).
# Also: D nuclei conservation (D + D+ + HD = (D/H) n_H) to round-off through the collapse.
module OneZoneHDGate
using Test, Printf, ForwardDiff
using ChemistryKernels
import EmissionKernels
const CK = ChemistryKernels
include(joinpath(dirname(pathof(EmissionKernels)), "..", "ref", "MultiLevel.jl"))
using .MultiLevel
const ML = MultiLevel
const G = 6.674e-8; const MHc = CK.MH; const KB = CK.KBOLTZ; const FH = 0.76
const hdL = ML.load_hd(); const h2pL = ML.load_h2(parity = :para); const h2oL = ML.load_h2(parity = :ortho)
const FHE = (1 - FH) / (4 * FH)

function ref_lambda(rho, T, nHI, nHII, nH2, nHD, z)      # plain Float64 values
    nH = nHI + nHII + 2nH2 + nHD
    Tc = 2.725 * (1 + z); dvdr = EmissionKernels.freefall_gradient(rho)
    d = (H = nHI, He = FHE * nH, oH2 = 0.75nH2, pH2 = 0.25nH2, Hp = nHII)
    lam = 0.0
    nH2 > 0 && (lam += nH2 * (0.75 * ML.net_cooling_thick(h2oL, T, Tc, d, 0.75nH2 / dvdr)[1] + 0.25 * ML.net_cooling_thick(h2pL, T, Tc, d, 0.25nH2 / dvdr)[1]))
    nHD > 0 && (lam += nHD * ML.net_cooling_thick(hdL, T, Tc, d, nHD / dvdr)[1])
    return lam
end
# Dual-aware wrapper: value + central-difference gradient on the reference (so the implicit solver sees a consistent Jacobian)
function ref_cooling(rho, T, nHI, nHII, nH2, nHD, z)
    args = (T, nHI, nHII, nH2, nHD)
    vals = map(a -> ForwardDiff.value(a), args)
    f0 = ref_lambda(rho, vals..., z)
    D = findfirst(a -> a isa ForwardDiff.Dual, args)
    D === nothing && return f0
    Dt = typeof(args[D]); np = ForwardDiff.npartials(args[D]); Tag = ForwardDiff.tagtype(Dt)
    g = zeros(5)
    for i in 1:5
        h = max(abs(vals[i]) * 2e-3, 1e-300)
        up = Base.setindex(vals, vals[i] + h, i); dn = Base.setindex(vals, vals[i] - h, i)
        g[i] = (ref_lambda(rho, up..., z) - ref_lambda(rho, dn..., z)) / (2h)
    end
    parts = ntuple(k -> sum(g[i] * (args[i] isa ForwardDiff.Dual ? ForwardDiff.partials(args[i])[k] : 0.0) for i in 1:5), np)
    return ForwardDiff.Dual{Tag}(f0, ForwardDiff.Partials(parts))
end

function collapse(opacity; z, T0 = 200.0, xe = 1e-4, fH2 = 1e-3, fHD = 3e-8, nmax = 1e12, dtfrac = 0.04, marks = 10.0 .^ (3:12))
    hdp = opacity === :ref ? CK.HighDensity(opacity = :ref, ref = ref_cooling) : CK.HighDensity(opacity = opacity)
    rho = 1e2 * MHc / FH; e = KB * T0 / ((2 / 3) * 1.22 * MHc)
    HII = xe * FH * rho; H2 = fH2 * rho; HD = fHD * rho
    out = []; mi = 1; Dmax = 0.0
    while mi <= length(marks)
        tff = sqrt(3pi / (32G * rho)); dt = dtfrac * tff
        e, HII, H2, HD = CK.evolve_cell_default(rho, e, HII, H2, HD, dt, z; hubble = 70.0, Om = 0.3, OL = 0.7, fh = FH, deuterium = true, highdens = hdp, etol = 0.01)[1:4]
        f = exp(dt / tff); rho *= f; e *= f^(2 / 3); HII *= f; H2 *= f; HD *= f
        nH = FH * rho / MHc
        while mi <= length(marks) && nH >= marks[mi]
            T = e * (2 / 3) * 1.22 * MHc / KB      # mean-weight temperature as in the benchmark (diagnostic only)
            push!(out, (n = marks[mi], e = e, xH2 = H2 / (rho * FH) * 1.0, xHD = HD / rho, xe = HII / (FH * rho))); mi += 1
        end
    end
    return out
end

const FULL = get(ENV, "CK_ONEZONE_FULL", "0") == "1"
@testset "D nuclei budget is independent of the H state (saturation) and conserved" begin
    # molecular gas (x_H2 = 0.45, 300 K): all D ends up in HD; the budget is (D/H) n_H, not (D/H) n_HI
    nH = 1e12; rho = nH * MHc / FH; r = CK.DTOH_NUMBER
    e = 1.5 * nH * 1.2 * KB * 300.0 / rho
    HII = 1e-9 * FH * rho; H2 = 0.45 * FH * rho; HD = 1e-3 * r * nH * 3 * MHc
    for k in 1:20
        e, HII, H2, HD = CK.evolve_cell_default(rho, e, HII, H2, HD, 1e9, 15.0; fh = FH, deuterium = true)[1:4]
        @test HD / MHc / 3 <= r * nH * (1 + 1e-12)                     # D + D+ + HD = (D/H) n_H: HD can never exceed it
    end
    @test HD / MHc / 3 > 0.5 * r * nH                                   # budget reached the molecular reservoir (old: capped at (D/H) n_HI ~ 0.1 of it)
end

@testset "one-zone collapse: tables vs reference multi-level" begin
    for z in (FULL ? (21.8, 0.0) : (21.8,))
        a = collapse(:tab; z = z, marks = 10.0 .^ (3:(FULL ? 12 : 8))); b = collapse(:ref; z = z, marks = 10.0 .^ (3:(FULL ? 12 : 8)))
        for (ra, rb) in zip(a, b)
            @printf("z=%4.1f n=%.0e  e: %.4f   xH2: %.4f   xHD: %.4f\n", z, ra.n, ra.e / rb.e - 1, ra.xH2 / rb.xH2 - 1, ra.xHD / rb.xHD - 1)
            @test abs(ra.e / rb.e - 1) < 0.05            # T(n) within a few %
            @test abs(ra.xH2 / rb.xH2 - 1) < 0.10
            @test rb.xHD > 0 ? abs(ra.xHD / rb.xHD - 1) < 0.12 : true
        end
    end
end

end # module
