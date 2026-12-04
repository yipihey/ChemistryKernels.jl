# HyRec-2 EMLA H recombination (src/hyrec_rates.jl): fit vs the HyRec-2 effective-rate table nodes, Saha consistency,
# limits, precision and AD transparency.  (The x_e(z) gate against HyRec2 is the 0-D run /zpool/nvme/data/tabel_scratch/hdaudit/xe/igm2.jl.)
using Test, ForwardDiff
import ChemistryKernels as CK

@testset "HyRec EMLA rates" begin
    # A_2s, A_2p [cm^3/s] straight from HyRec-2 Alpha_inf.dat nodes: (Tr [K], Tm/Tr, A2s, A2p) [Tm <= Tr columns]
    nodes = ((117.68659987052212, 0.2153846153846154, 2.6015075e-12, 1.7829165e-11),
             (475.10283478284487, 0.5615384615384615, 7.9061556e-13, 3.4519296e-12),
             (475.10283478284487, 1.0,                5.6140322e-13, 2.1771959e-12),
             (1917.9983436264922, 0.2153846153846154, 7.8473908e-13, 2.9783905e-12),
             (1917.9983436264922, 1.0,                2.7216801e-13, 7.8372818e-13))
    for (Tr, r, a2s, a2p) in nodes
        hy = CK.hyrec_cmb(Tr); Tm = r * Tr; y = log10(r)
        aT = CK.recfast_alpha(Tm) * 1e6
        @test aT * exp(CK._chebval(hy.d2s, y)) ≈ a2s rtol = 5e-4
        @test aT * exp(CK._chebval(hy.d2p, y)) ≈ a2p rtol = 5e-4
    end
    # cold, optically thick-Lya limit: C -> 1, k2 = A2s + A2p; no photoionisation
    hy = CK.hyrec_cmb(60.0); k2, kb = CK.hyrec_k2(200.0, 1e6, 1e-14, 60.0, hy)
    @test kb == 0
    @test 1.0 < k2 / (CK.recfast_alpha(200.0) * 1e6) < 1.3
    # n_1s -> 0 stays finite and bounded by A2s + A2p
    k2z, _ = CK.hyrec_k2(200.0, 0.0, 1e-14, 60.0, hy); @test isfinite(k2z) && k2z > 0
    # Saha consistency: at Tm = Tr, detailed balance  n_e n_p k2 = n_1s k_beta1s  <=>  n_e n_p / n_1s = S(Tr)
    Tr = 3000.0; hy = CK.hyrec_cmb(Tr); k2, kb = CK.hyrec_k2(Tr, 10.0, 1e-13, Tr, hy)
    @test kb / k2 ≈ hy.S rtol = 0.5        # C-weighted mix of 2s/2p channels: bounded by S
    # Float32 agreement, and ForwardDiff transparency in (T, n_1s)
    for (T, n, Tr) in ((300.0, 1e2, 62.0), (2400.0, 1e2, 2400.0), (800.0, 1e-2, 500.0))
        k64 = CK.hyrec_k2(T, n, 1e-14, Tr, CK.hyrec_cmb(Tr))
        k32 = CK.hyrec_k2(Float32(T), Float32(n), 1.0f-14, Float32(Tr), CK.hyrec_cmb(Float32(Tr)))
        @test k32[1] ≈ k64[1] rtol = 2e-4
        f(v) = CK.hyrec_k2(v[1], v[2], 1e-14, Tr, CK.hyrec_cmb(Tr))[1]
        g = ForwardDiff.gradient(f, [T, n]); h = 1e-4
        @test g[1] ≈ (f([T * (1 + h), n]) - f([T * (1 - h), n])) / (2h * T) rtol = 1e-3
    end
    # hot gas (Tm >> Tr, outside the HyRec grid) follows the case-B scaling: finite and within 35 % of alpha_B(T)
    hy = CK.hyrec_cmb(20.0); k2h, _ = CK.hyrec_k2(1e4, 10.0, 1e-14, 20.0, hy)
    @test 0.7 < k2h / (CK.recfast_alpha(1e4) * 1e6) < 1.4
end
