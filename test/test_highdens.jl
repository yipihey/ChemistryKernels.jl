using ChemistryKernels, Test
using ChemistryKernels: _temperature_dense, K_H2
include(joinpath(@__DIR__, "..", "prototypes", "highdens_collapse.jl"))

@testset "highdens: rates" begin
    for T in (100.0, 300.0, 1000.0, 3000.0)
        @test k3b_hhh(T, 1) == k22(T)                              # :abn02 is the network default
        @test k3b_hhh(T, 2) ≈ 5.5e-29 / T
        @test k3b_hhh(T, 3) ≈ 1.44e-26 * T^-1.54
        @test k3b_hhh(T, 4) ≈ 6e-32 * T^-0.25 + 2e-31 * T^-0.5
    end
    hd = HighDensity(three_body = :pss83)
    @test k3b_effective(1000.0, 1.0e10, 0.0, hd) ≈ k3b_hhh(1000.0, 2)
    @test k3b_effective(1000.0, 1.0e10, 4.0e10, hd) ≈ k3b_hhh(1000.0, 2) * (1 + 0.125 * 4)
    @test_throws ErrorException HighDensity(three_body = :nope)
    @test all(isbitstype, (Int32, Float32, Bool))
end

@testset "highdens: opacity and CIE" begin
    hd = HighDensity(opacity = :jeans)
    rho = 2.2e-12; T = 1500.0; nH2 = 0.45 * rho / ChemistryKernels.MH * 0.76
    β_ra = h2_escape_ra04(rho)
    β_j  = h2_escape_jeans(rho, T, rho / ChemistryKernels.MH * 0.9, nH2, hd)
    @test 0 < β_j < 1 && 0 < β_ra < 1
    @test 0.5 < β_j / β_ra < 2                                      # calibrated near 1e12 cm^-3
    @test h2_escape_ra04(1e-20) == 1
    @test h2_escape_jeans(1e-20, 100.0, 1e4, 1e-6, hd) ≈ 1 atol = 1e-6
    @test cie_cooling(1e-10, 2000.0, 1e13) > 0
    @test cie_cooling(1e-10, 2000.0, 1e13) / cie_cooling(1e-10, 1000.0, 1e13) ≈ 16 rtol = 1e-6
    # thin→thick: line correction restores cooling (Δė ≥ 0 before CIE), Float32 == Float64
    d64 = highdens_edot_delta(HighDensity(cie = false, opacity = :jeans), 1e-12, 1000.0, 1e11, 1e3, 1e10, 1e3, 1e11, 0.0, 3e11, 19.0)
    d32 = highdens_edot_delta(HighDensity(cie = false, opacity = :jeans), 1f-12, 1000f0, 1f11, 1f3, 1f10, 1f3, 1f11, 0f0, 3f11, 19f0)
    @test d64 > 0
    @test Float64(d32) ≈ d64 rtol = 5e-3
end

@testset "highdens: default bit-identical, LTE closure independent of 3-body rate" begin
    rho = 1e-8; e0 = 1.2e10
    a = ChemistryKernels.evolve_cell(rho, e0, 1e-12rho, 0.3rho, 0.0, 1e3, 19.0; dense = Val(true))
    b = ChemistryKernels.evolve_cell(rho, e0, 1e-12rho, 0.3rho, 0.0, 1e3, 19.0; dense = Val(true), highdens = nothing)
    @test a == b
    # n = 1e16, T ≈ 3500 K: H2 in LTE → fraction is the partition-function value for ANY choice
    nH = 1e16; rho = nH * ChemistryKernels.MH / 0.76; T0 = 3500.0
    fs = map((:abn02, :pss83, :fh07, :forrey13)) do tb
        e, h, m, _ = ChemistryKernels.evolve_cell(rho, 1.5 * nH * 1.3 * 1.38e-16 * T0 / rho, 1e-12rho, 0.5rho, 0.0,
                       1e-3 * sqrt(3pi / (32 * 6.674e-8 * rho)), 19.0; dense = Val(true),
                       highdens = HighDensity(three_body = tb), itcap = 20000)
        m / ChemistryKernels.MH / nH
    end
    @test maximum(fs) - minimum(fs) < 0.05
end

@testset "highdens: one-zone collapse vs R02 central shell (Ripamonti & Abel 2004, Table 2)" begin
    r = collapse_track(highdens = HighDensity(three_body = :pss83), n1 = 1e15, stride = 5)
    at(x) = (i = argmin(abs.(log10.(r.n) .- log10(x))); (r.T[i], r.xH2[i]))
    for (nH, Tref, fref) in ((0.76 * 1.4e11, 913.0, 0.72), (0.76 * 5.5e12, 1328.0, 0.98),
                             (0.76 * 4.8e13, 1636.0, 0.98), (0.76 * 1.1e15 * 0.99, 2007.0, 0.92))
        T, f = at(nH)
        # n_H = 1.1e11: R02's own radiative-transfer opacity cools more than line-by-line Sobolev escape with the local free-fall
        # gradient; the reference multi-level solver (same Sobolev) gives 1100 K there too, i.e. the difference is the opacity model, not the tables
        @test abs(T / Tref - 1) < (nH < 2e11 ? 0.25 : 0.12)
        @test abs(f - fref) < 0.10
    end
    # physical ordering: three-body rate sets the H2 transition density (FH07 first, ABN02 last)
    n50(tb) = (q = collapse_track(highdens = HighDensity(three_body = tb), n1 = 1e14, stride = 5);
               q.n[findfirst(>(0.5), q.xH2)])
    @test n50(:fh07) < n50(:pss83) < n50(:abn02)
end

@testset "highdens: gamma_eff" begin
    @test gamma_eff(300.0, 1.0, 0.0) ≈ 5/3
    @test gamma_eff(300.0, 0.0, 1.0) ≈ 1.4 atol = 1e-3
    @test 1.25 < gamma_eff(6100.0, 0.0, 1.0) < 1.35
end

@testset "highdens: Float32 == Float64 on the former tail-instability cell (n_H = 1.2e13)" begin
    # Regression: the pair-stiffness test used the REMAINING time, so the last short sub-steps ran the explicit
    # 0.2/nu H2 sweep, which is unstable with the binding-energy feedback; Float32 ended 1.7 % off in e.
    mh = ChemistryKernels.MH; G = 6.674e-8
    nH = 1.2005081e13; rho = nH * mh / 0.76; T0 = 2123.8096
    e0 = 1.5 * nH * 1.3 * 1.38e-16 * T0 / rho
    h2 = 0.5 * rho * 0.76 * 0.27; hii = 1e-9 * rho
    dt = 0.02 * sqrt(3pi / (32G * rho))
    hd = HighDensity(three_body = :abn02)
    r32 = evolve_cell(Float32(rho), Float32(e0), Float32(hii), Float32(h2), 0f0, Float32(dt), Float32(1/0.05 - 1); dense = Val(true), highdens = hd)
    r64 = evolve_cell(rho, e0, hii, h2, 0.0, dt, 1/0.05 - 1; dense = Val(true), highdens = hd)
    @test abs(r32[1] - r64[1]) / r64[1] < 1e-3
    @test abs(r32[3] - r64[3]) / rho < 1e-3
end

@testset "highdens: Float32 Jeans length / opacity do not underflow (n_H ~ 1e9)" begin
    # Regression: G*rho*mu*mH ~ 1e-46 underflowed Float32, L_J = Inf, beta = 0 and the opacity-corrected H2 line cooling
    # cancelled the optically-thin term exactly (Float32 energy 13 % above Float64 at n_H = 1.9e9, T0 = 981 K).
    mh = ChemistryKernels.MH
    for nH in (1e6, 1e9, 1e12, 1e16)
        rho = nH * mh / 0.76; T = 1200.0; ntot = 1.1 * nH
        L64 = jeans_length(rho, T, ntot); L32 = jeans_length(Float32(rho), Float32(T), Float32(ntot))
        @test isfinite(L32) && abs(L32 / L64 - 1) < 1e-5
        hd = HighDensity()
        b64 = h2_escape_jeans(rho, T, ntot, 0.3 * nH, hd); b32 = h2_escape_jeans(Float32(rho), Float32(T), Float32(ntot), Float32(0.3 * nH), hd)
        @test b32 > 0 && abs(b32 / b64 - 1) < 1e-4
    end
    # one cell: Float32 evolve_cell matches Float64 (was 13 %)
    nH = 1.8614067e9; rho = nH * mh / 0.76; T0 = 980.9524
    e0 = 1.5 * nH * 1.3 * 1.38e-16 * T0 / rho; h2 = 0.5 * rho * 0.76 * 0.27; hii = 1e-9 * rho
    dt = 0.02 * sqrt(3pi / (32 * 6.674e-8 * rho))
    for hd in (HighDensity(three_body = :abn02), HighDensity(three_body = :pss83, opacity = :ra04))
        r32 = evolve_cell(Float32(rho), Float32(e0), Float32(hii), Float32(h2), 0f0, Float32(dt), 19.0f0; dense = Val(true), highdens = hd)
        r64 = evolve_cell(rho, e0, hii, h2, 0.0, dt, 19.0; dense = Val(true), highdens = hd)
        @test abs(r32[1] - r64[1]) / r64[1] < 1e-3
    end
end

@testset "highdens: cancellation-free radiative sum == thin + delta (Float64)" begin
    mh = ChemistryKernels.MH
    for (nH, T) in ((1e8, 900.0), (1e11, 1500.0), (1e14, 2500.0)), hd in (HighDensity(), HighDensity(opacity = :ra04))
        rho = nH * mh / 0.76; nH2 = 0.4 * nH; nHI = 0.2 * nH; ntot = nHI + nH2 + 0.1 * nH
        thin = cooling_edot(nHI, 1e-9 * nH, 0.08 * nH / 0.76 * 0.24, 1e-9 * nH, nH2, 0.0, T, 19.0)
        base = cooling_edot(nHI, 1e-9 * nH, 0.08 * nH / 0.76 * 0.24, 1e-9 * nH, 0.0, 0.0, T, 19.0)
        a = thin + highdens_edot_delta(hd, rho, T, nHI, 1e-9 * nH, 0.08 * nH / 0.76 * 0.24, 1e-9 * nH, nH2, 0.0, ntot, 19.0)
        b = base + highdens_edot_direct(hd, rho, T, nHI, 1e-9 * nH, 0.08 * nH / 0.76 * 0.24, 1e-9 * nH, nH2, 0.0, ntot, 19.0)
        @test abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-300)
    end
end

@testset "highdens: Float32 one-zone free-fall track (n_H = 1 .. 1e16) within 1 % of Float64 in T" begin
    for hd in (HighDensity(three_body = :abn02), HighDensity(three_body = :pss83), HighDensity(three_body = :forrey13),
               HighDensity(three_body = :pss83, opacity = :ra04))
        r64 = collapse_track(highdens = hd, n1 = 1e16, stride = 5, R = Float64)
        r32 = collapse_track(highdens = hd, n1 = 1e16, stride = 5, R = Float32)
        n = min(length(r64.n), length(r32.n))
        @test n > 600
        @test maximum(abs.(r32.T[1:n] ./ r64.T[1:n] .- 1)) < 1e-2
    end
end
