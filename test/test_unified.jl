using Test, ChemistryKernels
const CKu = ChemistryKernels
const SVector = CKu.SVector
include(joinpath(@__DIR__, "..", "prototypes", "unified_collapse.jl"))

# a physical state (n_H, T, x_HII, x_H2) -> (rho, e, HII_m, H2I_m)
function _ustate(nH, T, xe, xH2; fh = 0.76, R = Float64)
    mh = CKu.MH; rho = nH * mh / fh
    nHe = (1 - fh) / 4 * rho / mh
    e = 1.5 * (nH * (1 - xe - 2xH2 + 2xe + xH2) + nHe) * CKu.KBOLTZ * T / rho
    return R(rho), R(e), R(xe * nH * mh), R(2 * xH2 * nH * mh)
end

@testset "unified: finite-difference J·v acceptance gate (AD Jacobian vs central FD of the RHS)" begin
    for deut in (false, true), (nH, T, xe, xH2) in ((1e-2, 1e4, 0.5, 1e-6), (1.0, 300.0, 2e-4, 1e-3), (1e6, 600.0, 1e-6, 1e-3),
                                                  (1e10, 1000.0, 1e-8, 0.1), (1e14, 2000.0, 1e-9, 0.9), (1e5, 3e5, 0.999, 1e-10))
        rho, e, HII, H2 = _ustate(nH, T, xe, xH2)
        d = rho / CKu.MH; fh = 0.76
        yHI = fh * d - HII / CKu.MH - H2 / CKu.MH
        p = (; rho, d, fh, nHe = (1 - fh) * d / 4, deut, hd = CKu.HighDensity(), hubble = 71.0, Om = 0.27, OL = 0.73,
             hexp = false, evolve_z = false, Hz_ad = 0.0)
        Y = deut ? SVector{7,Float64}(yHI, HII / CKu.MH, H2 / CKu.MH, 6.8e-5 * yHI, 1e-9 * d, e, log1p(19.0)) :
                   SVector{5,Float64}(yHI, HII / CKu.MH, H2 / CKu.MH, e, log1p(19.0))
        J = CKu._jac_u(Y, p); N = length(Y)
        for v in (SVector{N,Float64}(ntuple(i -> Y[i] * (0.3 + 0.7 * sin(1.3i)), N)), SVector{N,Float64}(ntuple(i -> Y[i] * cos(2.1i), N)))
            ε = 1e-5
            fd = (CKu._rhs_u(Y + ε * v, p) - CKu._rhs_u(Y - ε * v, p)) / (2ε)
            jv = J * v
            @test maximum(abs.(jv .- fd) ./ (abs.(fd) .+ 1e-9 * maximum(abs.(fd)) .+ 1e-300)) < 2e-4
        end
    end
end

@testset "unified: lagged-closure RHS: J.v FD gate (F(y; ne_aux) smooth, AD exact) and same fixed point" begin
    for (nH, T, xe, xH2) in ((1e-2, 1e4, 0.5, 1e-6), (1e6, 600.0, 1e-6, 1e-3), (1e10, 1000.0, 1e-8, 0.1))
        rho, e, HII, H2 = _ustate(nH, T, xe, xH2); d = rho / CKu.MH; fh = 0.76
        yHI = fh * d - HII / CKu.MH - H2 / CKu.MH
        p0 = (; rho, d, fh, nHe = (1 - fh) * d / 4, deut = true, hd = CKu.HighDensity(), hubble = 71.0, Om = 0.27, OL = 0.73,
              hexp = false, evolve_z = false, Hz_ad = 0.0)
        Y = SVector{7,Float64}(yHI, HII / CKu.MH, H2 / CKu.MH, 6.8e-5 * yHI, 1e-9 * d, e, log1p(19.0))
        ne = CKu._closure_u(Y, p0).cl.ne
        p = merge(p0, (; ne_aux = ne))
        # same fixed point: with ne_aux = ne(Y) the lagged RHS equals the exact one
        Fe = CKu._rhs_u(Y, p0); Fl = CKu._rhs_u(Y, p)
        @test maximum(abs.(Fl .- Fe) ./ (abs.(Fe) .+ 1e-8 * maximum(abs.(Fe)) .+ 1e-300)) < 1e-3
        J = CKu._jac_u(Y, p)
        v = SVector{7,Float64}(ntuple(i -> Y[i] * (0.3 + 0.7 * sin(1.3i)), 7)); ε = 1e-5
        fd = (CKu._rhs_u(Y + ε * v, p) - CKu._rhs_u(Y - ε * v, p)) / (2ε)
        @test maximum(abs.(J * v .- fd) ./ (abs.(fd) .+ 1e-9 * maximum(abs.(fd)) .+ 1e-300)) < 2e-4
    end
end

@testset "unified: D and H nuclei conserved by construction, Float32 incl. the LTE-stiff core (invariant-eliminated solve)" begin
    for R in (Float64, Float32), (nH, T, xe, xH2, fr) in ((1.0, 300.0, 2e-4, 1e-3, .05), (1e13, 2000.0, 1e-9, 0.45, .05), (1e13, 2000.0, 1e-9, 0.45, .01), (1e10, 1000.0, 1e-8, 0.1, .05))
        rho, e, HII, H2 = _ustate(nH, T, xe, xH2; R = R); mh = R(CKu.MH); HD = R(1e-9) * rho
        tff = sqrt(3pi / (32 * 6.674e-8 * Float64(rho)))
        r = CKu.evolve_cell_unified(rho, e, HII, H2, HD, R(fr * tff), R(19); deuterium = true, diagnostics = Val(true))
        yHI0 = (R(0.76) * rho - HII - H2 - HD / 3) / mh
        D0 = Float64(CKu.DTOH_NUMBER) * Float64(R(0.76) * rho / mh)          # total D nuclei = (D/H) n_H
        D1 = Float64(r.DI) / 2 + Float64(r.HDI_m / mh) / 3
        @test abs(D1 / D0 - 1) < (R === Float64 ? 1e-12 : 5e-6)
    end
end

@testset "unified: conservation of H and D nuclei, charge, to round-off" begin
    for R in (Float64, Float32), (nH, T, xe, xH2) in ((1.0, 300.0, 2e-4, 1e-3), (1e8, 900.0, 1e-7, 0.01), (1e13, 2000.0, 1e-9, 0.45), (1e3, 2e4, 0.9, 1e-8))
        rho, e, HII, H2 = _ustate(nH, T, xe, xH2; R = R)
        mh = R(CKu.MH); fh = R(0.76); HD = R(1e-9) * rho
        tff = sqrt(3pi / (32 * 6.674e-8 * Float64(rho)))
        r = CKu.evolve_cell_unified(rho, e, HII, H2, HD, R(0.05 * tff), R(19); deuterium = true, diagnostics = Val(true))
        Hin = Float64(fh * rho / mh)
        Hout = Float64(r.HI) + Float64(r.HII_m) / Float64(mh) + Float64(r.H2I_m) / Float64(mh) + Float64(r.HDI_m) / Float64(mh) / 3
        # HI is seeded from H conservation incl. HD (H budget input = fh*rho/mh)
        @test abs(Hout / Hin - 1) < (R === Float64 ? 1e-8 : 2e-5)
        @test r.consumed ≥ R(0.05 * tff) * (1 - 10 * eps(R))
    end
end

@testset "unified: one-zone free fall n_H 1 -> 1e16 (Float64) vs regime-switched subcycler and R02" begin
    a = collapse_track_u(solver = :old, highdens = HighDensity(three_body = :pss83), n1 = 1e15, stride = 5)
    b = collapse_track_u(solver = :unified, highdens = HighDensity(three_body = :pss83), n1 = 1e15, stride = 5)
    n = min(length(a.n), length(b.n))
    @test maximum(abs.(b.T[1:n] ./ a.T[1:n] .- 1)) < 0.05
    @test maximum(abs.(b.xH2[1:n] .- a.xH2[1:n])) < 0.03
    at(r, x) = (i = argmin(abs.(log10.(r.n) .- log10(x))); (r.T[i], r.xH2[i]))
    for (nH, Tref, fref) in ((0.76 * 1.4e11, 913.0, 0.72), (0.76 * 5.5e12, 1328.0, 0.98),
                             (0.76 * 4.8e13, 1636.0, 0.98), (0.76 * 1.1e15 * 0.99, 2007.0, 0.92))
        T, f = at(b, nH)
        # n_H = 1.1e11: R02's own radiative-transfer opacity cools more than line-by-line Sobolev escape with the local free-fall
        # gradient; the reference multi-level solver (same Sobolev) gives 1100 K there too, i.e. the difference is the opacity model, not the tables
        @test abs(T / Tref - 1) < (nH < 2e11 ? 0.25 : 0.12)
        @test abs(f - fref) < 0.10
    end
end

@testset "unified: Float32 one-zone track within 1 % of Float64" begin
    for hd in (HighDensity(three_body = :abn02), HighDensity(three_body = :pss83, opacity = :ra04))
        r64 = collapse_track_u(highdens = hd, n1 = 1e16, stride = 5, R = Float64)
        r32 = collapse_track_u(highdens = hd, n1 = 1e16, stride = 5, R = Float32)
        n = min(length(r64.n), length(r32.n))
        @test n > 600
        @test maximum(abs.(r32.T[1:n] ./ r64.T[1:n] .- 1)) < 1e-2
    end
end

@testset "unified: LTE limits emerge (no closure): H2 = partition-function value, Saha-ionised gas" begin
    nH = 1e16; rho = nH * CKu.MH / 0.76; T0 = 3500.0
    res = map((:abn02, :pss83, :fh07, :forrey13)) do tb
        e = 1.5 * nH * 1.3 * 1.38e-16 * T0 / rho
        r = CKu.evolve_cell_unified(rho, e, 1e-12rho, 0.5rho, 0.0, 1e-3 * sqrt(3pi / (32 * 6.674e-8 * rho)), 19.0;
                                    highdens = HighDensity(three_body = tb), diagnostics = Val(true), itcap = 20000)
        r.H2I_m / CKu.MH / nH
    end
    @test maximum(res) - minimum(res) < 0.05
end

@testset "unified: IGM history z = 200 -> 20 (adiabatic + Compton + recombination) vs CAMB/RECFAST-v2" begin
    FH = 0.76; MH = CKu.MH; KB = CKu.KBOLTZ
    rows = [parse.(Float64, split(ln, ",")) for ln in readlines(joinpath(@__DIR__, "fixtures", "recfast_v2_lowz.csv")) if !isempty(ln) && !startswith(ln, "#")]
    zref = [r[1] for r in rows]; xref = [r[2] for r in rows]; Tref = [r[3] for r in rows]
    lerp(zq, ys) = (i = searchsortedfirst(zref, zq); ys[i-1] + (ys[i] - ys[i-1]) * (zq - zref[i-1]) / (zref[i] - zref[i-1]))
    nH_of(z) = FH * 0.044 * 9.47e-30 * (1 + z)^3 / MH
    Hz(z) = CKu.hubble_z_of(z; hubble = 71.0, Om = 0.27, OL = 0.73)
    function igm(R; N = 200, solver = :unified)
        zs, ze = 200.0, 20.0
        lz = range(log(1 + zs), log(1 + ze); length = N + 1)
        xe0, T0 = lerp(zs, xref), lerp(zs, Tref)
        nH = nH_of(zs); rho = nH * MH / FH; nHe = (1 - FH) / 4 * rho / MH
        e = R(1.5 * (nH * (1 + xe0) + nHe) * KB * T0 / rho); HII = R(xe0 * nH * MH); H2 = R(1e-12 * nH * MH)
        dx = 0.0; dT = 0.0; ref_dx = 0.0
        for k in 1:N
            zhi = exp(lz[k]) - 1; zlo = exp(lz[k+1]) - 1; zm = 0.5 * (zhi + zlo)
            dt = (zhi - zlo) / ((1 + zm) * Hz(zm)); sc = nH_of(zlo) / nH_of(zhi); rho = R(nH_of(zlo) * MH / FH)
            HII *= R(sc); H2 *= R(sc)
            aoa = R(log((1 + zhi) / (1 + zlo)) / dt)
            if solver === :unified
                r = CKu.evolve_cell_unified(rho, e, HII, H2, R(0), R(dt), R(zhi); fh = FH, hubble_expansion = true, adot_over_a = aoa)
                e, HII, H2 = r[1], r[2], r[3]
            else
                e, HII, H2, _, _ = CKu.evolve_cell(rho, e, HII, H2, R(0), R(dt), R(zhi); fh = FH, hubble_expansion = true, adot_over_a = aoa)
            end
        end
        xe = Float64(HII) / MH / nH_of(ze)
        T = Float64(e) * Float64(rho) / (1.5 * (nH_of(ze) * (1 + xe) + (1 - FH) / 4 * Float64(rho) / MH) * KB)
        return xe, T, lerp(ze, xref), lerp(ze, Tref)
    end
    xe, T, xr, Tr = igm(Float64); xo, To, _, _ = igm(Float64; solver = :old)
    xe32, T32, _, _ = igm(Float32)
    # same network as the subcycler; the 0.9 % T difference is the subcycler's explicit-Euler error (dtfrac = 0.1; it moves
    # to 9.41 K at dtfrac = 0.002, unified converged = 9.44 K), the instantaneous de/dt agrees to 1e-5
    @test abs(xe / xo - 1) < 5e-3 && abs(T / To - 1) < 1.5e-2
    @test abs(xe32 / xe - 1) < 5e-3 && abs(T32 / T - 1) < 5e-3       # Float32 == Float64
    @test abs(T / Tr - 1) < 0.02                                       # gas temperature vs RECFAST
    @test abs(xe / xr - 1) < 0.06                                      # x_e: network k2 (no RECFAST fudge) is +4.8 % at z=20
end
