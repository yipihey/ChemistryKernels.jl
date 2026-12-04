# The default solver's two-pass Jacobian (`_full_jac_2p`: dF/d(x,y,HD) at fixed T + dF/dT (x) dT/du) against the full 5-partial AD
# (`_full_jac_ad4`, 5 partials: state (x, y, h, e, HD)), a finite-difference J.v gate, and the H / D nuclei budgets over a free-fall collapse.
using Test, ChemistryKernels, Random
const CKj = ChemistryKernels
@testset "default solver: analytic Jacobian" begin
    function ctx(nH, T, xe, fH2, z, ::Type{R}, DD) where {R}
        mh = CKj.MH; fh = R(0.76); rho = R(nH * mh / 0.76); d = rho / R(mh); hd = CKj.HighDensity(); p = (; deut = DD, hd, fh, d)
        nHe = (1 - fh) * d / 4
        x = R(xe * nH); y = R(2 * fH2 * nH); h = fh * d - x - y
        e = R(1.5 * (nH * (1 + xe - fH2) + Float64(nHe)) * CKj.KBOLTZ * T / rho)
        zt = R(z); cr = CKj.cmb_rates(CKj.comp2_cmb(zt)); Hz = R(CKj.hubble_z_of(zt; hubble = 71.0, Om = 0.27, OL = 0.73))
        T0 = CKj._temp_default(rho, e, nHe + h + 2x, y / 2)
        K = CKj._rates_full(T0, h, y / 2, Hz, cr, p, Val(DD))
        nHeI, nHeII, nHeIII = CKj.helium_equilibrium(K.she1, K.she2, K.k3, K.k4, K.k5, K.k6, x, nHe)
        HM, H2II = CKj._molecular_intermediates(h, x, x, y, K)
        cc = (; Hrem = max(fh * d - HM - H2II, R(1e-20)), ne0 = nHeII + 2nHeIII - HM + H2II / 2, nHeI, nHeII, nHeIII, nHp = fh * d, nHe, hd, rho, zt, Dt = R(2.527e-5) * (fh * d))
        return (; rho, x, y, h, e, hdv = R(1e-9) * d, cc, Hz, cr, p)
    end
    rng = MersenneTwister(11)
    u(a, b) = 10^(a + (b - a) * rand(rng))
    sets = Dict(:igm  => () -> (u(-3, 0), u(1, 3.6), u(-4, -2), u(-9, -5), 15.0),
                :halo => () -> (u(0, 4), u(2.7, 4), u(-4, -1.5), u(-6, -3), 19.0),
                :core => () -> (u(8, 16), u(2.9, 3.5), u(-12, -8), u(-2, log10(0.45)), 19.0),
                :dlte => () -> (u(6, 12), u(2.5, 3.5), u(-12, -9), u(-3, log10(0.45)), 19.0))     # dense, deuterated, LTE-stiff
    rowerr(A, B) = maximum(abs(A[i, j] - B[i, j]) / (maximum(abs, B[i, :]) + 1e-300) for i in 1:5, j in 1:5)
    for DD in (false, true), (name, gen) in sets
        e64 = Float64[]; e32a = Float64[]; e32b = Float64[]; fdv = Float64[]
        for _ in 1:60
            nH, T, xe, fH2, z = gen(); s = ctx(nH, T, xe, fH2, z, Float64, DD); s32 = ctx(nH, T, xe, fH2, z, Float32, DD)
            A = CKj._full_jac_ad4(s.x, s.y, s.h, s.hdv, s.e, s.cc, s.Hz, s.cr, s.p, s.rho, false, 0.0, Val(DD))
            B = CKj._full_jac_2p(s.x, s.y, s.h, s.hdv, s.e, s.cc, s.Hz, s.cr, s.p, s.rho, false, 0.0, Val(DD))
            push!(e64, rowerr(B, A))
            # f32: both against the f64 AD at the f32-rounded state (the f32 noise of the cancelling net rates is the same for both)
            a32 = CKj._full_jac_ad4(s32.x, s32.y, s32.h, s32.hdv, s32.e, s32.cc, s32.Hz, s32.cr, s32.p, s32.rho, false, 0f0, Val(DD))
            b32 = CKj._full_jac_2p(s32.x, s32.y, s32.h, s32.hdv, s32.e, s32.cc, s32.Hz, s32.cr, s32.p, s32.rho, false, 0f0, Val(DD))
            s64 = ctx(nH, T, xe, fH2, z, Float64, DD)
            ref = CKj._full_jac_ad4(Float64(s32.x), Float64(s32.y), Float64(s32.h), Float64(s32.hdv), Float64(s32.e), s64.cc, s64.Hz, s64.cr, s64.p, s64.rho, false, 0.0, Val(DD))
            push!(e32a, rowerr(Float64.(a32), ref)); push!(e32b, rowerr(Float64.(b32), ref))
            # finite-difference J.v gate (f64, central, relative steps): u = (x, y, h, e, HD)
            sc = [s.x, s.y, s.h, s.e, s.hdv]; v = randn(rng, 5) .* sc
            F(w) = CKj._full_F(CKj.SVector{5,Float64}(w...), s.cc, s.Hz, s.cr, s.p, s.rho, false, 0.0, Val(DD))
            u0 = [s.x, s.y, s.h, s.e, s.hdv]; ε = 1e-6
            fd = Vector(F(u0 .+ ε .* v) - F(u0 .- ε .* v)) ./ (2ε); jv = Vector(B * v)
            DD || (fd[5] = 0.0; jv[5] = 0.0)
            push!(fdv, maximum(abs.(fd .- jv) ./ (abs.(fd) .+ abs.(jv) .+ 1e-300 .+ 1e-8 .* maximum(abs.(fd)))))
        end
        @test maximum(e64) < 1e-7                        # same derivative as the 4-partial AD (f64: ~1e-9 = the AD's truncated T iteration)
        @test sort(e32b)[end - 2] <= 3 * sort(e32a)[end - 2] + 1e-6   # f32: not noisier than the AD (p95-ish)
        @test maximum(fdv) < 1e-3                        # FD J.v gate (central FD of the f64 RHS)
    end
end
@testset "default solver: H and D nuclei budgets over a free-fall collapse" begin
    fh = 0.76; mh = CKj.MH; G = 6.674e-8
    nH = 1.0; T = 200.0; xe = 1e-4; fH2 = 1e-4
    rho = nH * mh / fh; e = 1.5 * (nH * (1 + xe - fH2) + (1 - fh) / 4 * rho / mh) * CKj.KBOLTZ * T / rho
    HII = xe * nH * mh; H2 = 2 * fH2 * nH * mh; HD = 3e-5 * H2
    maxDII = 0.0; maxHM = 0.0; ok = true; hdmax = 0.0
    for _ in 1:400
        tff = sqrt(3pi / (32G * rho)); dt = 0.02 * tff
        e1, h1, h2, hd, t = CKj.evolve_cell_default(rho, e, HII, H2, HD, dt, 19.0; fh = fh, deuterium = true)
        ok &= (h1 + h2 + hd / 3 <= fh * rho * (1 + 1e-12)) & (h1 >= 0) & (h2 >= 0) & (hd >= 0)        # H nuclei: HI = remainder >= 0
        Dt = CKj.DTOH_NUMBER * fh * rho / mh                                                                # total D nuclei = (D/H) n_H
        hdmax = max(hdmax, hd / mh / 3 / Dt)                                                             # HD/3 <= D budget (<= 1)
        # compression by dt over a free-fall time (isochoric chemistry step + adiabatic work is the host's job: here only the rho growth)
        e = e1; HII = h1; H2 = h2; HD = hd; rho *= (1 + 0.02 * 1.5)^1
        rho > 1e-12 && break
    end
    @test ok
    @test hdmax <= 1 + 1e-6
end
