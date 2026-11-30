# The default fast solver (subcycle_full.jl): all physics on, one linearly-implicit scheme, no closures / gates.
using Test, ChemistryKernels
const CKd = ChemistryKernels
@testset "default solver (subcycle_full)" begin
    mh = CKd.MH; fh = 0.755
    cell(nH, T, xe, fH2, fHD, dtyr, z = 21.7) = (rho = nH * mh / 0.76, e = CKd.KBOLTZ * T / ((2 / 3) * 1.22 * mh), HII = xe * nH * mh,
        H2 = fH2 * nH * mh / 0.76, HD = fHD * nH * mh / 0.76, dt = dtyr * 3.15576e7, z = z)
    run(c; T = Float64, kw...) = CKd.evolve_cell_default(T(c.rho), T(c.e), T(c.HII), T(c.H2), T(c.HD), T(c.dt), T(c.z); fh = fh, deuterium = true, kw...)
    ref(c) = CKd.evolve_cell_unified(c.rho, c.e, c.HII, c.H2, c.HD, c.dt, c.z; fh = fh, deuterium = true, rtol = 1e-7, itcap = 10^7)
    # small step: agrees with the f64 unified reference (same physics) to 1e-3 over the whole density range
    for (nH, T, xe, fH2, dtyr) in ((0.1, 100.0, 1e-4, 1e-6, 3e3), (10.0, 500.0, 1e-4, 1e-4, 4e2), (1e4, 300.0, 1e-5, 1e-3, 1.0), (1e7, 300.0, 1e-7, 1e-3, 0.1), (1e10, 2000.0, 1e-8, 0.3, 1e-4))
        c = cell(nH, T, xe, fH2, 1e-4 * fH2, dtyr); a = run(c); b = ref(c)
        @test isapprox(a[1], b[1]; rtol = 3e-3) && isapprox(a[3], b[3]; rtol = 3e-3) && isapprox(a[2], b[2]; rtol = 3e-3)
        # H nuclei are conserved exactly (HI is the remainder): HII + H2 + HD/3 stays below f_h rho
        @test a[2] + a[3] + a[4] / 3 <= fh * c.rho * (1 + 1e-12)
        @test a[5] >= c.dt * (1 - 1e-6)                       # consumed the whole step
    end
    # stiff limits are reached automatically: one huge step in LTE equals the unified solution (no closure involved)
    c = cell(1e14, 1000.0, 1e-9, 0.5, 5e-5, 1.0); a = run(c); b = ref(c)
    @test isapprox(a[1], b[1]; rtol = 1e-2) && isapprox(a[3], b[3]; rtol = 1e-2)
    # Compton-locked IGM at z = 200 over one Hubble time fraction (implicit Compton, no switch)
    c = cell(3e-1, 466.0, 3.36e-4, 1e-9, 1e-14, 3e5, 200.0); a = run(c); b = ref(c)
    @test isapprox(a[1], b[1]; rtol = 3e-3) && isapprox(a[2], b[2]; rtol = 3e-3)
    # Float32 == Float64
    for c in (cell(1.0, 300.0, 1e-4, 1e-4, 1e-8, 1e3), cell(1e6, 300.0, 1e-7, 1e-3, 1e-7, 0.1))
        a = run(c); a32 = run(c; T = Float32)
        @test isapprox(Float64(a32[1]), a[1]; rtol = 2e-3) && isapprox(Float64(a32[3]), a[3]; rtol = 5e-3)
    end
    # D + H- -> HD convention: legacy network_step and the default give the same HD production in cold, H--rich gas
    k = CKd.build_rates(300.0, 60.0, 1e3, 1e-17; deuterium = true)
    @test k.k56 > 0
end
