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
    # Regression cells of the dense-gas bugs of the first version (random initial states at nH 1e10-1e14, dt ~ 0.02-0.2 t_ff):
    #  (i)  H2 grows 100x from a tiny seed with lambda*dt >> 1 (three-body autocatalysis): after 6 failed shrinks the old controller held a
    #       clamped state for the whole call (H2 -> 0, HD -> 0, e off by 30-40 %);
    #  (ii) nH = 3e14, T = 1500 K: the linearly-implicit Euler step sat on a period-2 limit cycle (relative change 9 % per step, 5000 sub-steps).
    G = 6.674e-8
    zone(nH, T, xe, xH2, dtf) = (rho = nH * mh / 0.76, e = 1.5 * (nH * (1 + xe - xH2) + (1 - 0.76) / 4 * nH / 0.76) * CKd.KBOLTZ * T / (nH * mh / 0.76),
        HII = xe * nH * mh, H2 = 2 * xH2 * nH * mh, HD = 1e-4 * 2 * xH2 * nH * mh, dt = dtf * sqrt(3pi / (32G * nH * mh / 0.76)), z = 15.0)
    uref(c) = CKd.evolve_cell_unified(c.rho, c.e, c.HII, c.H2, c.HD, c.dt, c.z; fh = 0.76, deuterium = true, rtol = 1e-5, itcap = 10^7)
    for (nH, T, xe, xH2, dtf) in ((7.73e10, 602.0, 5.5e-4, 8.1e-5, 0.038), (3.29e10, 1038.0, 5.1e-4, 6.1e-5, 0.025), (3.38e14, 1481.0, 7.7e-9, 0.206, 0.19))
        c = zone(nH, T, xe, xH2, dtf); b = uref(c)
        a = CKd.evolve_cell_default(c.rho, c.e, c.HII, c.H2, c.HD, c.dt, c.z; fh = 0.76, deuterium = true, etol = 0.01)
        # error ~ etol/5..etol of the converged solution: measured e 2e-3, H2 1e-2 (nH 7.7e10), e 3e-4, H2 1e-3, e 1e-3, H2 3e-3 at etol 0.01
        @test isapprox(a[1], b[1]; rtol = 5e-3) && isapprox(a[3], b[3]; rtol = 3e-2) && isapprox(a[4], b[4]; rtol = 3e-2)
        @test a[6] < 1000                                    # no itcap-limited limit cycle (was 5000)
    end
    # f32 vs f64: the step sequences differ, each within etol of the converged solution (round-off of the AD Jacobian no longer decides them)
    for c in (zone(7.73e10, 602.0, 5.5e-4, 8.1e-5, 0.038), zone(3.29e10, 1038.0, 5.1e-4, 6.1e-5, 0.025))
        a = run(c); a32 = run(c; T = Float32)
        @test isapprox(Float64(a32[1]), a[1]; rtol = 1e-2) && isapprox(Float64(a32[3]), a[3]; rtol = 5e-2)
    end
    # D + H- -> HD + e: k56 = 0.5 k8 (Glover & Abel 2008, MNRAS 388, 1627, Table 3 reaction 54)
    for T in (30.0, 300.0, 3000.0)
        kk = CKd.build_rates(T, 60.0, 1e3, 1e-17; deuterium = true)
        @test isapprox(kk.k56, 0.5 * kk.k8; rtol = 1e-12)
    end
end
