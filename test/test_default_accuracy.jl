# Default solver accuracy (solver-acc): h (atomic H) is a stiff STATE variable, the energy error is controlled per sub-step at etol/_FULL_EFAC,
# |Delta ln e| per sub-step is Jacobian-limited, and the Jacobian is refreshed on state change.  Float32 at the default tolerance against a
# Float64 etol = 1e-4 run, for a hot ionised cooling cell, cold molecular cores up to 1e13, and CPU f32 vs f64 at production-like dt.
using Test, ChemistryKernels
const CKa = ChemistryKernels
@testset "default solver: accuracy of the T history (h state, ln e controller)" begin
    mh = CKa.MH; fh = 0.76
    function run(::Type{R}, nH, T0, xe, xH2, dt; etol = 0.02) where {R}
        rho = nH * mh / fh; nHe = (1 - fh) / 4 * rho / mh
        e = 1.5 * (nH * (1 + xe - xH2) + nHe) * 1.38e-16 * T0 / rho
        r = CKa.evolve_cell_default(R(rho), R(e), R(xe * nH * mh), R(2 * xH2 * nH * mh), zero(R), R(dt), R(15.0); fh = R(fh), etol = R(etol), itcap = 10^6)
        h = Float64(rho * fh) - Float64(r[2]) - Float64(r[3])
        Tm = Float64(r[1]) * rho * (2 / 3) / (1.38e-16 * (Float64(r[2]) / mh + Float64(r[3]) / mh / 2 + nHe + max(h, 0.0) / mh))
        return (T = Tm, steps = r[6], ttot = Float64(r[5]), dt = dt)
    end
    cells = ((899.0, 1.964238e6, 0.51, 3.7e-4, 1e10, 2e-3),     # hot, ionised, cools/relaxes within dt (was 58 steps and 8.5 % off in the h = H - x - y form at tight etol)
             (1.43e10, 43.0, 1.2e-5, 7.9e-6, 1e10, 1e-2),      # molecular core: 3-body H2 formation heating vs cooling
             (7.0e10, 120.0, 1e-4, 3e-4, 1e9, 1e-2),
             (9.0e12, 100.0, 1e-4, 6e-4, 1e10, 2e-2))
    for (nH, T0, xe, xH2, dt, tol) in cells
        ref = run(Float64, nH, T0, xe, xH2, dt; etol = 1e-4)
        for R in (Float64, Float32)
            r = run(R, nH, T0, xe, xH2, dt)
            @test r.ttot >= 0.999 * dt                         # the call integrated the whole interval
            @test abs(r.T / ref.T - 1) < tol
        end
    end
end
