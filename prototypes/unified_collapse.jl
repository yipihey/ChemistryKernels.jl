# One-zone free fall n_H = n0 -> n1 with the unified solver vs the regime-switched subcycler.
# usage: include; collapse_track_u(solver=:unified|:old, R=Float64|Float32, highdens=HighDensity(...))
using ChemistryKernels
const CK = ChemistryKernels

function collapse_track_u(; solver = :unified, n0 = 1.0, n1 = 1e16, T0 = 300.0, z = 19.0, fh = 0.76,
                            xe0 = 2e-4, xH2_0 = 1e-3, dlnrho = 0.01, highdens = CK.HighDensity(),
                            R = Float64, stride = 20, rtol = 1e-3, itcap = 20000, deuterium = false, xHD0 = 0.0, capture = nothing)
    mh = CK.MH; kB = CK.KBOLTZ; G = CK.GRAVCONST
    rho = R(n0 * mh / fh); nH = fh * rho / mh
    yHII = nH * xe0; yH2 = nH * xH2_0 / 2
    nHe = (1 - fh) / 4 * rho / mh
    nHI = nH - yHII - 2yH2
    e = R(1.5 * (nHI + 2yHII + yH2 + nHe) * kB * T0 / rho)
    HII_m = R(yHII * mh); H2I_m = R(2yH2 * mh); HD_m = R(3 * xHD0 * nH * mh)
    out = (n = Float64[], T = Float64[], xH2 = Float64[], xHII = Float64[], rho = Float64[], e = Float64[],
           nsub = Int[])
    it = 0; nsub = 0
    while rho * fh / mh < n1
        tff = sqrt(3 * pi / (32 * G * rho)); dt = dlnrho * tff
        if solver === :unified
            r = CK.evolve_cell_unified(rho, e, HII_m, H2I_m, HD_m, R(dt), z; highdens = highdens,
                                       deuterium = deuterium, rtol = rtol, itcap = itcap, diagnostics = Val(true))
            e, HII_m, H2I_m, HD_m = r.e, r.HII_m, r.H2I_m, r.HDI_m; nsub += r.iterations
        else
            e, HII_m, H2I_m, HD_m, _ = CK.evolve_cell(rho, e, HII_m, H2I_m, HD_m, R(dt), z; deuterium = deuterium,
                  dense = Val(true), highdens = highdens, itcap = itcap, dtfrac = 0.1)
        end
        nHI = max(nH - HII_m / mh - H2I_m / mh, 0); yH2n = H2I_m / mh / 2
        ntot = nHI + 2HII_m / mh + yH2n + nHe
        T = CK._temperature_dense(rho, e, nHI + 2HII_m / mh + nHe, yH2n)
        e += kB * T * ntot / rho * dlnrho; e = R(e)
        rho = R(rho * exp(dlnrho)); nH = fh * rho / mh
        s = R(exp(dlnrho)); HII_m = R(HII_m * s); H2I_m = R(H2I_m * s); HD_m = R(HD_m * s)
        it += 1
        if it % stride == 0
            push!(out.n, nH); push!(out.T, T); push!(out.xH2, H2I_m / mh / nH); push!(out.xHII, HII_m / mh / nH)
            push!(out.rho, rho); push!(out.e, e); push!(out.nsub, nsub); nsub = 0
        end
    end
    capture === nothing || (capture[] = (rho, e, HII_m, H2I_m, HD_m))
    return out
end
