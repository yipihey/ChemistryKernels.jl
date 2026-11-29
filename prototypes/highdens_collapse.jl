# One-zone free-fall primordial collapse (Omukai 2000 / Yoshida+ 2006 / Turk+ 2011 style):
# dρ/dt = ρ/t_ff, t_ff = sqrt(3π/(32 G ρ)), adiabatic compression (P/ρ) dlnρ + chemistry
# and cooling from `evolve_cell` (dense=Val(true)).  CPU, Float64 (or Float32).
using ChemistryKernels
const CK = ChemistryKernels

"""
    collapse_track(; n0=1.0, n1=1e16, T0=300.0, z=19.0, fh=0.76, xe0=2e-4, xH2_0=1e-3,
                    dlnrho=0.01, highdens=nothing, deuterium=false, R=Float64, dense=true)
-> NamedTuple of vectors (n, T, xH2, xHII, xHD, rho, e)
n = n_H nuclei = fh ρ/m_H.
"""
function collapse_track(; n0 = 1.0, n1 = 1e16, T0 = 300.0, z = 19.0, fh = 0.76, xe0 = 2e-4,
                          xH2_0 = 1e-3, xHD0 = 0.0, dlnrho = 0.01, highdens = nothing,
                          deuterium = false, R = Float64, dense = true, stride = 20,
                          itcap = 20000)
    mh = CK.MH; kB = CK.KBOLTZ; G = CK.GRAVCONST
    rho = R(n0 * mh / fh)
    nH = fh * rho / mh
    yHII = nH * xe0; yH2 = nH * xH2_0 / 2          # H2 molecules; mass-density = 2*yH2*mh
    yHD  = deuterium ? R(xHD0) * nH : zero(R)
    nHe = (1 - fh) / 4 * rho / mh
    # initial e from T0 (gas_temperature inversion by one fixed point)
    nHI = nH - yHII - 2yH2
    ntot = nHI + yHII + yH2 + nHe + yHII
    e = R(1.5 * ntot * kB * T0 / rho)
    HII_m = R(yHII * mh); H2I_m = R(2yH2 * mh); HD_m = R(3yHD * mh)
    out = (n = Float64[], T = Float64[], xH2 = Float64[], xHII = Float64[], xHD = Float64[],
           rho = Float64[], e = Float64[], tff = Float64[])
    it = 0
    while rho * fh / mh < n1
        tff = sqrt(3 * pi / (32 * G * rho))
        dt = dlnrho * tff
        # chemistry + cooling over dt at fixed rho (operator split) ...
        e, HII_m, H2I_m, HD_m, _ = CK.evolve_cell(rho, e, HII_m, H2I_m, HD_m, R(dt), z;
              deuterium = deuterium, dense = Val(dense), highdens = highdens,
              itcap = itcap, dtfrac = 0.1)
        # ... then compression (isobaric heating of dlnρ): de = (P/ρ) dlnρ, P/ρ from T
        nHI = nH - HII_m / mh - H2I_m / mh
        yH2n = H2I_m / mh / 2
        ntot = max(nHI, 0) + HII_m / mh + yH2n + nHe + HII_m / mh
        T = CK._temperature_dense(rho, e, max(nHI, 0) + HII_m / mh + nHe + HII_m / mh, yH2n)
        e += kB * T * ntot / rho * dlnrho
        e = R(e)                                  # keep the whole track in precision R (Float64 host arithmetic would promote)
        rho = R(rho * exp(dlnrho)); nH = fh * rho / mh
        # compression conserves mass fractions; renormalise species mass densities
        s = R(exp(dlnrho)); HII_m = R(HII_m * s); H2I_m = R(H2I_m * s); HD_m = R(HD_m * s)
        it += 1
        if it % stride == 0
            push!(out.n, nH); push!(out.T, T); push!(out.xH2, H2I_m / mh / nH)
            push!(out.xHII, HII_m / mh / nH); push!(out.xHD, HD_m / mh / nH)
            push!(out.rho, rho); push!(out.e, e); push!(out.tff, tff)
        end
    end
    return out
end
