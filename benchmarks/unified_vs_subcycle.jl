# Speed + accuracy of evolve_cell_unified vs the regime-switched evolve_cell on realistic cell batches.
# julia --project=test benchmarks/unified_vs_subcycle.jl [ncell]
using ChemistryKernels, Random, Printf
const CK = ChemistryKernels
const mh = CK.MH; const kB = CK.KBOLTZ; const fh = 0.76; const G = 6.674e-8
function cells(kind, n; rng = MersenneTwister(1))
    out = NamedTuple[]
    for _ in 1:n
        u(a, b) = 10^(a + (b - a) * rand(rng))
        if kind === :igm
            nH = u(-3, 0); T = u(1, 3.6); xe = u(-4, -2); xH2 = u(-9, -5); z = 15.0; fr = 0.05
        elseif kind === :halo
            nH = u(0, 4); T = u(2.7, 4); xe = u(-4, -1.5); xH2 = u(-6, -3); z = 19.0; fr = 0.05
        else
            nH = u(8, 16); T = u(2.9, 3.5); xe = u(-12, -8); xH2 = u(-2, log10(0.45)); z = 19.0; fr = 0.01
        end
        rho = nH * mh / fh; nHe = (1 - fh) / 4 * rho / mh
        e = 1.5 * (nH * (1 + xe - xH2) + nHe) * kB * T / rho
        tff = sqrt(3pi / (32G * rho))
        push!(out, (; rho, e, HII = xe * nH * mh, H2 = 2xH2 * nH * mh, dt = fr * tff, z))
    end
    return out
end
run_old(c, R; dense) = (r = dense ?
    CK.evolve_cell(R(c.rho), R(c.e), R(c.HII), R(c.H2), zero(R), R(c.dt), R(c.z); dense = Val(true), highdens = CK.HighDensity(), itcap = 100000) :
    CK.evolve_cell(R(c.rho), R(c.e), R(c.HII), R(c.H2), zero(R), R(c.dt), R(c.z); itcap = 100000); (r[1], r[2], r[3]))
run_new(c, R; rtol = 1e-3) = (r = CK.evolve_cell_unified(R(c.rho), R(c.e), R(c.HII), R(c.H2), zero(R), R(c.dt), R(c.z); rtol = rtol, itcap = 100000); (r[1], r[2], r[3]))
function bench(f, cs, R)
    f(cs[1], R); GC.gc()
    t = @elapsed (for c in cs; f(c, R); end)
    return t / length(cs) * 1e6   # us / cell
end
function err(ref, x, cs)       # relative error in e and absolute error in x_H2 (fraction of H nuclei)
    de = [abs(x[i][1] / ref[i][1] - 1) for i in eachindex(cs)]
    dh = [abs(x[i][3] - ref[i][3]) / (cs[i].rho * fh) for i in eachindex(cs)]
    return (median(de), maximum(de), median(dh), maximum(dh))
end
median(v) = sort(v)[(length(v) + 1) ÷ 2]
if abspath(PROGRAM_FILE) == @__FILE__
ncell = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 300
for kind in (:igm, :halo, :core)
    cs = cells(kind, ncell)
    ref = [run_new(c, Float64; rtol = 1e-6) for c in cs]
    @printf("== %s (%d cells, Float32 CPU, single thread)\n", kind, ncell)
    for (name, f) in (("old_default", (c, R) -> run_old(c, R; dense = false)), ("old_dense_highdens", (c, R) -> run_old(c, R; dense = true)),
                      ("unified_rtol1e-3", (c, R) -> run_new(c, R; rtol = 1e-3)), ("unified_rtol1e-2", (c, R) -> run_new(c, R; rtol = 1e-2)))
        us = bench(f, cs, Float32)
        x = [f(c, Float32) for c in cs]
        e = err(ref, x, cs)
        @printf("  %-20s %9.1f us/cell   err vs unified(1e-6,f64): e med %.1e max %.1e | xH2 med %.1e max %.1e\n", name, us, e...)
    end
end
end
