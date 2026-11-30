# CPU us/cell and error of the default solver vs the unified f64 reference, per class, for several dtfrac; legacy = old default.
#   julia -t 1 --project=test benchmarks/default_speed.jl
using ChemistryKernels, Random, Printf, Statistics
const CK = ChemistryKernels
include("default_error.jl")   # synth, mkcell, run_ref, q, relerr (main guarded by PROGRAM_FILE)
function run_solver(cs; solver, dtfrac = 0.1)
    n = length(cs); out = Vector{NTuple{4,Float64}}(undef, n); t = 0.0
    for i in 1:n
        c = cs[i]
        r = Float32[c.rho]; e = Float32[c.e]; hh = Float32[c.HII]; mm = Float32[c.H2]; dd = Float32[c.HD]
        t0 = time_ns()
        CK.solve_chem_device!(r, e, hh, mm, dd; deuterium = true, a_value = 1 / (1 + c.z), dt = c.dt, density_units = 1.0, length_units = 1.0, time_units = 1.0,
                              hubble = 100h, Om = Om, OL = OL, fh = FH, dtfrac = dtfrac, etol = dtfrac, itcap = 5000, backend = :cpu, precision = Float32, solver = solver)
        t += time_ns() - t0
        out[i] = (Float64(e[1]), Float64(hh[1]), Float64(mm[1]), Float64(dd[1]))
    end
    return out, t / n / 1e3
end
function main()
    for (kind, dtyr) in ((:igm, 3.1e5), (:halo, 3.9e4), (:halo, 1.2e3), (:core, 1e2), (:core, 1.0))
        cs = synth(kind, 150, dtyr); rf = run_ref(cs)
        run_solver(cs[1:3]; solver = :subcycle); run_solver(cs[1:3]; solver = :legacy)
        println("ref done ", kind, " ", dtyr); flush(stdout)
        for (nm, s, f) in (("legacy", :legacy, 0.1), ("new e=0.02", :subcycle, 0.02), ("new e=0.01", :subcycle, 0.01))
            d, us = run_solver(cs; solver = s, dtfrac = f)
            er(k) = [(k == 4 && rf[i][4] <= 0) ? 0.0 : relerr(d[i][k], rf[i][k]) for i in eachindex(cs)]
            flush(stdout); @printf("%-5s dt=%.3g yr %-10s %8.1f us/cell | err med/p90/max  T %.1e/%.1e/%.1e  xe %.1e/%.1e/%.1e xH2 %.1e/%.1e/%.1e xHD %.1e/%.1e/%.1e\n", kind, dtyr, nm, us,
                    [f(er(k)) for k in 1:4 for f in (median, x -> q(x, 0.9), maximum)]...)
        end
    end
end
main()
