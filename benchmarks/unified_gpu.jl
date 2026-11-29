# GPU throughput: solve_chem_device! old (dense+highdens / default) vs solver = :unified on realistic batches (Float32).
# flock /zpool/nvme/data/tabel_scratch/gpu.lock julia --project=<env with CUDA> benchmarks/unified_gpu.jl [ncell]
using ChemistryKernels, CUDA, Random, Printf
const CK = ChemistryKernels
include(joinpath(@__DIR__, "unified_vs_subcycle.jl"))   # cells(kind, n)
n = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 32768
for kind in (:igm, :halo, :core)
    cs = cells(kind, n)
    rho = Float32[c.rho for c in cs]; e0 = Float32[c.e for c in cs]; hii = Float32[c.HII for c in cs]; h2 = Float32[c.H2 for c in cs]
    dt = sort([c.dt for c in cs])[n ÷ 2]; z = cs[1].z
    kw = (; a_value = 1 / (1 + z), dt, density_units = 1.0, length_units = 1.0, time_units = 1.0, backend = :cuda, precision = Float32)
    function timeit(name; extra...)
        r = CuArray(rho)
        best = Inf; res = nothing
        for rep in 1:3
            e = CuArray(e0); a = CuArray(hii); b = CuArray(h2)
            CUDA.synchronize()
            t = CUDA.@elapsed CK.solve_chem_device!(r, e, a, b; kw..., extra...)
            rep > 1 && (best = min(best, t)); res = (Array(e), Array(b))
        end
        @printf("  %-28s %10.2f ms  (%8.3f us/cell)\n", name, best * 1e3, best / n * 1e6)
        return res
    end
    @printf("== %s: %d cells, dt = %.3e s\n", kind, n, dt)
    timeit("old default")
    timeit("old dense+highdens"; dense = true, highdens = CK.HighDensity())
    ru = timeit("unified rtol 1e-3"; solver = :unified, rtol = 1e-3)
    timeit("unified rtol 1e-2"; solver = :unified, rtol = 1e-2)
end
