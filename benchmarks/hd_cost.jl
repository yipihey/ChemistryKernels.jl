# Cost per cell of the default solver in the HD regime (deuterium, Float32, CPU, one thread): µs per solve_chem_device! cell.
#   julia -t 1 --project=test benchmarks/hd_cost.jl
using ChemistryKernels, Random, Printf
const CK = ChemistryKernels
mh = CK.MH; G = 6.674e-8; fh = 0.76; rng = MersenneTwister(3); n = 4096
u(a, b) = 10 .^ (a .+ (b - a) .* rand(rng, n))
for (nm, lo, hi) in (("n_H 1e4-1e7", 4, 7), ("n_H 1e7-1e10", 7, 10))
    nH = u(lo, hi); T = u(log10(30.0), log10(400.0)); xe = u(-6, -4); xH2 = u(-3.5, -2); fHD = u(-9, -7)
    rho = nH .* (mh / fh); nHe = (1 - fh) / 4 .* rho ./ mh
    e0 = @. 1.5 * (nH * (1 + xe - xH2) + nHe) * 1.38e-16 * T / rho
    dt = 0.02 * sqrt(3pi / (32G * sort(rho)[n ÷ 2]))
    kw = (; a_value = 1 / 22.8, dt, density_units = 1.0, length_units = 1.0, time_units = 1.0, deuterium = true, backend = :cpu, precision = Float32)
    best = Inf
    for rep in 1:4
        r = Float32.(rho); e = Float32.(e0); hh = Float32.(xe .* nH .* mh); h2 = Float32.(2 .* xH2 .* nH .* mh); hdd = Float32.(fHD .* nH .* mh)
        t = @elapsed CK.solve_chem_device!(r, e, hh, h2, hdd; kw...)
        rep > 1 && (best = min(best, t))
    end
    @printf("%-14s %.1f us / cell (best of 3, n = %d)\n", nm, 1e6 * best / n, n)
end
