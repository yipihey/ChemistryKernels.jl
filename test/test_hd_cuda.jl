# CPU <-> CUDA parity of the default solver with deuterium and the tabulated H2/HD cooling (EmissionKernels level tables on the device).
# Run manually under the GPU lock (short slot):
#   flock /zpool/nvme/data/tabel_scratch/gpu.lock numactl --cpunodebind=6 --preferred=6 julia --project=<env with CUDA> test/test_hd_cuda.jl
using ChemistryKernels, Test, Random
using CUDA
@testset "HD tables: CPU == CUDA (f32, deuterium)" begin
    CUDA.functional() || (@info "CUDA not functional - skipped"; return)
    mh = ChemistryKernels.MH; G = 6.674e-8; fh = 0.76; rng = MersenneTwister(11); n = 256
    u(a, b) = 10 .^ (a .+ (b - a) .* rand(rng, n))
    for (lo, hi) in ((4, 7), (7, 10))
        nH = u(lo, hi); T = u(log10(25.0), log10(400.0)); xe = u(-6, -4); xH2 = u(-3.5, -2); fHD = u(-9, -7)
        rho = nH .* (mh / fh); nHe = (1 - fh) / 4 .* rho ./ mh
        e = @. 1.5 * (nH * (1 + xe - xH2) + nHe) * 1.38e-16 * T / rho
        dt = 0.02 * sqrt(3pi / (32G * sort(rho)[n ÷ 2]))
        hii = xe .* nH .* mh; h2 = 2 .* xH2 .* nH .* mh; hdd = fHD .* nH .* mh
        kw = (; a_value = 1 / 22.8, dt, density_units = 1.0, length_units = 1.0, time_units = 1.0, deuterium = true)
        r32 = Float32.(rho); c = (Float32.(e), Float32.(hii), Float32.(h2), Float32.(hdd))
        g = map(CuArray, c)
        ChemistryKernels.solve_chem_device!(r32, c[1], c[2], c[3], c[4]; backend = :cpu, precision = Float32, kw...)
        ChemistryKernels.solve_chem_device!(CuArray(r32), g[1], g[2], g[3], g[4]; backend = :cuda, precision = Float32, kw...)
        ge, gh, gm, gd = Array.(g)
        de = abs.(ge .- c[1]) ./ c[1]; dh2 = abs.(gm .- c[3]) ./ (rho .* fh); dhd = abs.(gd .- c[4]) ./ max.(c[4], 1f-30)
        @info "n_H 1e$lo-1e$hi" e_max = maximum(de) e_p99 = sort(de)[253] h2_max = maximum(dh2) hd_p99 = sort(dhd)[253]
        @test sort(de)[253] < 2e-3 && maximum(de) < 2e-2
        @test sort(dhd)[253] < 2e-2
    end
end
