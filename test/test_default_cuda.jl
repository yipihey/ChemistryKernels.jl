# CPU <-> CUDA equivalence of the default solver (Float32, solve_chem_device!) and Float32 vs Float64.
# Run manually under the GPU lock:
#   flock /zpool/nvme/data/tabel_scratch/gpu.lock julia --project=<env with CUDA> test/test_unified_cuda.jl
using ChemistryKernels, Test, Random
using CUDA
@testset "default CPU == CUDA (f32) and f32 == f64" begin
    if !CUDA.functional()
        @info "CUDA not functional — skipped"; return
    end
    mh = ChemistryKernels.MH; G = 6.674e-8; fh = 0.76
    rng = MersenneTwister(7)
    for (kind, lo, hi, frac, Tl, Th, xel, xeh, xHl, xHh) in
            ((:igm, -3, 0, 0.05, 1.0, 3.6, -4, -2, -9, -5), (:halo, 0, 4, 0.05, 2.7, 4.0, -4, -1.5, -6, -3),
             (:core, 8, 16, 0.01, 2.9, 3.5, -12, -8, -2, log10(0.45)))
        n = 256
        u(a, b) = 10 .^ (a .+ (b - a) .* rand(rng, n))
        nH = u(lo, hi); T = u(Tl, Th); xe = u(xel, xeh); xH2 = u(xHl, xHh)
        rho = nH .* (mh / fh); nHe = (1 - fh) / 4 .* rho ./ mh
        e = @. 1.5 * (nH * (1 + xe - xH2) + nHe) * 1.38e-16 * T / rho
        dt = frac * sqrt(3pi / (32G * rho[1]))   # one dt per class: scale densities to the first cell's t_ff? use per-class median
        dt = frac * sqrt(3pi / (32G * sort(rho)[n ÷ 2]))
        hii = xe .* nH .* mh; h2 = 2 .* xH2 .* nH .* mh
        kw = (; a_value = 1 / 16.0, dt, density_units = 1.0, length_units = 1.0, time_units = 1.0)
        r32 = Float32.(rho); c = (Float32.(e), Float32.(hii), Float32.(h2)); g = map(CuArray, (Float32.(e), Float32.(hii), Float32.(h2)))
        ChemistryKernels.solve_chem_device!(r32, c[1], c[2], c[3]; backend = :cpu, precision = Float32, kw...)
        ChemistryKernels.solve_chem_device!(CuArray(r32), g[1], g[2], g[3]; backend = :cuda, precision = Float32, kw...)
        ref = (copy(e), copy(hii), copy(h2))
        ChemistryKernels.solve_chem_device!(rho, ref[1], ref[2], ref[3]; backend = :cpu, precision = Float64, kw...)
        ge, gh, gm = Array.(g)
        dec = abs.(ge .- c[1]) ./ c[1]; dmc = abs.(gm .- c[3]) ./ (rho .* fh)
        def = abs.(c[1] .- ref[1]) ./ ref[1]; dmf = abs.(c[3] .- ref[3]) ./ (rho .* fh)
        @info "$kind" cpu_vs_cuda_e_max = maximum(dec) p99 = sort(dec)[253] h2_max = maximum(dmc) f32_vs_f64_e_max = maximum(def) p99f = sort(def)[253] h2f = maximum(dmf)
        # igm/halo: CPU == CUDA to 4e-7 / 4e-5, f32 == f64 to 1e-5 / 1e-4.  The core batch uses ONE dt for 8 decades of density
        # (dt = 0.01 t_ff of the median cell, i.e. up to ~1 t_ff for the densest cells) in the LTE-stiff regime, where the
        # final state is the root of a steeply T-dependent equilibrium (d ln x_H2 / d ln T ~ 80): rtol = 1e-3 sets the accuracy
        # (~2 rtol vs the converged solution in f32 and f64 alike) and f32 round-off sits on top.
        tol = (2e-2, 1e-1, 5e-2)
        @test sort(dec)[253] < tol[1] && maximum(dec) < tol[2]
        @test sort(def)[253] < tol[3]
    end
end


# deuterium kernel (HDI carried): CPU == CUDA for the halo and core classes
@testset "default CPU == CUDA with deuterium" begin
    CUDA.functional() || return
    mh = ChemistryKernels.MH; G = 6.674e-8; fh = 0.76; rng = MersenneTwister(11); n = 256
    for (lo, hi, frac, Tl, Th) in ((0, 4, 0.01, 2.7, 4.0), (6, 12, 0.005, 2.5, 3.3))
        u(a, b) = 10 .^ (a .+ (b - a) .* rand(rng, n))
        nH = u(lo, hi); T = u(Tl, Th); xe = u(-6, -3); xH2 = u(-5, -3)
        rho = nH .* (mh / fh); nHe = (1 - fh) / 4 .* rho ./ mh
        e = @. 1.5 * (nH * (1 + xe - xH2) + nHe) * 1.38e-16 * T / rho
        dt = frac * sqrt(3pi / (32G * sort(rho)[n ÷ 2]))
        hii = xe .* nH .* mh; h2 = 2 .* xH2 .* nH .* mh; hd = 1e-4 .* h2
        kw = (; a_value = 1 / 16.0, dt, density_units = 1.0, length_units = 1.0, time_units = 1.0, deuterium = true)
        r32 = Float32.(rho); c = map(x -> Float32.(x), (e, hii, h2, hd)); g = map(CuArray, c)
        ChemistryKernels.solve_chem_device!(r32, c...; backend = :cpu, precision = Float32, kw...)
        ChemistryKernels.solve_chem_device!(CuArray(r32), g...; backend = :cuda, precision = Float32, kw...)
        ge, _, _, gd = Array.(g)
        dec = abs.(ge .- c[1]) ./ c[1]; ddc = abs.(gd .- c[4]) ./ max.(c[4], 1f-30)
        @info "D class" cpu_vs_cuda_e_max = maximum(dec) p99 = sort(dec)[253] hd_p99 = sort(ddc)[253]
        @test sort(dec)[253] < (lo >= 6 ? 0.1 : 2e-2) && sort(ddc)[253] < (lo >= 6 ? 0.2 : 5e-2)   # dense class: f32 LTE-stiff, round-off amplified
    end
end

# speed per class, GPU (one launch of 32768 cells, mean of 3 after warm-up) and CPU (1 thread, 2000 cells), default vs legacy
@testset "default speed" begin
    CUDA.functional() || return
    mh = ChemistryKernels.MH; G = 6.674e-8; fh = 0.76; rng = MersenneTwister(3)
    for (kind, lo, hi, frac, Tl, Th, xel, xeh, xHl, xHh) in
            ((:igm, -3, 0, 0.05, 1.0, 3.6, -4, -2, -9, -5), (:halo, 0, 4, 0.05, 2.7, 4.0, -4, -1.5, -6, -3),
             (:core, 8, 16, 0.01, 2.9, 3.5, -12, -8, -2, log10(0.45)))
        n = 32768
        u(a, b) = 10 .^ (a .+ (b - a) .* rand(rng, n))
        nH = u(lo, hi); T = u(Tl, Th); xe = u(xel, xeh); xH2 = u(xHl, xHh)
        rho = nH .* (mh / fh); nHe = (1 - fh) / 4 .* rho ./ mh
        e = @. 1.5 * (nH * (1 + xe - xH2) + nHe) * 1.38e-16 * T / rho
        dt = frac * sqrt(3pi / (32G * sort(rho)[n ÷ 2]))
        hii = xe .* nH .* mh; h2 = 2 .* xH2 .* nH .* mh
        for solver in (:legacy, :subcycle)
            kw = (; a_value = 1 / 16.0, dt, density_units = 1.0, length_units = 1.0, time_units = 1.0, solver)
            r = CuArray(Float32.(rho)); ge = CuArray(Float32.(e)); gh = CuArray(Float32.(hii)); gm = CuArray(Float32.(h2))
            ChemistryKernels.solve_chem_device!(r, copy(ge), copy(gh), copy(gm); backend = :cuda, precision = Float32, kw...)
            ts = Float64[]
            for _ in 1:3
                a, b, c2 = copy(ge), copy(gh), copy(gm); CUDA.synchronize()
                push!(ts, @elapsed ChemistryKernels.solve_chem_device!(r, a, b, c2; backend = :cuda, precision = Float32, kw...))
            end
            m = 2000; cr = Float32.(rho[1:m]); ce = Float32.(e[1:m]); ch = Float32.(hii[1:m]); cm = Float32.(h2[1:m])
            ChemistryKernels.solve_chem_device!(cr, copy(ce), copy(ch), copy(cm); backend = :cpu, precision = Float32, kw...)
            tc = @elapsed ChemistryKernels.solve_chem_device!(cr, copy(ce), copy(ch), copy(cm); backend = :cpu, precision = Float32, kw...)
            @info "speed" kind solver gpu_ms = 1e3 * minimum(ts) cpu_us_per_cell = 1e6 * tc / m
        end
    end
end
