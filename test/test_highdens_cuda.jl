# CPU <-> CUDA kernel equivalence for the highdens physics (Float32, solve_chem_device!).
# Run manually under the GPU lock:  flock /zpool/nvme/data/tabel_scratch/gpu.lock julia --project=<env with CUDA> test/test_highdens_cuda.jl
using ChemistryKernels, Test
using CUDA
@testset "highdens CPU == CUDA (f32)" begin
    if !CUDA.functional()
        @info "CUDA not functional — skipped"; return
    end
    mh = ChemistryKernels.MH; G = 6.674e-8
    nHs = Float32.(10 .^ range(8, 16, length = 64))
    rho = nHs .* Float32(mh / 0.76)
    T0  = Float32.(range(600, 3000, length = 64))
    e0  = @. 1.5f0 * nHs * 1.3f0 * 1.38f-16 * T0 / rho
    h2  = @. 0.5f0 * rho * 0.76f0 * Float32(mod(1:64, 4) / 4 + 0.02)
    hii = @. 1f-9 * rho
    dt  = Float32(0.02 * sqrt(3pi / (32G * Float64(rho[32]))))
    kw = (; a_value = 0.05, dt, density_units = 1.0, length_units = 1.0, time_units = 1.0,
          dense = true, precision = Float32)
    for hd in (HighDensity(three_body = :abn02), HighDensity(three_body = :pss83, opacity = :ra04),
               HighDensity(three_body = :forrey13, opacity = :jeans, Lmax = 1e14))
        c = (copy(e0), copy(hii), copy(h2)); g = map(CuArray, (copy(e0), copy(hii), copy(h2)))
        ChemistryKernels.solve_chem_device!(rho, c[1], c[2], c[3]; backend = :cpu, highdens = hd, kw...)
        ChemistryKernels.solve_chem_device!(CuArray(rho), g[1], g[2], g[3]; backend = :cuda, highdens = hd, kw...)
        ge, gh, gm = Array.(g)
        de = abs.(ge .- c[1]) ./ c[1]; dm = abs.(gm .- c[3]) ./ rho
        @info "hd" hd maxe = maximum(de) p90e = sort(de)[58] maxm = maximum(dm) argmaxe = argmax(de)
        # The former 1.7 % outlier (cell 41, n_H = 1.2e13) was an algorithmic round-off amplifier, fixed in
        # evolve_cell (dense: pair stiffness judged over the full macro sub-step, see subcycle.jl).  What is left is
        # Float32 round-off amplified ~1e3 by the Saha closure's d f_H2/d T in the f_H2 ~ 0.3 cells (observed
        # worst 4e-4 in e, 1.2e-3 in the H2 fraction); the bulk agrees to ~3e-5.
        @test sort(de)[58] < 1e-4 && maximum(de) < 1e-3
        @test sort(dm)[58] < 1e-4 && maximum(dm) < 2e-3
    end
    # the option changes the answer (guard against a silently ignored kwarg)
    a = (copy(e0), copy(hii), copy(h2)); b = (copy(e0), copy(hii), copy(h2))
    ChemistryKernels.solve_chem_device!(rho, a[1], a[2], a[3]; backend = :cpu, kw...)
    ChemistryKernels.solve_chem_device!(rho, b[1], b[2], b[3]; backend = :cpu, highdens = HighDensity(three_body = :fh07), kw...)
    @test maximum(abs.(a[1] .- b[1]) ./ a[1]) > 1e-3
end
