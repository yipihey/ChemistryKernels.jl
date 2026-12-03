# Production regression (L28j): a device kernel must survive garbage cells (Inf/NaN/negative/zero density, energy, species in
# vacuum or ghost zones) and the z = 200-1000 regime (T_CMB = 548-2728 K).  Non-finite cells return non-finite values; the other
# cells of the same launch are unaffected.
using Test
using ChemistryKernels
const CKg = ChemistryKernels
@testset "garbage cells do not throw; neighbours unaffected; z = 200-1000" begin
    mh = Float32(CKg.MH)
    for z in (200.0, 400.0, 1000.0)
        nH = Float32(0.2 * ((1 + z) / 201)^3); rho0 = nH * mh / 0.76f0
        Tc = 2.725 * (1 + z)
        good = (rho0, Float32(1.5 * 1.2 * nH * 1.38e-16 * 0.9 * Tc / rho0), 3.4f-4 * nH * mh, 1f-6 * nH * mh, 1f-9 * nH * mh)
        cells = Any[good]
        for k in 1:5, bad in (Float32(NaN), Float32(Inf), -1f-20, 0f0)
            c = collect(good); c[k] = bad; push!(cells, Tuple(c))
        end
        push!(cells, good)
        n = length(cells)
        rho = Float32[c[1] for c in cells]; e = Float32[c[2] for c in cells]; h = Float32[c[3] for c in cells]
        m = Float32[c[4] for c in cells]; d = Float32[c[5] for c in cells]
        CKg.solve_chem_device!(rho, e, h, m, d; deuterium = true, a_value = 1 / (1 + z), dt = 1.0e13, density_units = 1.0,
                               length_units = 1.0, time_units = 1.0, hubble = 67.66, Om = 0.3085, OL = 0.6915,
                               hubble_expansion = true, adot_over_a = Float32(1e-15), backend = :cpu, precision = Float32)
        @test isfinite(e[1]) && e[1] > 0 && e[1] == e[n]                 # the two valid cells agree bit-for-bit
        @test h[1] == h[n] && m[1] == m[n] && d[1] == d[n]
    end
end
