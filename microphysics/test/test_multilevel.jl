# Gates for the reference multi-level solver.  Stdlib only:  julia microphysics/test/test_multilevel.jl
using Test, Printf
include(joinpath(@__DIR__, "..", "src", "MultiLevel.jl"))
using .MultiLevel
const ML = MultiLevel

function two_level_ladder(E, g, A, k)
    N = 2
    Aij = zeros(2, 2); Aij[2, 1] = A
    p = ML.Partner(:H, Dict((2, 1) => ([1.0, 1.0e5], [log(k), log(k)])), "const")
    return ML.Ladder("2lev", [0, 1], [0.0, E], [1.0, g], Aij, Dict(:H => p), "synthetic")
end

@testset "two-level analytic limits" begin
    E, g, A, k = 128.4, 3.0, 5.4e-8, 1.5e-11
    L = two_level_ladder(E, g, A, k)
    for (T, Tc) in ((200.0, 62.0), (40.0, 62.0), (62.0, 62.0), (500.0, 85.0)), n in (1e-2, 1e3, 1e5, 1e9, 1e14)
        lam, _ = ML.net_cooling(L, T, Tc, (H = n,))
        ref = ML.two_level_exact(E, g, A, n * k, T, Tc)
        @test lam ≈ ref rtol = 1e-10 atol = 1e-14 * ML.KB_CGS * E * A * g * exp(-E / max(T, Tc))
    end
    # Tom's closed form with the actual n_l:  Lambda = E n_l A g C (e^-x - e^-y)/((1-e^-y)(C + A(1+eta)))
    T, Tc, n = 200.0, 62.0, 1e4
    C = n * k; x = E / T; y = E / Tc; eta = 1 / expm1(y)
    lam, pop = ML.net_cooling(L, T, Tc, (H = n,))
    tom = ML.KB_CGS * E * pop[1] * A * g * C * (exp(-x) - exp(-y)) / ((1 - exp(-y)) * (C + A * (1 + eta)))
    @test lam ≈ tom rtol = 1e-12
    # n << n_crit: exact -> E g C (e^-x - e^-y)/(1+g e^-y) ; subtraction form has no 1/(1+g e^-y)
    n = 1e-3; C = n * k
    lam, _ = ML.net_cooling(L, T, Tc, (H = n,))
    @test lam ≈ ML.KB_CGS * E * g * C * (exp(-x) - exp(-y)) / (1 + g * exp(-y)) rtol = 2e-6
    # n >> n_crit: exact -> E A g (e^-x - e^-y)/((1-e^-y)(1+g e^-x))
    n = 1e14; C = n * k
    lam, _ = ML.net_cooling(L, T, Tc, (H = n,))
    @test lam ≈ ML.KB_CGS * E * A * g * (exp(-x) - exp(-y)) / ((1 - exp(-y)) * (1 + g * exp(-x))) rtol = 1e-6
end

@testset "Lambda = 0 at T = Tc (HD, H2)" begin
    hd = ML.load_hd(Jmax = 8)
    h2p = ML.load_h2(parity = :para); h2o = ML.load_h2(parity = :ortho)
    for (name, L, dens) in (("HD", hd, n -> (H = n, He = 0.08n, oH2 = 1e-3n, pH2 = 3e-4n)),
                            ("H2p", h2p, n -> (H = n, He = 0.08n, pH2 = 1e-3n, oH2 = 3e-4n, Hp = 1e-5n)),
                            ("H2o", h2o, n -> (H = n, He = 0.08n, pH2 = 1e-3n, oH2 = 3e-4n, Hp = 1e-5n)))
        for Tc in (30.0, 62.0, 85.0, 400.0), n in (1e-2, 1e2, 1e5, 1e8, 1e12)
            lam, pop = ML.net_cooling(L, Tc, Tc, dens(n))
            # gross scale: sum of |terms|
            # gross radiative power scale at Tc: the n -> infinity Boltzmann emission rate
            @test abs(lam) <= 1e-13 * ML.lte_cooling(L, Tc)
        end
        # exact zero in 256-bit arithmetic (the algebra, not the roundoff)
        setprecision(BigFloat, 256) do
            lam, _ = ML.net_cooling(L, BigFloat(62), BigFloat(62), map(BigFloat, dens(1e5)))
            @test abs(lam) < 1e-60 * ML.lte_cooling(L, 62.0)
        end
    end
end

@testset "LTE limit (n -> inf, Tc -> 0)" begin
    for (name, L, dens) in (("HD", ML.load_hd(), n -> (H = n, He = 0.08n, oH2 = 1e-3n, pH2 = 3e-4n)),
                            ("H2p", ML.load_h2(parity = :para), n -> (H = n, He = 0.08n, pH2 = 1e-2n, oH2 = 3e-3n)))
        for T in (50.0, 100.0, 300.0, 1000.0)
            lam, _ = ML.net_cooling(L, T, 0.5, dens(1e18))
            @test lam ≈ ML.lte_cooling(L, T) rtol = 1e-6
        end
    end
end
println("test_multilevel.jl done")
