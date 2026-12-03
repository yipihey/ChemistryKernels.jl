# D chemistry: detailed balance of the neutral exchange pair, D/H seed, D nuclei bookkeeping.
using Test
using ChemistryKernels
import EmissionKernels
const CKd = ChemistryKernels
@isdefined(MultiLevel) || include(joinpath(dirname(pathof(EmissionKernels)), "..", "ref", "MultiLevel.jl"))
ML = MultiLevel

@testset "k54/k55: detailed balance with the exact equilibrium constant" begin
    hd = ML.load_hd(Jmax = 8)
    h2p = ML.load_h2(parity = :para, vmax = 2, Jmax = 21, Emax = 4e4); h2o = ML.load_h2(parity = :ortho, vmax = 2, Jmax = 21, Emax = 4e4)
    E1 = 118.4869 * ML.CM_TO_K
    Z2(T) = sum(h2p.g[i] * exp(-h2p.E[i] / T) for i in eachindex(h2p.E)) + exp(-E1 / T) * sum(h2o.g[i] * exp(-h2o.E[i] / T) for i in eachindex(h2o.E))
    ZH(T) = sum(hd.g[i] * exp(-hd.E[i] / T) for i in eachindex(hd.E))
    MP = 1.007276467; MD = 2.013553213; mfac = ((MP + MD) * MP / (2MP * MD))^1.5
    Keq(T) = 4 * mfac * ZH(T) / Z2(T) * exp(412.0 / T)          # [HD][H]/([H2][D]),  Delta H0/R = 412 K (Galli & Palla 2002)
    for T in (30.0, 100.0, 200.0, 300.0, 500.0, 1000.0, 2000.0, 4000.0)
        @test isapprox(CKd.k54(T) / CKd.k55(T), Keq(T); rtol = 0.03)
    end
    @test CKd.k55(0.0) == 0.0 && CKd.k55(1.0f0) isa Float32
end

@testset "D/H seed = Cooke et al. 2018" begin
    @test CKd.DTOH_NUMBER == 2.527e-5                         # 2018ApJ...855..102C (refereed): (D/H)_P = (2.527 +- 0.030)e-5
    @test CKd.DTOH_SEED == 2 * CKd.DTOH_NUMBER
end
