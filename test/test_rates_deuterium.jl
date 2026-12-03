using ChemistryKernels, KernelAbstractions, Test
try; @eval using Metal; catch; end
include(joinpath(@__DIR__, "oracle.jl")); using .ChemOracle
include(joinpath(@__DIR__, "harness.jl"))
module UnitDeut
  using ChemistryKernels, KernelAbstractions
  using ChemistryKernels: MH, TEV_PER_K
  include(joinpath(@__DIR__, "..", "src", "rates_deuterium.jl"))
end
ChemOracle.set_flags!(); Ts = ChemOracle.tgrid()

@testset "rates_deuterium vs grackle" begin
  for rn in ("k50","k51","k52","k53","k54","k55","k56")
    Tall = collect(Ts)
    refall = [ChemOracle.rate(rn, t) for t in Tall]
    # k56 (D + H- -> HD + e) = 0.5 x the H + H- rate k8 (Glover & Abel 2008, MNRAS 388, 1627, Table 3 reaction 54: k54 = 0.5 k2, uniform
    # branching of the heteronuclear channel).  Grackle's k56 is the full k8 (factor-2 convention difference by design).
    rn == "k56" && (refall = 0.5 .* refall)
    # Grackle's k55=1.08e-22 branch is a numerical sentinel, not the
    # Shavitt/Galli-Palla fit. Compare the shared fit above its 200 K boundary.
    keep = if rn == "k50"
      findall(>(0.0), refall)
    elseif rn == "k55"
      Int[]                      # k55 now follows from k54 by detailed balance (test_detailed_balance.jl), not Grackle/Shavitt
    else
      eachindex(Tall)
    end
    isempty(keep) || check_scalar_kernel(rn, getfield(UnitDeut, Symbol(rn, "_grid")),
                        refall[keep], Tall[keep])
  end
end
