# Compare the production H2/HD cooling (EmissionKernels.emiss_H2 / emiss_HD: H2 subtraction form, HD gated) against
#   (a) the HD subtraction form  nHD (Lambda2(T) - Lambda2(Tc)),
#   (b) the exact multi-level CMB-coupled result (MultiLevel).
# Run:  numactl --physcpubind=0-15 julia --project=test -t 4 microphysics/scripts/compare.jl
using EmissionKernels, Printf, DelimitedFiles
include(joinpath(@__DIR__, "..", "src", "MultiLevel.jl")); using .MultiLevel
const ML = MultiLevel

const hd  = ML.load_hd()
const h2p = ML.load_h2(parity = :para)
const h2o = ML.load_h2(parity = :ortho)

const FHE = (1 - 0.76) / (4 * 0.76)      # n_He/n_H of the production network (fh = 0.76)

"""Exact optically thin H2 + HD volumetric net cooling [erg cm^-3 s^-1] at (nH, T, z)."""
function exact_cooling(nH, T, Tc; xH2 = 2e-3, xHD = 2.5e-5, xe = 1e-5, fop = 0.75)
    nH2 = xH2 * nH; nHD = xHD * nH; nHp = xe * nH
    nHI = nH * (1 - 2xH2 - xHD - xe); nHe = FHE * nH
    dh2 = (H = nHI, He = nHe, oH2 = fop * nH2, pH2 = (1 - fop) * nH2, Hp = nHp)
    lo, _ = ML.net_cooling(h2o, T, Tc, dh2); lp, _ = ML.net_cooling(h2p, T, Tc, dh2)
    h2 = nH2 * (fop * lo + (1 - fop) * lp)
    dhd = (H = nHI, He = nHe, oH2 = fop * nH2, pH2 = (1 - fop) * nH2)
    lhd, _ = ML.net_cooling(hd, T, Tc, dhd)
    return h2, nHD * lhd
end

function current_cooling(nH, T, z; xH2 = 2e-3, xHD = 2.5e-5, xe = 1e-5)
    nH2 = xH2 * nH; nHD = xHD * nH; nHp = xe * nH
    nHI = nH * (1 - 2xH2 - xHD - xe); nHeI = FHE * nH
    h2 = EmissionKernels.emiss_H2(nHI, nHp, nHeI, nHp, nH2, T, z)
    hd = EmissionKernels.emiss_HD(nHI, nHD, T, z)
    Tc = EmissionKernels.comp2_cmb(typeof(T)(z))
    f(Tx) = EmissionKernels._two_level_cooling(EmissionKernels.HDlte(Tx), nHI * EmissionKernels.HDlow(Tx))
    hdsub = nHD * (f(T) - f(Tc))
    return h2, hd, hdsub
end

function run(z; xH2 = 2e-3, xHD = 2.5e-5, xe = 1e-5, tag = "")
    Tc = EmissionKernels.comp2_cmb(z)
    ns = 10 .^ range(2, 12, length = 21)
    fr = 10 .^ range(log10(0.3), log10(5.0), length = 31)
    rows = Float64[]
    for nH in ns, f in fr
        T = f * Tc
        h2e, hde = exact_cooling(nH, T, Tc; xH2, xHD, xe)
        h2c, hdc, hds = current_cooling(nH, T, z; xH2, xHD, xe)
        append!(rows, (nH, T, f, h2e, hde, h2c, hdc, hds))
    end
    M = permutedims(reshape(rows, 8, :))
    fn = joinpath(@__DIR__, "..", "results", @sprintf("compare_z%.1f%s.csv", z, tag))
    open(fn, "w") do io
        println(io, "# z=$z Tc=$Tc xH2=$xH2 xHD=$xHD xe=$xe ; columns: nH T T/Tc H2_exact HD_exact H2_current HD_current_gated HD_subtraction  [erg cm^-3 s^-1, >0 cooling]")
        writedlm(io, M, ',')
    end
    println("wrote ", fn)
end

for z in (15.0, 21.8, 30.0)
    run(z)
end
run(21.8; xH2 = 2e-2, tag = "_xH2_2e-2")
