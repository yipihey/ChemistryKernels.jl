# Deuterium chemistry audit: detailed-balance checks of the implemented rate pairs, comparison with the literature fits,
# and formation-channel bookkeeping.   julia --project=test microphysics/scripts/chem_audit.jl
using ChemistryKernels, Printf, DelimitedFiles
include(joinpath(@__DIR__, "..", "src", "MultiLevel.jl")); using .MultiLevel
const ML = MultiLevel
const CK = ChemistryKernels
const KB_EV = 8.617333262e-5          # eV/K  (CODATA 2018)
const RY_EV = 13.605693123            # Rydberg energy [eV] (CODATA 2018, R_inf hc)
const ME_MP = 5.446170214e-4          # m_e/m_p (CODATA 2018)
const ME_MD = 2.724437107e-4          # m_e/m_d (CODATA 2018)
const MP = 1.007276467; const MD = 2.013553213      # nuclear masses [u]
# reduced-mass ionisation-energy shift  IP(D) - IP(H)  in K
dIP_K = RY_EV * (1 / (1 + ME_MD) - 1 / (1 + ME_MP)) / KB_EV
@printf("IP(D)-IP(H) = %.2f K (reduced-mass scaling, CODATA 2018)\n", dIP_K)

# ---- partition functions
hd = ML.load_hd(Jmax = 8)
h2p = ML.load_h2(parity = :para, vmax = 2, Jmax = 21, Emax = 4e4); h2o = ML.load_h2(parity = :ortho, vmax = 2, Jmax = 21, Emax = 4e4)
E1 = 118.4869 * ML.CM_TO_K          # E(J=1)-E(J=0), Komasa+2011 (Cloudy energy_X.dat)
Zp(T) = sum(h2p.g[i] * exp(-h2p.E[i] / T) for i in eachindex(h2p.E))
Zo(T) = exp(-E1 / T) * sum(h2o.g[i] * exp(-h2o.E[i] / T) for i in eachindex(h2o.E))
ZH2(T) = Zp(T) + Zo(T)                 # includes nuclear-spin weights 1 (para) and 3 (ortho)
ZHD(T) = sum(hd.g[i] * exp(-hd.E[i] / T) for i in eachindex(hd.E))          # rotational (v=0); nuclear spin factor added below
dH_ion = 462.0; dH_neu = 412.0        # K: Delta H0/R of D+ + H2 -> HD + H+ and D + H2 -> HD + H (Galli & Palla 2002, sec. 2)
mfac = ((MP + MD) * MP / (2MP * MD))^1.5          # (m_HD m_H+ / (m_H2 m_D+))^(3/2);  same for the neutral pair
# K_ion = [HD][H+]/([H2][D+]):  spin factors  (g_HD g_H+)/(g_D+) = 6*2/3 = 4 ;  H2 spin weights are inside ZH2
Kion(T) = mfac * 4 * ZHD(T) / ZH2(T) * exp(dH_ion / T)
# K_neu = [HD][H]/([H2][D]): (6 * 4)/(6) = 4  (H: 2 nuclear x 2 electron ; D: 3 x 2)
Kneu(T) = mfac * 4 * ZHD(T) / ZH2(T) * exp(dH_neu / T)
Kct(T) = exp(-dIP_K / T)                      # [D][H+]/([D+][H]) = k50/k51 (equal total statistical weights)

Ts = 10 .^ range(1, log10(2000), length = 40)
rows = Float64[]
for T in Ts
    k50v = k50(T); k51v = k51(T); k52v = k52(T); k53v = k53(T); k54v = k54(T); k55v = k55(T)
    append!(rows, (T, k50v, k51v, k52v, k53v, k54v, k55v, k56(T), (k50v / k51v) / Kct(T), (k52v / k53v) / Kion(T), (k54v / k55v) / Kneu(T)))
end
M = permutedims(reshape(rows, 11, :))
open(joinpath(@__DIR__, "..", "results", "chem_detailed_balance.csv"), "w") do io
    println(io, "# T,k50,k51,k52,k53,k54,k55,k56, (k50/k51)/Kct, (k52/k53)/Kion, (k54/k55)/Kneu   (1 = detailed balance satisfied)")
    writedlm(io, M, ',')
end
println("T      k50/k51/Kct   k52/k53/Kion   k54/k55/Kneu")
for i in 1:3:size(M, 1)
    @printf("%7.1f  %8.3f  %8.3f  %8.3f\n", M[i, 1], M[i, 9], M[i, 10], M[i, 11])
end

# ---- alternative literature fits
mielke94(T) = 1.69e-10 * exp(-4680 / T + 198800 / T^2)       # D + H2 -> HD + H, Mielke et al. 1994 as quoted in Galli & Palla 2002 Table 1
println("\nk54 (CK/GA08 polynomial) / Mielke94 fit [GP02 Table 1]:")
for T in (100, 200, 300, 500, 1000, 1500, 2000) @printf("  %5d  %.3f\n", T, k54(float(T)) / mielke94(float(T))) end
println("\nk52 range check: CK k52 at 20..100 K vs Honvault+2013 / Bhowmick+2018 (1.34-2.01e-9 for 20-100 K):")
for T in (10, 20, 30, 50, 100) @printf("  %4d K  k52 = %.3e\n", T, k52(float(T))) end
println("\nk54 low-T behaviour and the 2000 K switch: ")
for T in (10., 30., 50., 100., 150., 1999.99, 2000.01) @printf("  %8.2f  k54 = %.3e   Mielke94 = %.3e\n", T, k54(T), mielke94(T)) end
println("k55(T): "); for T in (50., 100., 200., 300., 500., 1000.) @printf("  %6.0f k55 = %.3e   k54/Kneu = %.3e\n", T, k55(T), k54(T)/Kneu(T)) end

# ---- missing channels: crude steady-state estimate at (T, n_H = 1e6, x_e = 1e-5, x_H2 = 2e-3)
println("\nHD formation channels at n_H=1e6, x_e=x_H+=1e-5, x_H2=2e-3, D/H=2.5e-5 (rates per D nucleus per n_H):")
for T in (60.0, 100.0, 200.0, 400.0)
    nH = 1e6; ne = 1e-5nH; nHp = ne; nH2 = 2e-3nH; nHI = nH
    # D+/D by charge exchange + ionisation balance
    DpD = (CK.k1(T) * ne + k50(T) * nHp) / (CK.k2(T) * ne + k51(T) * nHI + k52(T) * nH2)
    r52 = k52(T) * DpD * nH2                   # D+ + H2      (per D)
    r54 = k54(T) * nH2                          # D + H2
    # H-: k7 production (radiative attachment); loss by associative detachment k8, k15, mutual neutralisation k16 (+k17)
    nHM = CK.k7(T) * nHI * ne / ((CK.k8(T) + CK.k15(T)) * nHI + (CK.k16(T) + CK.k17(T)) * nHp + CK.k14(T) * ne)
    r56 = k56(T) * nHM                          # D + H-
    # H2+: k9 formation, k10 H + H2+ , k18 e + H2+
    nH2p = CK.k9(T) * nHp * nHI / (CK.k10(T) * nHI + CK.k18(T) * ne + CK.k11(T) * 0)
    r48 = 1.07e-9 * (T / 300)^0.062 * exp(-T / 41400) * nH2p   # D + H2+ -> HD + H+ (Glover & Abel 2008 Table A1, k48) -- NOT in CK
    # D- route  H + D- -> HD + e  (0.5 k8-like, GA08 k55): D- from D + e -> D-  (k51 = k7) vs charge exchange D- + H -> D + H- (k52 = 6.4e-9 (T/300)^0.41)
    kce = 6.4e-9 * (T / 300)^0.41
    nDm_per_D = CK.k7(T) * ne / ((kce + 0.5 * CK.k8(T)) * nHI)
    r55 = 0.5 * CK.k8(T) * nHI * nDm_per_D           # H + D- -> HD + e  (NOT in CK)
    @printf("  T=%5.0f  D+/D=%.2e | D+ + H2: %.2e | D + H2: %.2e | D + H-: %.2e (CK k56) | missing: D+H2+: %.2e, H+D-: %.2e\n", T, DpD, r52, r54, r56, r48, r55)
end
