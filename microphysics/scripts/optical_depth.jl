# Line optical depths of HD and H2 in the L28 core and the escape-probability reduction of the net cooling.
# Sobolev (collapse velocity gradient dv/dr = 1/t_ff-like) and static-Doppler column estimates.
#   julia --project=test microphysics/scripts/optical_depth.jl
using Printf, DelimitedFiles
include(joinpath(@__DIR__, "..", "src", "MultiLevel.jl")); using .MultiLevel
const ML = MultiLevel
const C_CGS = 2.99792458e10; const G_CGS = 6.67430e-8; const MH = 1.67262192e-24; const PC = 3.0856776e18
const hd = ML.load_hd(); const h2p = ML.load_h2(parity = :para); const h2o = ML.load_h2(parity = :ortho)
const FHE = (1 - 0.76) / (4 * 0.76)

# optical depth of the (u,l) line given populations (per molecule, sum=1), molecule number density nm
function tau_sobolev(L, n, nm, u, l, dvdr)
    E = L.E[u] - L.E[l]                       # K
    nu = E * ML.KB_CGS / 6.62607015e-27       # Hz
    gr = L.g[u] / L.g[l]
    nl = nm * n[l]; nuu = nm * n[u]
    stim = 1 - (L.g[l] * nuu) / (L.g[u] * nl)
    return L.A[u, l] * gr * C_CGS^3 / (8pi * nu^3) * nl * stim / dvdr
end
function tau_static(L, n, nm, u, l, T, mmol, Rcol; vturb = 0.0)
    E = L.E[u] - L.E[l]; nu = E * ML.KB_CGS / 6.62607015e-27; gr = L.g[u] / L.g[l]
    b = sqrt(2 * ML.KB_CGS * T / mmol + vturb^2)         # Doppler parameter [cm/s]
    nl = nm * n[l]; nuu = nm * n[u]; stim = 1 - (L.g[l] * nuu) / (L.g[u] * nl)
    phi0 = C_CGS / (nu * sqrt(pi) * b)                    # line-centre profile [s]
    return L.A[u, l] * gr * C_CGS^2 / (8pi * nu^2) * nl * Rcol * stim * phi0
end
beta_esc(tau) = abs(tau) < 1e-6 ? 1 - tau / 2 : (tau > 0 ? -expm1(-tau) / tau : (exp(-tau) - 1) / (-tau) * -1)

# self-consistent thick solution: beta_ul from the Sobolev tau of the converged populations (damped fixed point)
function thick(L, T, Tc, dens, nm, dvdr; maxit = 200)
    N = length(L.E); beta = ones(N, N)
    lam = 0.0; n = nothing
    for it in 1:maxit
        lam, n = ML.net_cooling(L, T, Tc, dens; beta = beta)
        err = 0.0
        for u in 2:N, l in 1:u-1
            L.A[u, l] > 0 || continue
            tau = tau_sobolev(L, n, nm, u, l, dvdr)
            bnew = tau > 0 ? beta_esc(tau) : 1.0
            bnew = max(bnew, 1e-300)
            err = max(err, abs(log(bnew / beta[u, l])))
            beta[u, l] = exp(0.5 * log(beta[u, l]) + 0.5 * log(bnew))
        end
        err < 1e-6 && break
    end
    return lam, n, beta
end

tff(nH) = sqrt(3pi / (32 * G_CGS * 1.22 * MH * nH))        # mu ~ 1.22 (molecular-ish; 1.2 within 1%)  [s]

rows = []
open(joinpath(@__DIR__, "..", "results", "optical_depth.csv"), "w") do io
    println(io, "# z=21.8 (Tc=62.1 K); xHD=2.5e-5 xH2=2e-3; Sobolev dv/dr = 1/t_ff; static: R=r_core, thermal b ; columns:")
    println(io, "# nH,T,tau_HD10_sob,tau_HD21_sob,tau_HD10_stat(r=0.005pc),tau_HD10_stat(r=0.05pc),tau_H2_S0_sob,tau_H2_S1_sob,L_thick/L_thin_HD,L_thick/L_thin_H2")
    Tc = 2.725 * 22.8
    for T in (60.0, 150.0, 400.0)
        for lg in 5:0.5:12
            nH = 10.0^lg
            xH2 = 2e-3; xHD = 2.5e-5
            nH2 = xH2 * nH; nHD = xHD * nH; nHI = nH * (1 - 2xH2 - xHD - 1e-5); nHe = FHE * nH
            dvdr = 1 / tff(nH)
            dhd = (H = nHI, He = nHe, oH2 = 0.75nH2, pH2 = 0.25nH2)
            lt, nt = ML.net_cooling(hd, T, Tc, dhd)
            lk, nk, bk = thick(hd, T, Tc, dhd, nHD, dvdr)
            t10 = tau_sobolev(hd, nk, nHD, 2, 1, dvdr); t21 = tau_sobolev(hd, nk, nHD, 3, 2, dvdr)
            s1 = tau_static(hd, nt, nHD, 2, 1, T, 3 * 1.66054e-24, 0.005 * PC)
            s2 = tau_static(hd, nt, nHD, 2, 1, T, 3 * 1.66054e-24, 0.05 * PC)
            # H2 (quadrupole): para S(0) 2->0 and ortho S(1) 3->1 (ladder-local indices 2,1)
            dh2 = (H = nHI, He = nHe, oH2 = 0.75nH2, pH2 = 0.25nH2, Hp = 1e-5nH)
            lp0, np0 = ML.net_cooling(h2p, T, Tc, dh2); lo0, no0 = ML.net_cooling(h2o, T, Tc, dh2)
            lpk, npk, bpk = thick(h2p, T, Tc, dh2, 0.25nH2, dvdr); lok, nok, bok = thick(h2o, T, Tc, dh2, 0.75nH2, dvdr)
            ts0 = tau_sobolev(h2p, npk, 0.25nH2, 2, 1, dvdr); ts1 = tau_sobolev(h2o, nok, 0.75nH2, 2, 1, dvdr)
            r_h2 = (0.25lpk + 0.75lok) / (0.25lp0 + 0.75lo0)
            @printf(io, "%.4g,%.4g,%.4e,%.4e,%.4e,%.4e,%.4e,%.4e,%.5f,%.5f\n", nH, T, t10, t21, s1, s2, ts0, ts1, lk / lt, r_h2)
        end
    end
end
println(read(joinpath(@__DIR__, "..", "results", "optical_depth.csv"), String))
