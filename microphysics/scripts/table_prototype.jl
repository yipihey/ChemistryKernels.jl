# Prototype of the production form: Lambda_gas = [B(T) - B(Tc)] * Phi(log n_eff, log(T/Tc), log Tc),  B(T) = exp(-E_*/T),
# Phi > 0 and smooth (no gate, no floor, exact zero at T = Tc by construction), tabulated per molecule and trilinearly
# interpolated in log Phi.  Validated against the reference solver on random points.
#   julia --project=test microphysics/scripts/table_prototype.jl
using Printf, Random
include(joinpath(@__DIR__, "..", "src", "MultiLevel.jl")); using .MultiLevel
const ML = MultiLevel
const FHE = (1 - 0.76) / (4 * 0.76)
hd = ML.load_hd(); h2p = ML.load_h2(parity = :para); h2o = ML.load_h2(parity = :ortho)
Estar_hd = hd.E[2]; Estar_h2 = h2p.E[2]          # J=1->0 (128.4 K) ; J=2->0 (509 K)
B(E, T) = exp(-E / T)

# ---- reference per-molecule net cooling
hd_ref(nH, T, Tc; xH2 = 2e-3, xe = 1e-5) = ML.net_cooling(hd, T, Tc, (H = nH * (1 - 2xH2 - 1e-5 - xe), He = FHE * nH, oH2 = 0.75xH2 * nH, pH2 = 0.25xH2 * nH))[1]
function h2_ref(nH, T, Tc; xH2 = 2e-3, xe = 1e-5)
    d = (H = nH * (1 - 2xH2 - xe), He = FHE * nH, oH2 = 0.75xH2 * nH, pH2 = 0.25xH2 * nH, Hp = xe * nH)
    return 0.75 * ML.net_cooling(h2o, T, Tc, d)[1] + 0.25 * ML.net_cooling(h2p, T, Tc, d)[1]
end

# ---- table builder
struct Tab; lo::NTuple{3,Float64}; dx::NTuple{3,Float64}; n::NTuple{3,Int}; v::Array{Float64,3}; E::Float64; end
function build(ref, E; ln = (log(1.0), log(1e13), 53), lf = (log(0.1), log(100.0), 100), lc = (log(25.0), log(120.0), 20))
    ax = (range(ln[1], ln[2], length = ln[3]), range(lf[1], lf[2], length = lf[3]), range(lc[1], lc[2], length = lc[3]))
    # shift the f-axis by half a step so that no node sits on f = 1
    s = step(ax[2]) / 2 * 0.3137
    v = zeros(ln[3], lf[3], lc[3])
    for (k, lcv) in enumerate(ax[3]), (j, lfv) in enumerate(ax[2]), (i, lnv) in enumerate(ax[1])
        Tc = exp(lcv); T = exp(lfv + s) * Tc
        v[i, j, k] = log(ref(exp(lnv), T, Tc) / (B(E, T) - B(E, Tc)))
    end
    return Tab((ax[1][1], ax[2][1] + s, ax[3][1]), (step(ax[1]), step(ax[2]), step(ax[3])), (ln[3], lf[3], lc[3]), v, E)
end
function lookup(t::Tab, nH, T, Tc)
    x = (log(nH), log(T / Tc), log(Tc))
    i = ntuple(d -> clamp(floor(Int, (x[d] - t.lo[d]) / t.dx[d]) + 1, 1, t.n[d] - 1), 3)
    w = ntuple(d -> clamp((x[d] - t.lo[d]) / t.dx[d] - (i[d] - 1), 0.0, 1.0), 3)   # clamped = constant extrapolation of Phi
    acc = 0.0
    for a in 0:1, b in 0:1, c in 0:1
        acc += (a == 1 ? w[1] : 1 - w[1]) * (b == 1 ? w[2] : 1 - w[2]) * (c == 1 ? w[3] : 1 - w[3]) * t.v[i[1]+a, i[2]+b, i[3]+c]
    end
    return (B(t.E, T) - B(t.E, Tc)) * exp(acc)
end

println("building HD table ...")
thd = build(hd_ref, Estar_hd)
println("building H2 table ...")
th2 = build(h2_ref, Estar_h2)
println(@sprintf("HD table %s = %.0f kB (Float32 would be %.0f kB);  H2 table the same", string(size(thd.v)), 8 * length(thd.v) / 1e3, 4 * length(thd.v) / 1e3))

Random.seed!(1)
function check(name, ref, tab; N = 3000, xH2range = (2e-4, 2e-2))
    errs = Float64[]; worst = (0.0, nothing)
    for _ in 1:N
        nH = 10^(2 + 10rand()); Tc = 2.725 * (1 + 12 + 20rand()); f = exp(log(0.3) + rand() * (log(8.0) - log(0.3)))
        f ≈ 1 && continue
        T = f * Tc; xh2 = exp(log(xH2range[1]) + rand() * log(xH2range[2] / xH2range[1]))
        r = ref(nH, T, Tc; xH2 = xh2); t = lookup(tab, nH, T, Tc)
        e = abs(t - r) / abs(r); push!(errs, e)
        e > worst[1] && (worst = (e, (nH, T, Tc, xh2)))
    end
    sort!(errs)
    @printf("%-3s  N=%d  median |err| = %.4f   90%% = %.4f   99%% = %.4f   max = %.4f at %s\n", name, N, errs[N÷2], errs[Int(round(0.9N))], errs[Int(round(0.99N))], errs[end], string(worst[2]))
end
println("random points: nH in 1e2..1e12, T/Tc in 0.3..8, Tc in 38..120 K, x_H2 log-uniform in 2e-4..2e-2 (table is built at x_H2 = 2e-3, x_e = 1e-5)")
check("HD", hd_ref, thd)
check("H2", h2_ref, th2)
println("with x_H2 held at the table value (interpolation error only):")
check("HD", hd_ref, thd; xH2range = (2e-3, 2e-3 * 1.0000001))
check("H2", h2_ref, th2; xH2range = (2e-3, 2e-3 * 1.0000001))
println("H2 per-molecule dependence on x_H2 at (nH=1e5, T=150, Tc=62):")
for xh2 in (2e-4, 2e-3, 2e-2, 0.2, 0.5) @printf("  xH2=%-6g  %.4e\n", xh2, h2_ref(1e5, 150.0, 62.1; xH2 = xh2)) end
