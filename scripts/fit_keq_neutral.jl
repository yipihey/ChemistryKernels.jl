# Fit of g(T) = ln( 4 (m_HD m_H/(m_H2 m_D))^{3/2} Z_HD/Z_H2 ) so that the neutral exchange equilibrium constant is
#   K(T) = [HD][H]/([H2][D]) = exp(g(T) + 412 K / T)         (Delta H0/R = 412 K, Galli & Palla 2002)
# Z_H2 includes ortho/para nuclear-spin weights (3:1 at high T, thermal), Z_HD rotational (v=0, CDMS levels), v<=2 H2.
# Chebyshev fit in x = ln T on [ln 10, ln 6000].   julia --project=test scripts/fit_keq_neutral.jl
using Printf
include(joinpath(dirname(pathof(Base.require(Main, :EmissionKernels))), "..", "ref", "MultiLevel.jl")); using .MultiLevel
const ML = MultiLevel
hd = ML.load_hd(Jmax = 8)
h2p = ML.load_h2(parity = :para, vmax = 2, Jmax = 21, Emax = 4e4); h2o = ML.load_h2(parity = :ortho, vmax = 2, Jmax = 21, Emax = 4e4)
E1 = 118.4869 * ML.CM_TO_K
Z2(T) = sum(h2p.g[i] * exp(-h2p.E[i] / T) for i in eachindex(h2p.E)) + exp(-E1 / T) * sum(h2o.g[i] * exp(-h2o.E[i] / T) for i in eachindex(h2o.E))
ZH(T) = sum(hd.g[i] * exp(-hd.E[i] / T) for i in eachindex(hd.E))
MP = 1.007276467; MD = 2.013553213
mfac = ((MP + MD) * MP / (2MP * MD))^1.5
g(T) = log(4 * mfac * ZH(T) / Z2(T))
xl, xh = log(10.0), log(6000.0)
N = 10
nodes = [0.5 * (xl + xh) + 0.5 * (xh - xl) * cos(pi * (k + 0.5) / 400) for k in 0:399]
cheb(x, n) = begin t = (2x - xl - xh) / (xh - xl); [cos(k * acos(clamp(t, -1, 1))) for k in 0:n-1] end
V = reduce(vcat, [cheb(x, N)' for x in nodes]); y = [g(exp(x)) for x in nodes]
c = V \ y
# convert Chebyshev to monomial in t = (2x - xl - xh)/(xh - xl)  (power basis, degree N-1)
using LinearAlgebra
Tm = zeros(N, N); Tm[1, 1] = 1; Tm[2, 2] = 1
for k in 3:N; Tm[k, 2:end] .+= 2 .* Tm[k-1, 1:end-1]; Tm[k, :] .-= Tm[k-2, :]; end
pw = Tm' * c
err = maximum(abs.(V * c .- y))
@printf("max |dg| = %.4g  (K error %.2f %%)\n", err, 100 * (exp(err) - 1))
println("xl = ", xl, "  xh = ", xh)
println("power coefficients in t: ", join([@sprintf("%.10g", p) for p in pw], ", "))
