# GPU timing of Jacobian variants: one thread = one cell, J evaluated NREP times.  VAR = ad4 | ad1x4 | ad2x2 | rhs
using ChemistryKernels, CUDA, Printf
const CK = ChemistryKernels; const ForwardDiff = CK.ForwardDiff; const SVector = CK.SVector; const SMatrix = CK.SMatrix
include(joinpath(@__DIR__, "..", "unified_vs_subcycle.jl"))
include(joinpath(@__DIR__, "jvariants.jl"))
function ctx(c, ::Type{R}, DD) where R
    fh=R(0.76); rho=R(c.rho); d=rho/R(CK.MH); hd=CK.HighDensity(); p=(; deut=DD, hd, fh, d)
    x=R(c.HII)/R(CK.MH); y=R(c.H2)/R(CK.MH); h=fh*d-x-y; e=R(c.e)
    zt=R(c.z); cr=CK.cmb_rates(CK.comp2_cmb(zt)); Hz=R(CK.hubble_z_of(zt;hubble=71.0,Om=0.27,OL=0.73))
    nHe=(1-fh)*d/4; T=CK._temp_default(rho,e,nHe+h+2x,y/2)
    K=CK._rates_full(T,h,y/2,Hz,cr,p,Val(DD)); nHeI,nHeII,nHeIII=CK.helium_equilibrium(K.she1,K.she2,K.k3,K.k4,K.k5,K.k6,x,nHe)
    HM,H2II=CK._molecular_intermediates(h,x,x,y,K)
    Hrem=max(fh*d-HM-H2II, R(1e-20))
    cc=(; Hrem, ne0=nHeII+2nHeIII-HM+H2II/2, nHeI, nHeII, nHeIII, nHp=fh*d, nHe, hd, rho, zt, Dt=R(3.4e-5)*h)
    return (rho=rho,x=x,y=y,e=e,hdv=R(1e-9)*d,cc=cc,Hz=Hz,cr=cr,p=p)
end
function kern(out, S, ::Val{V}, ::Val{DD}, nrep) where {V,DD}
    i = (blockIdx().x-1)*blockDim().x + threadIdx().x
    i > length(S) && return
    s = S[i]; acc = zero(s.x)
    for r in 1:nrep
        e = s.e * (one(s.e) + r*1f-6)
        J = jv(Val(V), s.x, s.y, s.hdv, e, s.cc, s.Hz, s.cr, s.p, s.rho, Val(DD))
        acc += J[1,1]+J[2,2]+J[3,3]+J[2,1]*J[1,2]+J[3,2]
    end
    out[i] = acc
    return
end
R=Float32; n=32768; DD = get(ENV,"DEUT","0")=="1"
for kind in Symbol.(split(get(ENV,"KINDS","igm,halo,core"),","))
    cs = cells(kind, n); S = CuArray([ctx(c,R,DD) for c in cs]); out = CUDA.zeros(R,n)
    for V in Symbol.(split(get(ENV,"VARS","rhs,ad4"),","))
        k = @cuda launch=false kern(out,S,Val(V),Val(DD),2)
        thr=128; best=Inf
        for rep in 1:4
            t = CUDA.@elapsed @cuda threads=thr blocks=cld(n,thr) kern(out,S,Val(V),Val(DD),16)
            rep>1 && (best=min(best,t))
        end
        @printf("%s %-6s regs=%d local=%dB  %.3f ms per 16 J (%.2f us/J/32k)\n", kind, V, CUDA.registers(k), CUDA.memory(k).local, best*1e3, best*1e6/16)
    end
end
