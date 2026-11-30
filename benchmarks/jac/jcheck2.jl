using ChemistryKernels, Printf, Random
const CK = ChemistryKernels; const SVector = CK.SVector
include(joinpath(@__DIR__, "..", "unified_vs_subcycle.jl"))
include(joinpath(@__DIR__, "jctx.jl"))
rowerr(A, Ref) = maximum(abs(A[i,j]-Ref[i,j]) / (maximum(abs, Ref[i,:]) + 1e-300) for i in 1:4, j in 1:4)
for DD in (false, true), kind in (:igm,:halo,:core)
    cs = cells(kind, 300)
    e4=Float64[]; e2=Float64[]; e12=Float64[]
    for c in cs
        s64 = ctx(c, Float64, DD); s32 = ctx(c, Float32, DD)
        # f64 reference evaluated AT THE f32-ROUNDED STATE
        s = (; x=Float64(s32.x), y=Float64(s32.y), hdv=Float64(s32.hdv), e=Float64(s32.e), rho=Float64(s32.rho), Hz=Float64(s32.Hz))
        cc = s64.cc
        R64 = CK._full_jac_ad4(s.x,s.y,s.hdv,s.e,s.x,s.y,s.hdv,s64.cc,s64.Hz,s64.cr,s64.p,s64.rho,false,0.0,Val(DD))
        A = CK._full_jac_ad4(s32.x,s32.y,s32.hdv,s32.e,s32.x,s32.y,s32.hdv,s32.cc,s32.Hz,s32.cr,s32.p,s32.rho,false,0f0,Val(DD))
        B = CK._full_jac_2p(s32.x,s32.y,s32.hdv,s32.e,s32.cc,s32.Hz,s32.cr,s32.p,s32.rho,false,0f0,Val(DD))
        Cc = CK._full_jac_st(s32.x,s32.y,s32.hdv,s32.e,s32.cc,s32.Hz,s32.cr,s32.p,s32.rho,false,0f0,Val(DD))
        push!(e4, rowerr(Float64.(A), R64)); push!(e2, rowerr(Float64.(B), R64)); push!(e12, rowerr(Float64.(Cc), R64))
    end
    q(v,p)=sort(v)[ceil(Int,p*length(v))]
    @printf("D=%d %-5s f32 vs f64 (row-scaled): ad4 med %.1e p99 %.1e max %.1e | st med %.1e p99 %.1e max %.1e | 2p med %.1e p99 %.1e max %.1e\n", DD, kind, q(e4,.5),q(e4,.99),maximum(e4), q(e12,.5),q(e12,.99),maximum(e12), q(e2,.5),q(e2,.99),maximum(e2))
end
