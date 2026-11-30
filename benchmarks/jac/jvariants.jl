@inline function _Fv(u, cc, Hz, cr, p, rho, Dv)
    CK._full_F(u, cc, Hz, cr, p, rho, false, zero(rho), Dv)
end
@inline jv(::Val{:rhs}, x,y,hd,e,cc,Hz,cr,p,rho,Dv::Val{DD}) where DD = (F=_Fv(SVector(x,y,e,hd),cc,Hz,cr,p,rho,Dv); SMatrix{4,4}(F[1],F[2],F[3],F[4],F[1],F[2],F[3],F[4],F[1],F[2],F[3],F[4],F[1],F[2],F[3],F[4]))
@inline jv(::Val{:ad4}, x,y,hd,e,cc,Hz,cr,p,rho,Dv::Val{DD}) where DD = CK._full_jac_ad4(x,y,hd,e,x,y,hd,cc,Hz,cr,p,rho,false,zero(rho),Dv)
# NP-partial passes over column groups
@inline function _pass(::Val{N}, cols, x,y,hd,e,cc,Hz,cr,p,rho,Dv) where N
    R = typeof(x); z=zero(R); o=one(R)
    TG = typeof(ForwardDiff.Tag(_Fv, R))
    vals = (x,y,e,hd)
    D(v, j) = ForwardDiff.Dual{TG}(v, ForwardDiff.Partials{N,R}(ntuple(k -> (cols[k]==j ? o : z), Val(N))))
    F = _Fv(SVector(D(x,1),D(y,2),D(e,3),D(hd,4)), cc,Hz,cr,p,rho,Dv)
    return ntuple(k -> SVector(ForwardDiff.partials(F[1],k),ForwardDiff.partials(F[2],k),ForwardDiff.partials(F[3],k),ForwardDiff.partials(F[4],k)), Val(N))
end
@inline function jv(::Val{:ad1x4}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    c1=_pass(Val(1),(1,),x,y,hd,e,cc,Hz,cr,p,rho,Dv)[1]; c2=_pass(Val(1),(2,),x,y,hd,e,cc,Hz,cr,p,rho,Dv)[1]
    c3=_pass(Val(1),(3,),x,y,hd,e,cc,Hz,cr,p,rho,Dv)[1]; c4=_pass(Val(1),(4,),x,y,hd,e,cc,Hz,cr,p,rho,Dv)[1]
    return hcat(c1,c2,c3,c4)
end
@inline function jv(::Val{:ad2x2}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    a=_pass(Val(2),(1,2),x,y,hd,e,cc,Hz,cr,p,rho,Dv); b=_pass(Val(2),(3,4),x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    return hcat(a[1],a[2],b[1],b[2])
end
@inline _mat(a,b,c,d) = SMatrix{4,4}(a,b,c,d,a,b,c,d,a,b,c,d,a,b,c,d)
@inline function jv(::Val{:temp}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2); _mat(T,T,T,T)
end
@inline function jv(::Val{:rates}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2); K=CK._rates_full(T,h,y/2,Hz,cr,p,Dv)
    s=K.k1+K.k2+K.k8+K.k9+K.k10+K.k11+K.k13+K.k22+K.k1r+K.k19+K.k57+K.k16+K.k17+K.kHeH_H; _mat(s,s,s,s)
end
@inline function jv(::Val{:cool}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2); ne=x+cc.ne0
    q=CK.cooling_edot(h,x,cc.nHeI,ne,zero(T),zero(T),T,cc.zt;nH=cc.nHp,metals=nothing,cool_tables=nothing,nHeII=cc.nHeII,nHeIII=cc.nHeIII); _mat(q,q,q,q)
end
@inline function jv(::Val{:hdedot}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2); ne=x+cc.ne0
    q=CK.highdens_edot_direct(cc.hd,rho,T,h,x,cc.nHeI,ne,y/2,hd/3,cc.nHe+h+x+ne+y/2,cc.zt); _mat(q,q,q,q)
end
@inline jv(::Val{:st}, x,y,hd,e,cc,Hz,cr,p,rho,Dv::Val{DD}) where DD = CK._full_jac_st(x,y,hd,e,cc,Hz,cr,p,rho,false,zero(rho),Dv)
@inline function _st_prefix(lvl, x, y, yHD, e, c, Hz, cr, p, rho, Dv::Val{DD}) where {DD}
    R = typeof(x); z = zero(R); o = one(R)
    TG = typeof(ForwardDiff.Tag(CK._full_F, R))
    D4(v, j) = ForwardDiff.Dual{TG}(v, ForwardDiff.Partials{4,R}((j == 1 ? o : z, j == 2 ? o : z, j == 3 ? o : z, j == 4 ? o : z)))
    x4 = D4(x, 1); y4 = D4(y, 2); e4 = D4(e, 3); d4 = D4(yHD, 4)
    h4 = max(c.Hrem - x4 - y4, R(CK._FULL_TINY))
    T4 = CK._temp_default(rho, e4, c.nHe + h4 + x4 + (x4 + c.ne0), y4 / R(2))
    lvl == 1 && return (T4, T4, T4, T4)
    K4 = CK._rates_st(T4, h4, y4 / R(2), Hz, cr, p, Dv)
    s = K4.k1+K4.k2+K4.k8+K4.k9+K4.k10+K4.k11+K4.k13+K4.k22+K4.k1r+K4.k19+K4.k57+K4.k16+K4.k17+K4.kHeH_H
    lvl == 2 && return (s, s, s, s)
    if lvl == 4  # cooling only
        ne = x4 + c.ne0
        q = CK.cooling_edot(h4,x4,c.nHeI,ne,zero(x4),zero(x4),T4,c.zt;nH=c.nHp,metals=nothing,cool_tables=nothing,nHeII=c.nHeII,nHeIII=c.nHeIII)
        return (q,q,q,q)
    end
    if lvl == 5
        ne = x4 + c.ne0
        q = CK.highdens_edot_direct(c.hd,rho,T4,h4,x4,c.nHeI,ne,y4/2,d4/3,c.nHe+h4+x4+ne+y4/2,c.zt)
        return (q,q,q,q)
    end
    r = CK._full_fxyg(x4, y4, d4, T4, K4, c, Dv)
    return (r.Fx, r.Fy, r.G, r.Fhd)
end
@inline function _pm(t)
    p(F, j) = ForwardDiff.partials(F, j)
    SMatrix{4,4}(p(t[1],1),p(t[2],1),p(t[3],1),p(t[4],1),p(t[1],2),p(t[2],2),p(t[3],2),p(t[4],2),p(t[1],3),p(t[2],3),p(t[3],3),p(t[4],3),p(t[1],4),p(t[2],4),p(t[3],4),p(t[4],4))
end
@inline jv(::Val{:st1}, x,y,hd,e,cc,Hz,cr,p,rho,Dv) = _pm(_st_prefix(1,x,y,hd,e,cc,Hz,cr,p,rho,Dv))
@inline jv(::Val{:st2}, x,y,hd,e,cc,Hz,cr,p,rho,Dv) = _pm(_st_prefix(2,x,y,hd,e,cc,Hz,cr,p,rho,Dv))
@inline jv(::Val{:st3}, x,y,hd,e,cc,Hz,cr,p,rho,Dv) = _pm(_st_prefix(3,x,y,hd,e,cc,Hz,cr,p,rho,Dv))
@inline jv(::Val{:st4}, x,y,hd,e,cc,Hz,cr,p,rho,Dv) = _pm(_st_prefix(4,x,y,hd,e,cc,Hz,cr,p,rho,Dv))
@inline jv(::Val{:st5}, x,y,hd,e,cc,Hz,cr,p,rho,Dv) = _pm(_st_prefix(5,x,y,hd,e,cc,Hz,cr,p,rho,Dv))
@inline function jv(::Val{:cg}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2); ne=x+cc.ne0
    g=CK._cool_grad(h,x,ne,y/2,hd/3,cc.nHe+h+x+ne+y/2,T,cc); _mat(g[1]+g[2],g[3]+g[4],g[5]+g[6],g[7]+g[8])
end
@inline function jv(::Val{:st6}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)   # full J minus nothing: fxyg with chain
    R = typeof(x); z = zero(R); o = one(R)
    TG = typeof(ForwardDiff.Tag(CK._full_F, R))
    D4(v, j) = ForwardDiff.Dual{TG}(v, ForwardDiff.Partials{4,R}((j == 1 ? o : z, j == 2 ? o : z, j == 3 ? o : z, j == 4 ? o : z)))
    x4 = D4(x, 1); y4 = D4(y, 2); e4 = D4(e, 3); d4 = D4(hd, 4)
    h4 = max(cc.Hrem - x4 - y4, R(CK._FULL_TINY))
    T4 = CK._temp_default(rho, e4, cc.nHe + h4 + x4 + (x4 + cc.ne0), y4 / R(2))
    K4 = CK._rates_st(T4, h4, y4 / R(2), Hz, cr, p, Dv)
    r = CK._full_fxyg(x4, y4, d4, T4, K4, cc, Dv; ecool = CK._CoolChain(cc))
    _pm((r.Fx, r.Fy, r.G, r.Fhd))
end
@inline jv(::Val{:tp}, x,y,hd,e,cc,Hz,cr,p,rho,Dv::Val{DD}) where DD = CK._full_jac_2p(x,y,hd,e,cc,Hz,cr,p,rho,false,zero(rho),Dv)
@inline function jv(::Val{:pA}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    R=typeof(x); z=zero(R); o=one(R)
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2)
    D3(v, j) = ForwardDiff.Dual{:ck_jacA}(v, ForwardDiff.Partials{3,R}((j == 1 ? o : z, j == 2 ? o : z, j == 3 ? o : z)))
    FA = CK._full_FT(D3(x, 1), D3(y, 2), D3(hd, 3), T, cc, Hz, cr, p, rho, Dv)
    a(i,j)=ForwardDiff.partials(FA[i],j)
    SMatrix{4,4}(a(1,1),a(2,1),a(3,1),a(4,1),a(1,2),a(2,2),a(3,2),a(4,2),a(1,3),a(2,3),a(3,3),a(4,3),a(1,3),a(2,3),a(3,3),a(4,3))
end
@inline function jv(::Val{:pB}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    R=typeof(x); o=one(R)
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2)
    FB = CK._full_FT(x, y, hd, ForwardDiff.Dual{:ck_jacB}(T, o), cc, Hz, cr, p, rho, Dv)
    g(i)=ForwardDiff.partials(FB[i],1); _mat(g(1),g(2),g(3),g(4))
end
@inline function jv(::Val{:pP}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)    # plain F via _full_FT
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2)
    F = CK._full_FT(x, y, hd, T, cc, Hz, cr, p, rho, Dv); _mat(F[1],F[2],F[3],F[4])
end
@inline function jv(::Val{:nA}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2)
    F=CK._jac_passA(x,y,hd,T,cc,Hz,cr,p,rho,Dv); SMatrix{4,4}(F[1],F[2],F[3],F[4],F[5],F[6],F[7],F[8],F[9],F[10],F[11],F[12],F[1],F[2],F[3],F[4])
end
@inline function jv(::Val{:nB}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    h=cc.Hrem-x-y; T=CK._temp_default(rho,e,cc.nHe+h+x+(x+cc.ne0),y/2)
    g=CK._jac_passB(x,y,hd,T,cc,Hz,cr,p,rho,Dv); _mat(g[1],g[2],g[3],g[4])
end
@inline function _T4(x,y,e,cc,rho)
    R = typeof(x); z = zero(R); o = one(R)
    TG = typeof(ForwardDiff.Tag(CK._full_F, R))
    D4(v, j) = ForwardDiff.Dual{TG}(v, ForwardDiff.Partials{4,R}((j == 1 ? o : z, j == 2 ? o : z, j == 3 ? o : z, j == 4 ? o : z)))
    x4 = D4(x, 1); y4 = D4(y, 2); e4 = D4(e, 3)
    h4 = max(cc.Hrem - x4 - y4, R(CK._FULL_TINY))
    CK._temp_default(rho, e4, cc.nHe + h4 + x4 + (x4 + cc.ne0), y4 / R(2))
end
@inline function jv(::Val{:tA}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    T4=_T4(x,y,e,cc,rho); dT=ForwardDiff.partials(T4); T=ForwardDiff.value(T4)
    F=CK._jac_passA(x,y,hd,T,cc,Hz,cr,p,rho,Dv); SMatrix{4,4}(F[1]*dT[1],F[2]*dT[2],F[3]*dT[3],F[4]*dT[4],F[5],F[6],F[7],F[8],F[9],F[10],F[11],F[12],F[1],F[2],F[3],F[4])
end
@inline function jv(::Val{:tB}, x,y,hd,e,cc,Hz,cr,p,rho,Dv)
    T4=_T4(x,y,e,cc,rho); dT=ForwardDiff.partials(T4); T=ForwardDiff.value(T4)
    g=CK._jac_passB(x,y,hd,T,cc,Hz,cr,p,rho,Dv); _mat(g[1]*dT[1],g[2]*dT[2],g[3]*dT[3],g[4]*dT[4])
end
