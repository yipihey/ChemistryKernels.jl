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
