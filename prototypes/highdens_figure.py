import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d, out = sys.argv[1], sys.argv[2]
L = lambda n: np.loadtxt(f"{d}/{n}.csv", delimiter=",", skiprows=1)
# Ripamonti & Abel 2004 (MNRAS 348, 1019) Table 2: R02 radiative-transfer central-shell track
# (T_c, n_c [amu cm^-3], f_H2); n_H = 0.76 n_c
R02 = np.array([[300,9.1e6,.001],[401,7.2e7,.002],[502,1.0e9,.02],[594,5.5e9,.11],[740,2.8e10,.39],
 [913,1.4e11,.72],[1328,5.5e12,.98],[1636,4.8e13,.98],[1799,1.8e14,.96],[2007,1.1e15,.92],[2200,8.0e15,.91],[2337,4.6e16,.92]])
fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.2), dpi=100)
sty = {"thin_abn02":("0.5","--","no opacity, no CIE, ABN02"), "abn02":("C0","-","opacity+CIE, ABN02 3-body"),
 "pss83":("C3","-","opacity+CIE, PSS83"), "fh07":("C2","-","FH07"), "forrey13":("C1","-","Forrey13"),
 "pss83_ra04":("C3",":","PSS83, RA04 power-law opacity"), "pss83_nocie":("C4","-.","PSS83, no CIE")}
for k,(c,ls,lab) in sty.items():
    a = L(k)
    ax[0].loglog(a[:,0], a[:,1], c=c, ls=ls, label=lab); ax[1].semilogx(a[:,0], a[:,2], c=c, ls=ls)
    if k in ("thin_abn02","pss83","abn02"): ax[2].loglog(a[:,0], a[:,3], c=c, ls=ls)
for x in ax[:2]: x.plot(0.76*R02[:,1], R02[:,0] if x is ax[0] else R02[:,2], "ks", ms=4, label="R02 central shell (RA04 Tab. 2)")
ax[0].set(xlabel=r"$n_{\rm H}$ [cm$^{-3}$]", ylabel="T [K]", xlim=(1,1e16), ylim=(100,4000)); ax[0].legend(fontsize=6.5, loc="upper left")
ax[1].set(xlabel=r"$n_{\rm H}$ [cm$^{-3}$]", ylabel=r"$f_{\rm H_2}=2n_{\rm H_2}/n_{\rm H}$", xlim=(1e6,1e16), ylim=(0,1.05))
ax[2].set(xlabel=r"$n_{\rm H}$ [cm$^{-3}$]", ylabel=r"$x_{\rm H^+}$", xlim=(1,1e16))
for x in ax: x.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out, format="jpeg", pil_kwargs={"quality":88})
