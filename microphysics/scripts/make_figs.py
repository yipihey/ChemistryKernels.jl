# Figures for docs/hd_microphysics_audit.md  (python3 scripts/make_figs.py ; matplotlib + numpy only)
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
R = "results/"; F = "figs/"
def load(fn):
    return np.loadtxt(R + fn, delimiter=",", comments="#")

# ---------- fig 1: error maps at z = 21.8
d = load("compare_z21.8.csv")
nH, T, f, h2e, hde, h2c, hdc, hds = d.T
ns = np.unique(nH); fs = np.unique(f)
def grid(v): return v.reshape(len(ns), len(fs))
ex = grid(h2e + hde); cur = grid(h2c + hdc); sub = grid(h2c + hds)
nn, ff = np.meshgrid(np.log10(ns), np.log10(fs), indexing="ij")
fig, ax = plt.subplots(2, 2, figsize=(11, 8.6), dpi=110)
im = ax[0, 0].pcolormesh(nn, ff, ex / ns[:, None], norm=SymLogNorm(linthresh=1e-30, vmin=-1e-25, vmax=1e-25), cmap="RdBu_r", shading="auto")
ax[0, 0].set_title("exact multi-level  $\\Lambda_{H_2+HD}/n_H$  [erg s$^{-1}$]\n(red cooling, blue heating)")
plt.colorbar(im, ax=ax[0, 0])
for a, (m, ttl) in zip(ax.flat[1:], ((cur, "current (H$_2$ subtraction, HD gated)"), (sub, "HD subtraction form + H$_2$ subtraction"), (grid(h2c), "H$_2$ subtraction only, vs exact H$_2$"))):
    e = (m - ex) / np.abs(ex) if "only" not in ttl else (grid(h2c) - grid(h2e)) / np.abs(grid(h2e))
    im = a.pcolormesh(nn, ff, np.clip(e, -1, 2), cmap="PuOr_r", vmin=-1, vmax=2, shading="auto")
    a.contour(nn, ff, np.abs(e), levels=[0.1], colors="k", linewidths=1.0)
    a.set_title("relative error $(\\Lambda_{cur}-\\Lambda_{ex})/|\\Lambda_{ex}|$\n" + ttl); plt.colorbar(im, ax=a)
for a in ax.flat:
    a.set_xlabel("log$_{10}$ n$_H$ [cm$^{-3}$]"); a.set_ylabel("log$_{10}$ T/T$_{CMB}$"); a.axhline(0, color="gray", lw=0.6)
fig.suptitle("z = 21.8 (T$_{CMB}$ = 62.1 K), x$_{H2}$ = 2e-3, x$_{HD}$ = 2.5e-5, x$_e$ = 1e-5;  black contour: |error| = 10 %")
fig.tight_layout(); fig.savefig(F + "fig1_cooling_maps.png"); plt.close(fig)

# ---------- fig 2: curves
fig, ax = plt.subplots(2, 2, figsize=(11, 8.2), dpi=110)
for a, n0 in zip(ax.flat, (1e3, 1e5, 1e7, 1e9)):
    i = np.argmin(abs(np.log10(ns) - np.log10(n0))); sel = (nH == ns[i])
    x = f[sel]
    a.plot(x, (h2e + hde)[sel] / ns[i], "k-", lw=2, label="exact (multi-level)")
    a.plot(x, (h2c + hdc)[sel] / ns[i], "r--", lw=1.6, label="current (HD gated)")
    a.plot(x, (h2c + hds)[sel] / ns[i], "b:", lw=1.8, label="HD subtraction form")
    a.set_xscale("log"); a.set_yscale("symlog", linthresh=1e-30); a.axvline(1, color="gray", lw=0.8)
    a.set_title("n$_H$ = %.0e cm$^{-3}$" % ns[i]); a.set_xlabel("T / T$_{CMB}$"); a.set_ylabel("$\\Lambda/n_H$ [erg s$^{-1}$]  (<0 heating)")
ax[0, 0].legend(fontsize=8); fig.suptitle("z = 21.8: H$_2$+HD net cooling"); fig.tight_layout(); fig.savefig(F + "fig2_curves.png"); plt.close(fig)

# ---------- fig 3: fit functions vs reference
c = load("data_checks.csv"); Tg = c[:, 0]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=110)
ax[0].semilogx(Tg, c[:, 1] / c[:, 2], "o-", label="HDlte / ML(J$\\leq$8)  [valid T$\\lesssim$700 K]")
ax[0].semilogx(Tg, c[:, 3] / c[:, 4], "s-", label="HDlow / ML (HD+H, Desrousseaux+18)")
ax[0].semilogx(Tg, c[:, 3] / (c[:, 4] + 0.0789 * c[:, 6] + 2e-3 * c[:, 5]), "^--", label="HDlow / ML (H + He + H$_2$ partners)")
ax[0].semilogx(Tg, c[:, 7] / c[:, 8], "d-", label="H2LTE / ML (v$\\leq$3)")
ax[0].axhspan(0.8, 1.2, color="gray", alpha=0.2); ax[0].set_ylim(0, 3); ax[0].set_xlabel("T [K]"); ax[0].set_ylabel("fit / reference"); ax[0].legend(fontsize=7)
for j, nm in ((9, "GAHI/ML(H)"), (11, "GAH2/ML(H2)"), (13, "GAHe/ML(He)"), (15, "GAHp/ML(H+)")):
    ok = c[:, j + 1] > 0
    ax[1].loglog(Tg[ok], np.where(c[ok, j] > 0, c[ok, j], np.nan) / c[ok, j + 1], "o-", label=nm)
ax[1].axhspan(0.8, 1.2, color="gray", alpha=0.2); ax[1].set_xlabel("T [K]"); ax[1].set_ylabel("H$_2$ low-density fit / reference"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(F + "fig3_data_checks.png"); plt.close(fig)

# ---------- fig 4: detailed balance
k = load("chem_detailed_balance.csv"); Tk = k[:, 0]
fig, ax = plt.subplots(figsize=(7, 4.6), dpi=110)
ax.loglog(Tk, k[:, 8], label="(k50/k51) / exp(-42.9 K/T)  [D + H+ <-> D+ + H]")
ax.loglog(Tk, k[:, 9], label="(k52/k53) / K$_{eq}$  [D+ + H2 <-> HD + H+]")
ax.loglog(Tk, k[:, 10], label="(k54/k55) / K$_{eq}$  [D + H2 <-> HD + H]")
ax.axhline(1, color="k", lw=0.8); ax.axhspan(0.8, 1.25, color="gray", alpha=0.2); ax.set_ylim(1e-1, 1e2); ax.set_xlabel("T [K]"); ax.set_ylabel("rate-pair / detailed-balance value"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(F + "fig4_detailed_balance.png"); plt.close(fig)

# ---------- fig 5: optical depth
o = load("optical_depth.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=110)
for Tv, col in ((60, "C0"), (150, "C1"), (400, "C2")):
    s = o[:, 1] == Tv
    ax[0].loglog(o[s, 0], o[s, 2], "-", color=col, label="HD J=1-0 Sobolev, T=%d K" % Tv)
    ax[0].loglog(o[s, 0], o[s, 4], "--", color=col, label="HD J=1-0 static, r=0.005 pc")
    ax[0].loglog(o[s, 0], o[s, 6], ":", color=col)
    ax[1].semilogx(o[s, 0], o[s, 8], "-", color=col, label="HD, T=%d K" % Tv); ax[1].semilogx(o[s, 0], o[s, 9], ":", color=col)
ax[0].axhline(1, color="k", lw=0.8); ax[0].set_xlabel("n$_H$ [cm$^{-3}$]"); ax[0].set_ylabel("$\\tau$ (dotted: H$_2$ S(0))"); ax[0].legend(fontsize=6)
ax[1].set_xlabel("n$_H$ [cm$^{-3}$]"); ax[1].set_ylabel("$\\Lambda_{thick}/\\Lambda_{thin}$ (dotted: H$_2$)"); ax[1].legend(fontsize=8); ax[1].set_ylim(0, 1.02)
fig.tight_layout(); fig.savefig(F + "fig5_optical_depth.png"); plt.close(fig)
print("figs done")
