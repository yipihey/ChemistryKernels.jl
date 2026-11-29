#!/usr/bin/env python3
"""CAMB/RECFAST-v2 x_e(z), T_b(z) from z=200 down to z=10 (same cosmology as gen_recfast_v2.py) for the
unified-solver IGM-history test.  Output recfast_v2_lowz.csv: z, xe, Tb_K (xe includes He+ ~ 0 at z<200)."""
import numpy as np, camb
h = 0.71
pars = camb.CAMBparams()
pars.set_cosmology(H0=71.0, ombh2=0.044*h**2, omch2=(0.27-0.044)*h**2, omk=0.0, YHe=0.24, TCMB=2.725)
pars.Reion.Reionization = False
pars.set_for_lmax(100, lens_potential_accuracy=0)
res = camb.get_background(pars)
z = np.exp(np.linspace(np.log(11.0), np.log(201.0), 400))
ev = res.get_background_redshift_evolution(z, vars=['x_e', 'T_b'], format='dict')
np.savetxt("recfast_v2_lowz.csv", np.column_stack([z, ev['x_e'], ev['T_b']]), delimiter=",", comments="# ",
           header="CAMB/RECFAST-v2 low-z reference (H0=71, Ob=0.044, Oc=0.226, YHe=0.24)\nz,xe,Tb_K", fmt="%.8e")
