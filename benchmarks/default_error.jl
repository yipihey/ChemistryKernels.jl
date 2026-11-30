# Real error of the OLD DEFAULT chemistry solver (solve_chem_device!, :subcycle, dense=false, dtfrac 0.1, itcap 5000, Float32, deuterium,
# exactly the kwargs BlockAMR.chem_level!(:full_f32) passes) against the Float64 unified rtol 1e-6 reference (evolve_cell_unified).
#   julia -t 8 --project=test benchmarks/default_error.jl [snapshot.jls] [tag]
# Parts: A) synthetic classes at production dt ladder  B) cells from a gas-zoom snapshot at per-level dt  C) one-zone free-fall  D) IGM z=200->20
using ChemistryKernels, Random, Printf, Serialization, Statistics
const CK = ChemistryKernels
const MH = CK.MH; const KB = CK.KBOLTZ; const FH = 0.755; const G = 6.674e-8; const h = 0.6766; const Om = 0.3085; const OL = 1 - Om
const H0 = 100h * 1e5 / 3.0857e24; Hz(z) = H0 * sqrt(Om * (1 + z)^3 + OL)
nHm(z) = 0.76 * 0.0488911 * h^2 * 1.87847e-29 / 1.6735e-24 * (1 + z)^3
const YR = 3.15576e7
const SOLVER = Symbol(get(ENV, "CK_SOLVER", "subcycle"))   # :subcycle = the default, :legacy = the pre-2026-11-29 default
const ETOL = parse(Float64, get(ENV, "CK_ETOL", "0.02"))   # :subcycle error tolerance (embedded ROS2 estimate)
eint(T) = KB * T / ((2 / 3) * 1.22 * MH)
Tof(e) = e * (2 / 3) * 1.22 * MH / KB

# one cell: (rho, e, HII, H2, HD, dt, z) in CGS (masses = mass densities)
mkcell(nH, T, xe, fH2, fHD, dt, z) = (rho = nH * MH / 0.76, e = eint(T), HII = xe * nH * MH, H2 = fH2 * nH * MH / 0.76, HD = fHD * nH * MH / 0.76, dt = dt, z = z)

function run_default(cs)          # batch, CPU backend, Float32, same kwargs as chem_level!
    # cells have individual dt and z -> one call per distinct (dt,z) group would be slow; use per-cell 1-element calls via threads
    out = Vector{NTuple{4,Float64}}(undef, length(cs))
    Threads.@threads for i in eachindex(cs)
        c = cs[i]
        r = Float32[c.rho]; e = Float32[c.e]; hh = Float32[c.HII]; mm = Float32[c.H2]; dd = Float32[c.HD]
        CK.solve_chem_device!(r, e, hh, mm, dd; deuterium = true, a_value = 1 / (1 + c.z), dt = c.dt, density_units = 1.0, length_units = 1.0, time_units = 1.0,
                              hubble = 100h, Om = Om, OL = OL, fh = FH, dtfrac = 0.1, itcap = 5000, backend = :cpu, precision = Float32, solver = SOLVER, etol = ETOL)
        out[i] = (Float64(e[1]), Float64(hh[1]), Float64(mm[1]), Float64(dd[1]))
    end
    return out
end
function run_ref(cs; rtol = 1e-6)
    out = Vector{NTuple{4,Float64}}(undef, length(cs))
    Threads.@threads for i in eachindex(cs)
        c = cs[i]
        r = CK.evolve_cell_unified(c.rho, c.e, c.HII, c.H2, c.HD, c.dt, c.z; hubble = 100h, Om = Om, OL = OL, fh = FH, deuterium = true, rtol = rtol, itcap = 10^7)
        out[i] = (r[1], r[2], r[3], r[4])
    end
    return out
end
q(v, p) = (s = sort(v); s[clamp(ceil(Int, p * length(s)), 1, length(s))])
relerr(a, b) = abs(a / b - 1)
function report(name, cs, d, rf; thr = (0.01, 0.03))
    @printf("--- %s (N=%d): rel. error of default vs ref; med / p90 / max ; frac>%.0f%% / >%.0f%%\n", name, length(cs), 100thr[1], 100thr[2])
    for (qn, k) in (("e(~T)", 1), ("x_e", 2), ("x_H2", 3), ("x_HD", 4))
        er = [(k == 4 && rf[i][4] <= 0) ? 0.0 : relerr(d[i][k], rf[i][k]) for i in eachindex(cs)]
        @printf("    %-6s %.2e / %.2e / %.2e ; %.3f / %.3f\n", qn, median(er), q(er, 0.9), maximum(er), mean(er .> thr[1]), mean(er .> thr[2]))
    end
end

# ---------------- A) synthetic classes, dt at the production ladder (gas_smoke s15: L0 3.1e5 yr, L3 3.9e4, L6 4.9e3, L8 1.2e3 yr; collapse run: dt/t_ff ~ 1e-3..1e-2 at the core)
function synth(kind, n, dtyr; rng = MersenneTwister(7))
    u(a, b) = 10^(a + (b - a) * rand(rng))
    out = []
    for _ in 1:n
        if kind === :igm
            nH = u(-3, 0); T = u(1.3, 3.0); xe = u(-4, -2.5); fH2 = u(-8, -5); z = 20.0; dt = dtyr * YR
        elseif kind === :halo
            nH = u(0, 4); T = u(2.3, 3.5); xe = u(-4.5, -3); fH2 = u(-5.5, -3); z = 22.0; dt = dtyr * YR
        else
            nH = u(5, 8); T = u(2.5, 3.2); xe = u(-8, -5); fH2 = u(-3.5, -2); z = 21.7; dt = dtyr * YR
        end
        push!(out, mkcell(nH, T, xe, fH2, fH2 * 1e-4, dt, z))
    end
    return out
end
function partA()
    println("=== A) synthetic classes at production dt")
    for (kind, dts) in ((:igm, (3.1e5, 3.9e4)), (:halo, (3.9e4, 1.2e3)), (:core, (1e2, 1.0)))
        for dtyr in dts
            cs = synth(kind, 1500, dtyr)
            report(@sprintf("%s dt=%.3g yr", kind, dtyr), cs, run_default(cs), run_ref(cs))
        end
    end
end

# ---------------- B) snapshot cells
function xe_model(lognH)      # from levels.csv step 460 (xe at rho_max per level) + IGM background
    pts = [(-1.0, 2.2e-4), (1.0, 1.6e-4), (3.0, 1.1e-4), (4.0, 6.5e-5), (5.0, 5e-5), (6.0, 1.3e-5), (7.0, 1e-5), (8.5, 4e-7)]
    lognH <= pts[1][1] && return pts[1][2]; lognH >= pts[end][1] && return pts[end][2]
    j = findlast(p -> p[1] <= lognH, pts); t = (lognH - pts[j][1]) / (pts[j+1][1] - pts[j][1])
    exp(log(pts[j][2]) * (1 - t) + log(pts[j+1][2]) * t)
end
function partB(snapfile, dlna, nper)
    println("=== B) snapshot ", basename(snapfile), "  (dlna_root = ", dlna, ")")
    s = deserialize(snapfile); z = s.z; nm = nHm(z); dt0 = dlna / Hz(z)
    @printf("z=%.4f nHm=%.4g dt_root=%.4g yr\n", z, nm, dt0 / YR)
    rng = MersenneTwister(11); cl = Dict(:igm_like => [], :halo => [], :dense => [])
    for ce in s.cells
        dtl = dt0 / 2^ce.l
        for i in eachindex(ce.rho)
            nH = ce.rho[i] * nm
            k = nH < 1 ? :igm_like : (nH < 1e4 ? :halo : :dense)
            push!(cl[k], (ce.l, nH, ce.T[i], ce.xH2[i], ce.xHD[i], dtl))
        end
    end
    for k in (:igm_like, :halo, :dense)
        v = cl[k]; isempty(v) && continue
        sel = length(v) > nper ? v[randperm(rng, length(v))[1:nper]] : v
        cs = [mkcell(t[2], t[3], xe_model(log10(t[2])), t[4], t[5], t[6], z) for t in sel]   # snapshot x = mass fraction of total rho
        d = run_default(cs); rf = run_ref(cs)
        lv = [t[1] for t in sel]; dts = [t[6] / YR for t in sel]
        @printf("[%s: %d of %d cells; levels %d..%d; n_H %.2g..%.2g; dt %.2g..%.2g yr]\n", k, length(cs), length(v), minimum(lv), maximum(lv), minimum(t[2] for t in sel), maximum(t[2] for t in sel), minimum(dts), maximum(dts))
        report(string(k), cs, d, rf)
        for frac in (1e-2, 1e-1)       # the same cells integrated for frac*t_ff: the accumulated (rate) error the default makes
            cs2 = [(; c..., dt = frac * sqrt(3pi / (32G * c.rho))) for c in cs]
            report(@sprintf("%s, dt = %.0e t_ff (%.3g..%.3g yr)", k, frac, minimum(c.dt for c in cs2) / YR, maximum(c.dt for c in cs2) / YR), cs2, run_default(cs2), run_ref(cs2))
        end
        # where wrong: by n_H decade
        for (lo, hi) in ((-1, 0), (0, 2), (2, 4), (4, 5), (5, 6), (6, 7), (7, 8))
            idx = [i for i in eachindex(cs) if lo <= log10(sel[i][2]) < hi]
            isempty(idx) && continue
            ee = [relerr(d[i][1], rf[i][1]) for i in idx]; eh = [relerr(d[i][3], rf[i][3]) for i in idx]; ed = [relerr(d[i][4], rf[i][4]) for i in idx]; ex = [relerr(d[i][2], rf[i][2]) for i in idx]
            @printf("      logn[%d,%d) N=%4d  e med/max %.1e/%.1e | xe %.1e/%.1e | xH2 %.1e/%.1e | xHD %.1e/%.1e\n", lo, hi, length(idx), median(ee), maximum(ee), median(ex), maximum(ex), median(eh), maximum(eh), median(ed), maximum(ed))
        end
    end
end

# ---------------- C) one-zone free-fall collapse, prescribed rho(t) (drho/dt = rho/t_ff), same dt ladder for both
function collapse(dtfrac_ff; solver, T = 300.0, xe = 2.0e-4, fH2 = 5e-4, fHD = 5e-8, marks = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
    z = 21.7; rho = 1.0 * MH / 0.76
    e = eint(T); HII = xe * 0.76 * rho; H2 = fH2 * rho; HD = fHD * rho
    mi = 1; res = []
    while mi <= length(marks)
        tff = sqrt(3pi / (32G * rho)); dt = dtfrac_ff * tff
        if solver === :default
            r = Float32[rho]; ee = Float32[e]; hh = Float32[HII]; mm = Float32[H2]; dd = Float32[HD]
            CK.solve_chem_device!(r, ee, hh, mm, dd; deuterium = true, a_value = 1 / (1 + z), dt = dt, density_units = 1.0, length_units = 1.0, time_units = 1.0, hubble = 100h, Om = Om, OL = OL, fh = FH,
                                  dtfrac = 0.1, itcap = 5000, backend = :cpu, precision = Float32, solver = SOLVER, etol = ETOL)
            e, HII, H2, HD = Float64(ee[1]), Float64(hh[1]), Float64(mm[1]), Float64(dd[1])
        else
            e, HII, H2, HD = CK.evolve_cell_unified(rho, e, HII, H2, HD, dt, z; hubble = 100h, Om = Om, OL = OL, fh = FH, deuterium = true, rtol = 1e-6, itcap = 10^7)[1:4]
        end
        # density grows by exp(dt/tff); species masses and e: adiabatic compression e *= (rho'/rho)^(2/3), masses scale with rho
        f = exp(dt / tff); rho *= f; e *= f^(2 / 3); HII *= f; H2 *= f; HD *= f
        nH = 0.76 * rho / MH
        while mi <= length(marks) && nH >= marks[mi]; push!(res, (marks[mi], Tof(e), HII / (0.76 * rho), H2 / rho / 0.76 * 0.76, HD / rho)); mi += 1; end
    end
    return res
end
function partC()
    println("=== C) one-zone free-fall collapse (T0=300 K, x_e=2e-4, f_H2=5e-4, n=1 -> 1e8), dt = frac*t_ff")
    for (fr, kw) in ((1e-2, (;)), (1e-3, (;)), (1e-2, (; T = 1000.0, xe = 1e-3, fH2 = 2e-3, fHD = 2e-7)))
        println("  start: ", kw)
        a = collapse(fr; solver = :default, kw...); b = collapse(fr; solver = :ref, kw...)
        @printf("  dt = %.0e t_ff:  n_H | T def/ref | x_e def/ref | f_H2 def/ref | f_HD def/ref | rel err T, xe, xH2, xHD\n", fr)
        for i in eachindex(a)
            @printf("   %.0e | %7.1f %7.1f | %.2e %.2e | %.2e %.2e | %.2e %.2e | %.1e %.1e %.1e %.1e\n", a[i][1], a[i][2], b[i][2], a[i][3], b[i][3], a[i][4], b[i][4], a[i][5], b[i][5],
                    relerr(a[i][2], b[i][2]), relerr(a[i][3], b[i][3]), relerr(a[i][4], b[i][4]), relerr(a[i][5], b[i][5]))
        end
    end
end

# ---------------- D) IGM z = 200 -> 20: chem (Compton, recombination, H2/HD) + adiabatic cooling by operator splitting; dlna per chem call
function igm(dlna; solver, start)
    z = 200.0; (T, xe, fH2, fHD) = start
    rho = nHm(z) * MH / 0.76; e = eint(T); HII = xe * 0.76 * rho; H2 = fH2 * rho; HD = fHD * rho
    marks = [150.0, 100.0, 70.0, 50.0, 30.0, 20.0]; mi = 1; res = []
    while z > 20
        zn = (1 + z) * exp(-dlna) - 1; dt = dlna / Hz(0.5 * (z + zn))
        if solver === :default
            r = Float32[rho]; ee = Float32[e]; hh = Float32[HII]; mm = Float32[H2]; dd = Float32[HD]
            CK.solve_chem_device!(r, ee, hh, mm, dd; deuterium = true, a_value = 1 / (1 + z), dt = dt, density_units = 1.0, length_units = 1.0, time_units = 1.0, hubble = 100h, Om = Om, OL = OL, fh = FH,
                                  dtfrac = 0.1, itcap = 5000, backend = :cpu, precision = Float32, solver = SOLVER, etol = ETOL)
            e, HII, H2, HD = Float64(ee[1]), Float64(hh[1]), Float64(mm[1]), Float64(dd[1])
        else
            e, HII, H2, HD = CK.evolve_cell_unified(rho, e, HII, H2, HD, dt, z; hubble = 100h, Om = Om, OL = OL, fh = FH, deuterium = true, rtol = 1e-6, itcap = 10^7)[1:4]
        end
        f = (1 + zn) / (1 + z); rho *= f^3; HII *= f^3; H2 *= f^3; HD *= f^3; e *= f^2; z = zn
        while mi <= length(marks) && z <= marks[mi]; push!(res, (marks[mi], Tof(e), HII / (0.76 * rho), H2 / rho, HD / rho)); mi += 1; end
    end
    return res
end
function partD()
    println("=== D) IGM z=200 -> 20 (mean density, adiabatic splitting), default vs unified-f64-1e-6; start z=200: T=466.2 K, x_e=3.357e-4, f_H2=1e-9... (see code)")
    start = (466.22, 3.3567e-4, 1.0e-9, 1.0e-14)
    for dl in (0.01, 0.002)
        a = igm(dl; solver = :default, start); b = igm(dl; solver = :ref, start)
        @printf("  dlna per chem call = %g:  z | T def/ref | x_e def/ref | f_H2 def/ref | f_HD def/ref | rel err T, xe, xH2, xHD\n", dl)
        for i in eachindex(a)
            @printf("   %5.0f | %7.3f %7.3f | %.3e %.3e | %.3e %.3e | %.2e %.2e | %.1e %.1e %.1e %.1e\n", a[i][1], a[i][2], b[i][2], a[i][3], b[i][3], a[i][4], b[i][4], a[i][5], b[i][5],
                    relerr(a[i][2], b[i][2]), relerr(a[i][3], b[i][3]), relerr(a[i][4], b[i][4]), relerr(a[i][5], b[i][5]))
        end
    end
end

function partE()   # one-zone free fall n_H = 1 -> 1e16 (both default dt ladders), default vs unified f64
    println("=== E) one-zone free-fall collapse n_H = 1 -> 1e16, solver = ", SOLVER)
    mk = [1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14, 1e16]
    for fr in (1e-2, 1e-3)
        a = collapse(fr; solver = :default, marks = mk); b = collapse(fr; solver = :ref, marks = mk)
        @printf("  dt = %.0e t_ff:  n_H | T def/ref | x_e | f_H2 | f_HD | rel err T, xe, xH2, xHD\n", fr)
        for i in eachindex(a)
            @printf("   %.0e | %9.1f %9.1f | %.2e %.2e | %.2e %.2e | %.2e %.2e | %.1e %.1e %.1e %.1e\n", a[i][1], a[i][2], b[i][2], a[i][3], b[i][3], a[i][4], b[i][4], a[i][5], b[i][5],
                    relerr(a[i][2], b[i][2]), relerr(a[i][3], b[i][3]), relerr(a[i][4], b[i][4]), relerr(a[i][5], b[i][5]))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("threads=", Threads.nthreads())
    base = "/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/s3_c19_j32/s3_c19_j32/"
    parts = isempty(ARGS) ? ["A", "B", "C", "D"] : split(ARGS[1], ",")
    "A" in parts && partA()
    if "B" in parts
        partB(base * "snap_nH1e+03_z21.7138.jls", 5e-4, 2000)
        partB(base * "snap_nH1e+06_z21.6668.jls", 1.5e-5, 2000)
    end
    "C" in parts && partC()
    "D" in parts && partD()
    "E" in parts && partE()
end
