# writes the one-zone tracks to CSV (usage: julia highdens_figure.jl out_dir); plot with highdens_figure.py
include(joinpath(@__DIR__, "highdens_collapse.jl"))
out = ARGS[1]; mkpath(out)
runs = ["thin_abn02" => nothing,
        "abn02" => HighDensity(three_body=:abn02),
        "pss83" => HighDensity(three_body=:pss83),
        "fh07" => HighDensity(three_body=:fh07),
        "forrey13" => HighDensity(three_body=:forrey13),
        "pss83_ra04" => HighDensity(three_body=:pss83, opacity=:ra04),
        "pss83_nocie" => HighDensity(three_body=:pss83, cie=false)]
for (name, hd) in runs
    r = collapse_track(; highdens = hd, n1 = 1e16, stride = 5)
    open(joinpath(out, name * ".csv"), "w") do io
        println(io, "n,T,xH2,xHII"); for i in eachindex(r.n); println(io, r.n[i], ",", r.T[i], ",", r.xH2[i], ",", r.xHII[i]); end
    end
end
