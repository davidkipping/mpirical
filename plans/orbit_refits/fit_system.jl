# Fit one system: julia --project=jlenv --threads=4 fit_system.jl <file_name> [n_rounds=11] [n_seeds=2] [tag=""]
#
# Runs n_seeds independent parallel-tempering (Pigeons) runs from the same model,
# then writes:
#   posteriors/<file_name><tag>.csv          all samples (both runs, column `run`)
#   diagnostics/<file_name><tag>.json        convergence + summary numbers
#   plots/<file_name><tag>_resid.png         residual plot at the highest-posterior sample
# Everything is written as soon as it is available, so an interruption loses at most one system.

include(joinpath(@__DIR__, "refit_lib.jl"))
using Pigeons, MCMCDiagnosticTools, CairoMakie, Printf, Dates

const OUTDIR = @__DIR__
name = ARGS[1]
n_rounds = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 11
n_seeds = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 2
tag = length(ARGS) >= 4 ? ARGS[4] : ""
plim = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 5.0
seed_offset = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 0   # extra runs use new seeds (pooled later by merge_runs.py)
dir = joinpath(OUTDIR, "inputs", name)
for d in ("posteriors", "diagnostics", "plots", "logs")
    mkpath(joinpath(OUTDIR, d))
end
t_start = time()
logmsg(s) = (println("[$(Dates.format(now(), "HH:MM:SS"))] $name: $s"); flush(stdout))

r = build_model(dir; plim)
model, meta = r.model, r.meta
el = refelements(meta)
logmsg("model built, D = $(model.D), group $(meta.group)")

# ---- starting guesses (only a starting point for the search; never a prior)
Mtot0 = Float64(meta.mann.Mtot)
if r.isR
    q0 = meta.dr4_rpo.mass_ratio === nothing ? 0.8 : Float64(meta.dr4_rpo.mass_ratio)
    q0 = meta.dr4_primary_is_B ? 1 / q0 : q0
    q0 = clamp(q0, 0.2, 1.5)
    mA0 = Mtot0 / (1 + q0); mB0 = Mtot0 - mA0
    lf = meta.gaia_A.linear_fit
    guess = (; plx_A=Float64(lf.plx), pmra_A=Float64(lf.pmra), pmdec_A=Float64(lf.pmdec),
               Δra_A=Float64(lf.dra), Δdec_A=Float64(lf.ddec),
               bodies=(A=(; mass=mA0), B=(; mass=mB0, P=el.P * 365.25, e=el.e, i=deg2rad(el.i))),
               observations=(dr4_A=(; escale=1.0, jitter=0.05, dnu=0.0), dr4_B=(; escale=1.0, jitter=0.05, dnu=0.0)))
else
    guess = (; plx=Float64(meta.plx_new),
               bodies=(A=(; mass=clamp(Mtot0, 0.06, 2.9)), B=(; P=el.P * 365.25, e=el.e, i=deg2rad(el.i))))
end
init = try
    initialize!(model, guess)
catch err
    logmsg("initialize! with guesses failed ($(sprint(showerror, err)[1:min(end,200)])); retrying without")
    initialize!(model)
end
logmsg("initialized after $(round(time() - t_start, digits=0)) s")

# ---- derived quantities per sample
function derive(chain)
    n = size(chain, 1)
    col(k) = vec(chain[k])
    has(k) = k in names(chain)
    mA = col(:A_mass)
    mB = has(:B_mass) ? col(:B_mass) : zeros(n)
    plx = has(:plx) ? col(:plx) : col(:plx_A)
    Pd = col(:B_P)
    a_au = similar(Pd); tp = similar(Pd); ωd = similar(Pd); Ωd = similar(Pd); id = similar(Pd)
    for k in 1:n
        sysk = construct_system(model, chain, k)
        row = sysk.rows[1]
        a_au[k] = row.a; tp[k] = row.tp; ωd[k] = rad2deg(row.ω); Ωd[k] = rad2deg(row.Ω); id[k] = rad2deg(row.i)
    end
    df = DataFrame(Mtot=mA .+ mB, M_A=mA, M_B=mB, q=r.isR ? mB ./ mA : fill(NaN, n), plx=plx,
                   P_yr=Pd ./ 365.25, a_au=a_au, a_mas=a_au .* plx, e=col(:B_e), i_deg=id,
                   omega_deg=mod.(ωd, 360), Omega_deg=mod.(Ωd, 360), tp_mjd=tp,
                   logpost=col(:logpost), loglike=col(:loglike))
    for k in names(chain)
        s = String(k)
        if occursin("jitter", s) || occursin("escale", s) || occursin("dnu", s) || s in ("pflip", "rv_A", "pmra_A", "pmdec_A", "plx_A", "rv", "pmra", "pmdec")
            df[!, s] = col(k)
        end
    end
    return df
end
# ---- sampling: n_seeds independent PT runs
# Explorer (the within-copy move): "slice" = Pigeons' slice sampler (Octofitter default);
# "compose" = slice sampler followed by AutoMALA (gradient-based Langevin moves, step size
# tuned automatically), which moves far better along the narrow curved P-a-e-mass ridge.
const EXPLORER_NAME = get(ENV, "ORBIT_EXPLORER", "slice")
explorer = EXPLORER_NAME == "compose" ? Pigeons.Compose(Pigeons.SliceSampler(), Pigeons.AutoMALA()) :
           EXPLORER_NAME == "mala" ? Pigeons.AutoMALA() : Pigeons.SliceSampler()
chains = Any[]; reports = Any[]; dfs = DataFrame[]
for s in 1:n_seeds
    ts = time()
    chain, pt = octofit_pigeons(model; n_rounds, n_chains=16, n_chains_variational=16, seed=1000 + seed_offset + s,
                                show_report=false, explorer)
    push!(chains, chain)
    # save this run's samples immediately (survives a crash in a later run)
    dfr = derive(chain); dfr.run .= seed_offset + s; push!(dfs, dfr)
    CSV.write(joinpath(OUTDIR, "posteriors", name * tag * "_run$(seed_offset + s).csv"), dfr)
    rep = pt.shared.reports.summary
    last = Dict(String(c) => rep[end, c] for c in propertynames(rep))
    total_rt = sum(rep.n_tempered_restarts)
    push!(reports, (; seed=1000 + seed_offset + s, last_round=last, tempered_restarts_total=total_rt,
                     tempered_restarts_last_round=rep[end, :n_tempered_restarts],
                     global_barrier=rep[end, :global_barrier], seconds=time() - ts))
    lv = :global_barrier_variational in propertynames(rep) ? rep[end, :global_barrier_variational] : NaN
    logmsg(@sprintf("run %d: Λ=%.2f, Λ_var=%.2f, round trips (last round)=%d, total=%d, %.0f s", s, rep[end, :global_barrier],
                    lv, rep[end, :n_tempered_restarts], total_rt, time() - ts))
end

post = vcat(dfs...)
CSV.write(joinpath(OUTDIR, "posteriors", name * tag * ".csv"), post)
logmsg("posterior written ($(nrow(post)) samples)")

# ---- convergence: rank-normalised split R-hat and bulk/tail ESS across runs
keyp = r.isR ? [:Mtot, :q, :M_A, :M_B, :P_yr, :e, :plx, :a_mas] : [:Mtot, :P_yr, :e, :a_mas, :plx]
nmin = minimum(nrow.(dfs))
conv = Dict{String,Any}()
for p in keyp
    arr = reshape(hcat([d[1:nmin, p] for d in dfs]...), nmin, length(dfs), 1)
    conv[String(p)] = Dict("rhat" => rhat(arr)[1], "ess_bulk" => ess(arr; kind=:bulk)[1],
                           "ess_tail" => ess(arr; kind=:tail)[1])
end
q3(v) = quantile(v, [0.16, 0.5, 0.84])
summ = Dict{String,Any}()
for p in names(post)
    p in ("run",) && continue
    v = post[!, p]
    all(isfinite, v) || continue
    summ[p] = q3(v)
end
corr_Mq = r.isR ? cor(post.Mtot, post.q) : NaN
diag = Dict("name" => meta.name, "file" => name, "group" => meta.group, "tag" => tag, "n_rounds" => n_rounds,
            "n_seeds" => n_seeds, "plim" => plim, "n_samples" => nrow(post), "D" => model.D,
            "runs" => reports, "convergence" => conv, "summary_16_50_84" => summ, "corr_Mtot_q" => corr_Mq,
            "wall_seconds" => time() - t_start, "explorer" => EXPLORER_NAME, "octofitter_version" => string(pkgversion(Octofitter)))
# JSON has no NaN/Inf: replace non-finite numbers by `nothing` (null), recursively
clean(x::AbstractFloat) = isfinite(x) ? x : nothing
clean(x::AbstractDict) = Dict(string(k) => clean(v) for (k, v) in x)
clean(x::NamedTuple) = Dict(string(k) => clean(v) for (k, v) in pairs(x))
clean(x::AbstractVector) = [clean(v) for v in x]
clean(x::Tuple) = [clean(v) for v in x]
clean(x::Union{Integer,AbstractString,Nothing,Bool}) = x
clean(x) = string(x)
open(joinpath(OUTDIR, "diagnostics", name * tag * ".json"), "w") do io
    JSON3.pretty(io, clean(diag))
end
logmsg("diagnostics written")

# ---- residual plot at the highest-posterior sample
try
    allchain = chains[argmax([maximum(vec(c[:logpost])) for c in chains])]
    imap = argmax(vec(allchain[:logpost]))
    series = Octofitter.PosteriorSeries(model, allchain; ii=[imap])
    obsl = model.system.observations
    rel = [o for o in obsl if o isa RobustRelAstrom]
    gai = [o for o in obsl if o isa GaiaScaledDR4]
    nrow_fig = 2 + length(gai)
    fig = Figure(size=(900, 260 * nrow_fig + 40))
    ax1 = Axis(fig[1, 1], ylabel="Δsep (mas)", title="$(meta.name): residuals at highest-posterior sample (relative positions: observed − model)")
    ax2 = Axis(fig[2, 1], ylabel="ρ·ΔPA (mas)", xlabel="year")
    θm = series.θ_map
    pflip = hasproperty(θm, :pflip) ? θm.pflip : 0.0
    for (k, o) in enumerate(rel)
        ctx = Octofitter.obscontext(series, o)
        sim = Octofitter.simulate(o, ctx)
        jit = ctx.θ_obs.jitter
        # use the flipped model where that explains the point better (flip mixture)
        mx = copy(sim.ra); my = copy(sim.dec)
        flipped = falses(length(mx))
        for j in eachindex(mx)
            if o.flip[j] && hypot(o.x[j] + mx[j], o.y[j] + my[j]) < hypot(o.x[j] - mx[j], o.y[j] - my[j])
                mx[j] = -mx[j]; my[j] = -my[j]; flipped[j] = true
            end
        end
        dsep = hypot.(o.x, o.y) .- hypot.(mx, my)
        msep = hypot.(mx, my)
        dpa = mod.(rad2deg.(atan.(o.x, o.y)) .- rad2deg.(atan.(mx, my)) .+ 180, 360) .- 180
        yr = 2000 .+ (o.table.epoch .- 51544.5) ./ 365.25
        es = hypot.(o.σr, jit); et = hypot.(o.σt, jit)
        lab = replace(o.name, "rel_" => "") * " (jit $(round(jit, sigdigits=2)) mas)"
        errorbars!(ax1, yr, dsep, es; color=Cycled(k)); scatter!(ax1, yr, dsep; color=Cycled(k), label=lab,
            marker=[f ? :xcross : :circle for f in flipped])
        errorbars!(ax2, yr, deg2rad.(dpa) .* msep, et; color=Cycled(k))
        scatter!(ax2, yr, deg2rad.(dpa) .* msep; color=Cycled(k), marker=[f ? :xcross : :circle for f in flipped])
    end
    hlines!(ax1, [0]; color=:gray); hlines!(ax2, [0]; color=:gray)
    axislegend(ax1; position=:lt, labelsize=9, framevisible=false, nbanks=3)
    for (k, o) in enumerate(gai)
        ctx = Octofitter.obscontext(series, o)
        sim = Octofitter.simulate(o, ctx)
        res = o.b .- sim.along_scan
        err = sqrt.(ctx.θ_obs.escale^2 .* o.σ2 .+ ctx.θ_obs.jitter^2)
        yr = 2000 .+ (o.inner.table.epoch .- 51544.5) ./ 365.25
        ax = Axis(fig[2 + k, 1], ylabel="AL resid (mas)", xlabel="year",
                  title=@sprintf("Gaia DR4 %s: scale %.2f, jitter %.3f mas, rms %.3f mas", o.name, ctx.θ_obs.escale, ctx.θ_obs.jitter, sqrt(mean(res .^ 2))))
        errorbars!(ax, yr, res, err; color=(:black, 0.4)); scatter!(ax, yr, res; markersize=5)
        hlines!(ax, [0]; color=:gray)
    end
    save(joinpath(OUTDIR, "plots", name * tag * "_resid.png"), fig)
    logmsg("residual plot written")
catch err
    logmsg("residual plot FAILED: " * sprint(showerror, err)[1:min(end, 500)])
end
logmsg(@sprintf("done in %.1f min", (time() - t_start) / 60))
