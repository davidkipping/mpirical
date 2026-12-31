include(joinpath(@__DIR__, "..", "refit_lib.jl"))
name = ARGS[1]
r = build_model(joinpath(@__DIR__, "..", "inputs", name))
m = r.model
θ = m.sample_priors(Random.default_rng())
θt = m.link(θ)
m.ℓπcallback(θt)
t = @elapsed for _ in 1:2000; m.ℓπcallback(θt); end
println(name, ": D=", m.D, "  ", round(t / 2000 * 1e6, digits=1), " µs per log-density evaluation")
