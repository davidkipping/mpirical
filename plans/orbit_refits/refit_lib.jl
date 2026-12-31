# Orbit-refit library for the Mann+19 binaries (Octofitter v9.1 + Pigeons).
#
# Two custom observation types are defined here:
#
#  RobustRelAstrom  relative astrometry (separation, position angle) of B about A
#                   for ONE instrument class, with
#                     - an extra-noise term ("jitter", mas) added in quadrature,
#                     - a Student-t error distribution (nu = 4: heavier tails
#                       than a Gaussian, so a single bad point cannot drag the orbit),
#                     - a 180-degree "flip" mixture for speckle data: each point
#                       is either B-about-A (probability 1 - pflip) or the same
#                       pair with the two stars swapped (probability pflip).
#
#  GaiaScaledDR4    Gaia DR4 epoch astrometry of ONE resolved component, reduced
#                   to one point per transit, with
#                     - escale: a factor multiplying the per-transit errors,
#                     - jitter: an extra per-transit error (mas), shared by all
#                       CCDs of the transit (attitude/calibration noise),
#                     - dnu: a colour (chromaticity) offset times colour_factor_al,
#                     - Student-t errors per transit (nu = 4), because a few transits
#                       are grossly off (window on the wrong star).
#                   Two reductions (env ORBIT_GAIA_REDUCTION):
#                     "median" (default): per-transit median of the AGIS-used AF CCDs,
#                        error from a bootstrap of the median; escale and jitter are
#                        constrained by the scatter between transits only.
#                     "wmean" (ablation): weighted mean with the formal error; the
#                        within-transit scatter (after removing a mean and a slope)
#                        enters as an extra term that depends only on escale, which
#                        makes it the CCD-level likelihood with covariance
#                        escale^2*diag(sigma^2) + jitter^2*11'. The data show the
#                        within-transit scatter is far from white for many components,
#                        which is why this is not the default.
#
# The forward model for Gaia is Octofitter's own GaiaDR4AstromObs (absolute
# frame, tangent point from the data, perspective acceleration via rv).

using Octofitter, Distributions, CSV, DataFrames, Statistics, LinearAlgebra, Random, JSON3
using Octofitter: AbstractObs, ObsContext, Priors, Derived, solutionat
using Octofitter.Tables: columnnames
using SpecialFunctions: loggamma

const REF_EPOCH_MJD = 57936.375          # J2017.5, Gaia DR4 reference epoch
const NU_T = 4.0                         # Student-t degrees of freedom (fixed)
# "robust" (default): Student-t + flip mixture + fitted jitter.
# "gauss": plain Gaussian, no flips, no jitter (only for like-for-like checks against orbitize!).
const REL_LIKE = get(ENV, "ORBIT_REL_LIKE", "robust")

# ------------------------------------------------------------------ relative astrometry
struct RobustRelAstrom{TTable,TT,TR} <: AbstractObs
    table::TTable
    priors::Priors
    derived::Derived
    target::TT
    ref::TR
    name::String
    x::Vector{Float64}; y::Vector{Float64}          # observed Δα*, Δδ [mas]
    ur::Vector{NTuple{2,Float64}}; ut::Vector{NTuple{2,Float64}}  # radial / tangential unit vectors
    σr::Vector{Float64}; σt::Vector{Float64}        # radial, tangential errors [mas]
    flip::Vector{Bool}
end
function RobustRelAstrom(df; target, ref, name, variables=(Priors(), Derived()))
    (priors, derived) = variables
    table = Table(df)
    pa = deg2rad.(collect(Float64, table.pa)); sep = collect(Float64, table.sep)
    x = sep .* sin.(pa); y = sep .* cos.(pa)
    ur = [(sin(p), cos(p)) for p in pa]; ut = [(cos(p), -sin(p)) for p in pa]
    σr = collect(Float64, table.e_sep); σt = sep .* deg2rad.(collect(Float64, table.e_pa))
    t, r = Octofitter.refspec(target), Octofitter.refspec(ref)
    RobustRelAstrom{typeof(table),typeof(t),typeof(r)}(table, priors, derived, t, r, String(name),
        x, y, ur, ut, σr, σt, Bool.(table.flip_ok .== 1))
end
Octofitter.refspecs(o::RobustRelAstrom) = (o.target, o.ref)
Octofitter.epochs(o::RobustRelAstrom) = collect(Float64, o.table.epoch)

@inline function _lt2(rx, ry, ur, ut, σr2, σt2)
    a = rx * ur[1] + ry * ur[2]; b = rx * ut[1] + ry * ut[2]
    q = a^2 / σr2 + b^2 / σt2
    REL_LIKE == "gauss" && return -log(2π) - 0.5 * log(σr2 * σt2) - q / 2
    # bivariate Student-t (independent axes), nu = NU_T
    return loggamma((NU_T + 2) / 2) - loggamma(NU_T / 2) - log(NU_T * π) - 0.5 * log(σr2 * σt2) -
           (NU_T + 2) / 2 * log1p(q / NU_T)
end
function Octofitter.ln_like(o::RobustRelAstrom, ctx::ObsContext)
    T = Octofitter._system_number_type(ctx.θ_system)
    jit = ctx.θ_obs.jitter
    pflip = hasproperty(ctx.θ_system, :pflip) ? ctx.θ_system.pflip : zero(T)
    tg = Octofitter.ref(ctx, o.target); rf = Octofitter.ref(ctx, o.ref)
    ll = zero(T)
    for i in eachindex(o.x)
        sol = solutionat(ctx, i)
        mx = raoff(sol, tg, rf); my = decoff(sol, tg, rf)
        σr2 = o.σr[i]^2 + jit^2; σt2 = o.σt[i]^2 + jit^2
        l1 = _lt2(o.x[i] - mx, o.y[i] - my, o.ur[i], o.ut[i], σr2, σt2)
        if o.flip[i] && REL_LIKE != "gauss"
            l2 = _lt2(o.x[i] + mx, o.y[i] + my, o.ur[i], o.ut[i], σr2, σt2)
            a1 = log1p(-pflip) + l1; a2 = log(pflip) + l2
            m = max(a1, a2)
            ll += m + log(exp(a1 - m) + exp(a2 - m))
        else
            ll += l1
        end
    end
    return ll
end
function Octofitter.simulate(o::RobustRelAstrom, ctx::ObsContext)
    tg = Octofitter.ref(ctx, o.target); rf = Octofitter.ref(ctx, o.ref)
    ra = [raoff(solutionat(ctx, i), tg, rf) for i in eachindex(o.x)]
    de = [decoff(solutionat(ctx, i), tg, rf) for i in eachindex(o.x)]
    return (; ra, dec=de, epochs=o.table.epoch)
end

# ------------------------------------------------------------------ Gaia DR4 wrapper
struct GaiaScaledDR4{TI,TT,TR} <: AbstractObs
    inner::TI
    priors::Priors
    derived::Derived
    target::TT
    ref::TR
    name::String
    b::Vector{Float64}; σ2::Vector{Float64}; cf::Vector{Float64}
    sum_dof::Float64; sum_rss::Float64
end
const GAIA_REDUCTION = get(ENV, "ORBIT_GAIA_REDUCTION", "median")
function GaiaScaledDR4(df; target, ref, name, variables=(Priors(), Derived()))
    (priors, derived) = variables
    df = copy(df)
    usew = GAIA_REDUCTION == "wmean"
    if usew
        df.centroid_pos_al = df.wmean_al; df.centroid_pos_error_al = df.wmean_err
    end
    inner = GaiaDR4AstromObs(df; target, ref, name=name * "_inner",
                             tangent_point=(df.ra0[1], df.dec0[1]))
    tab = inner.table   # sorted by epoch; all columns carried along
    b = collect(Float64, tab.centroid_pos_al)
    σ2 = collect(Float64, tab.centroid_pos_error_al) .^ 2
    cf = collect(Float64, tab.colour_factor_al); cf[.!isfinite.(cf)] .= 0
    dof = usew ? sum(collect(Float64, tab.dof_within)) : 0.0
    rss = usew ? sum(collect(Float64, tab.rss)) : 0.0
    GaiaScaledDR4{typeof(inner),typeof(inner.target),typeof(inner.ref)}(inner, priors, derived,
        inner.target, inner.ref, String(name), b, σ2, cf, dof, rss)
end
Octofitter.refspecs(o::GaiaScaledDR4) = (o.target, o.ref)
Octofitter.epochs(o::GaiaScaledDR4) = collect(Float64, o.inner.table.epoch)
function _gaia_model(o::GaiaScaledDR4, ctx)
    sim = Octofitter.simulate(o.inner, ctx)
    return sim.along_scan .+ ctx.θ_obs.dnu .* o.cf
end
function Octofitter.ln_like(o::GaiaScaledDR4, ctx::ObsContext)
    T = Octofitter._system_number_type(ctx.θ_system)
    s2 = ctx.θ_obs.escale^2; j2 = ctx.θ_obs.jitter^2
    m = _gaia_model(o, ctx)
    ll = zero(T)
    # Student-t per transit (nu = NU_T): robust to the occasional transit where the
    # window caught the other star (Gl 234 has one at +130 mas and one at -150 mas)
    c = loggamma((NU_T + 1) / 2) - loggamma(NU_T / 2) - 0.5 * log(NU_T * π)
    @inbounds for i in eachindex(o.b)
        v = s2 * o.σ2[i] + j2
        ll += c - 0.5 * log(v) - (NU_T + 1) / 2 * log1p((o.b[i] - m[i])^2 / (NU_T * v))
    end
    # within-transit CCD scatter ("wmean" mode only; zero otherwise): depends only on escale
    if o.sum_dof > 0
        ll -= o.sum_dof * log(s2) / 2 + o.sum_rss / (2 * s2)
    end
    return ll
end
function Octofitter.simulate(o::GaiaScaledDR4, ctx::ObsContext)
    return (; along_scan=_gaia_model(o, ctx), epochs=o.inner.table.epoch)
end

# ------------------------------------------------------------------ model building
loadmeta(dir) = JSON3.read(read(joinpath(dir, "meta.json"), String))

function ground_obs(g::DataFrame, A, B)
    obs = Any[]
    for inst in sort(unique(g.inst))
        sub = g[g.inst .== inst, :]
        vars = REL_LIKE == "gauss" ? (@variables begin
                jitter = 0.0
            end) : (@variables begin
                jitter ~ LogUniform(0.01, 100.0)   # mas
            end)
        push!(obs, RobustRelAstrom(sub; target=B, ref=A, name="rel_$(inst)", variables=vars))
    end
    return obs
end

"""Reference orbital elements (Mann Table 5, or Dupuy & Liu for LHS1901/LSJ1735+26)."""
refelements(meta) = meta.mann.elements

function build_model(dir::AbstractString; plim=5.0)
    meta = loadmeta(dir)
    g = CSV.read(joinpath(dir, "ground.csv"), DataFrame)
    el = refelements(meta)
    Pref = el.P * 365.25
    epoch_ref = round(median(g.epoch))
    has_flip = any(g.flip_ok .== 1) && REL_LIKE != "gauss"
    isR = meta.group == "R"
    mlo, mhi = 0.05, 1.5
    A = if isR
        Body(name="A", variables=@variables begin
            mass ~ LogUniform(mlo, mhi)
        end)
    else
        # ground-only: only the total mass is constrained; it is carried on A
        Body(name="A", variables=@variables begin
            mass ~ LogUniform(0.05, 3.0)
        end)
    end
    Plo, Phi = Pref / plim, Pref * plim
    B = if isR
        Body(name="B", about=A, variables=@variables begin
            mass ~ LogUniform(mlo, mhi)
            P ~ LogUniform(Plo, Phi)          # days
            e ~ Uniform(0.0, 0.99)
            i ~ Sine()
            ω ~ UniformCircular()
            Ω ~ UniformCircular()
            θ ~ UniformCircular()
            epoch = $epoch_ref
        end)
    else
        Body(name="B", about=A, variables=@variables begin
            mass = 0.0
            P ~ LogUniform(Plo, Phi)
            e ~ Uniform(0.0, 0.99)
            i ~ Sine()
            ω ~ UniformCircular()
            Ω ~ UniformCircular()
            θ ~ UniformCircular()
            epoch = $epoch_ref
        end)
    end
    obs = ground_obs(g, A, B)
    if isR
        ga = CSV.read(joinpath(dir, "gaia_A.csv"), DataFrame)
        gb = CSV.read(joinpath(dir, "gaia_B.csv"), DataFrame)
        for (lab, df, body) in (("A", ga, A), ("B", gb, B))
            push!(obs, GaiaScaledDR4(df; target=body, ref=Barycentre, name="dr4_$(lab)",
                variables=@variables begin
                    escale ~ LogNormal(0.0, 1.0)
                    jitter ~ LogUniform(0.001, 10.0)   # mas
                    dnu ~ Normal(0.0, 0.1)             # 1/um
                end))
        end
        lf = meta.gaia_A.linear_fit
        ra0 = Float64(meta.gaia_A.ra0); dec0 = Float64(meta.gaia_A.dec0)
        dra0 = Float64(lf.dra); ddec0 = Float64(lf.ddec)
        plx0 = Float64(lf.plx); plo = 0.5plx0; phi = 1.5plx0; pmra0 = Float64(lf.pmra); pmdec0 = Float64(lf.pmdec)
        rvu = meta.dr4_rpo.rv_used_in_astrometry
        rv0, rvsd = (rvu === nothing || rvu == 0) ? (0.0, 30_000.0) : (1000 * Float64(rvu), 2_000.0)
        wpos = 50.0 + 1.5 * Float64(el.a)          # mas: anchor's catalogue offset is data-dominated
        flipline = has_flip
        vars = if flipline
            AnchoredFrame(A; ref_epoch=REF_EPOCH_MJD, variables=@variables begin
                pflip ~ Beta(1, 19)
                Δra_A ~ Normal(dra0, wpos)
                Δdec_A ~ Normal(ddec0, wpos)
                ra_A = $ra0 + Δra_A / (3.6e6 * cosd($dec0))
                dec_A = $dec0 + Δdec_A / 3.6e6
                plx_A ~ Uniform(plo, phi)
                pmra_A ~ Normal(pmra0, 200.0)
                pmdec_A ~ Normal(pmdec0, 200.0)
                rv_A ~ Normal(rv0, rvsd)
            end)
        else
            AnchoredFrame(A; ref_epoch=REF_EPOCH_MJD, variables=@variables begin
                Δra_A ~ Normal(dra0, wpos)
                Δdec_A ~ Normal(ddec0, wpos)
                ra_A = $ra0 + Δra_A / (3.6e6 * cosd($dec0))
                dec_A = $dec0 + Δdec_A / 3.6e6
                plx_A ~ Uniform(plo, phi)
                pmra_A ~ Normal(pmra0, 200.0)
                pmdec_A ~ Normal(pmdec0, 200.0)
                rv_A ~ Normal(rv0, rvsd)
            end)
        end
    else
        p0 = Float64(meta.plx_new); ep = Float64(meta.e_plx_new)
        vars = if has_flip
            @variables begin
                pflip ~ Beta(1, 19)
                plx ~ truncated(Normal(p0, ep), lower=1.0)
            end
        else
            @variables begin
                plx ~ truncated(Normal(p0, ep), lower=1.0)
            end
        end
    end
    sys = System(name=String(meta.file), bodies=[A, B], observations=obs, variables=vars)
    model = Octofitter.LogDensityModel(sys; verbosity=0)
    return (; model, meta, g, epoch_ref, isR)
end
