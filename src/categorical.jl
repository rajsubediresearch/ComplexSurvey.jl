# =====================================================================
# Estimates for a categorical variable: one row per level.
#
# The scalar `svymean` needs a 0/1 column, so producing a Table 1 meant
# materialising an indicator per level by hand. This does it in one call and,
# more importantly, keeps the full covariance matrix — levels of the same
# variable are negatively correlated, and any contrast between two of them
# needs those off-diagonal terms.
# =====================================================================

"""
    SurveyEstimates

Estimates for every level of a categorical variable, with their joint
covariance matrix. Returned by [`svymean`](@ref) on a non-numeric column.

Access with `estimate`, `stderror`, `vcov`, `confint`, `nobs`, `dof`, `deff`,
or convert with `DataFrame(result)`.
"""
struct SurveyEstimates
    var::Symbol
    labels::Vector{String}
    levels::Vector{Any}
    estimates::Vector{Float64}
    V::Matrix{Float64}
    df::Int
    n::Int
    deffs_replace::Vector{Float64}   # no finite-population correction
    sumw::Float64                    # sum of weights, to apply the correction
end

estimate(e::SurveyEstimates) = e.estimates
vcov(e::SurveyEstimates)     = e.V
stderror(e::SurveyEstimates) = sqrt.(max.(diag(e.V), 0.0))
nobs(e::SurveyEstimates)     = e.n
degf(e::SurveyEstimates)     = e.df
dof(e::SurveyEstimates)      = e.df
coefnames(e::SurveyEstimates) = e.labels

"""
    deff(e::SurveyEstimates; method = :default)

Per-level design effects. `:default` matches R and carries a
finite-population correction on the SRS reference; `:replace` drops it,
matching R's `deff = "replace"` — required when the weights are normalized
rather than scaled to a population. See the discussion in estimates.jl.
"""
function deff(e::SurveyEstimates; method::Symbol = :default)
    method in (:default, :replace) ||
        error("method must be :default or :replace, got $(repr(method))")
    method === :replace && return e.deffs_replace
    return _deff_apply_fpc(e.deffs_replace, e.n, e.sumw)
end

"""
    confint(e::SurveyEstimates; level = 0.95, method = :t)

Level-wise intervals. `:t` uses the design df, `:z` reproduces R's
`confint.svystat` default of `df = Inf`, `:logit` keeps proportions inside
[0, 1]. Returns `(lower, upper)` vectors.
"""
function confint(e::SurveyEstimates; level::Real = 0.95, method::Symbol = :t)
    a  = (1 - level) / 2
    q  = method === :z ? -tdistinvcdf(1e8, a) : -tdistinvcdf(e.df, a)
    se = stderror(e)
    if method === :logit
        lo = similar(e.estimates); hi = similar(e.estimates)
        for i in eachindex(e.estimates)
            p = e.estimates[i]
            if !(0 < p < 1)
                lo[i] = hi[i] = NaN
                continue
            end
            s = se[i] / (p * (1 - p))
            l = log(p / (1 - p))
            lo[i] = 1 / (1 + exp(-(l - q * s)))
            hi[i] = 1 / (1 + exp(-(l + q * s)))
        end
        return (lo, hi)
    end
    return (e.estimates .- q .* se, e.estimates .+ q .* se)
end

function DataFrames.DataFrame(e::SurveyEstimates; level::Real = 0.95,
                              method::Symbol = :t, deff_method::Symbol = :default)
    lo, hi = confint(e; level = level, method = method)
    DataFrame(level = e.levels, mean = e.estimates, se = stderror(e),
              ci_low = lo, ci_high = hi, deff = deff(e; method = deff_method))
end

function Base.show(io::IO, e::SurveyEstimates)
    println(io, "svymean(", e.var, ")  n = ", e.n, ", df = ", e.df)
    # Pick the variant directly rather than via deff(), so displaying an
    # estimate never emits a warning.
    m = _population_scaled(e.n, e.sumw) ? :default : :replace
    show(io, DataFrame(e; deff_method = m))
    m === :replace &&
        print(io, "\n(deff shown with method = :replace; weights are not population-scaled)")
end

"""
    svymean(d, var::Symbol; domain = nothing)

For a **non-numeric** `var`, returns a [`SurveyEstimates`](@ref) with one row
per level plus their joint covariance — the analogue of R's
`svymean(~factor(x), design)`.

For a numeric `var` this returns a scalar [`SurveyEstimate`](@ref) instead;
the two are separate methods.

!!! warning "Level order"
    Levels come out in **sort order**, not the order they appear in the data
    and not any order carried by the source file. For a variable with a
    meaningful ordering this is not what you want: a DHS wealth quintile read
    from CSV sorts to `middle, poorer, poorest, richer, richest`, so `middle`
    lands first. That is harmless here — every level gets its own row — but
    the same sort decides the *reference category* in [`svyglm`](@ref) and
    [`svycoxph`](@ref), where it silently reparameterises the model. Always
    pass `refs` explicitly for ordered categoricals.

# Example
```julia
svymean(des, :race_eth)
DataFrame(svymean(des, :education))
deff(svymean(des, :wealth); method = :replace)   # normalized weights
```
"""
function svymean_categorical(d::SurveyDesign, var::Symbol; domain = nothing)
    col  = d.data[!, var]
    keep = _mask(d, col, domain)
    lv   = sort(collect(unique(skipmissing(col))))
    length(lv) >= 2 || error("$var has fewer than two levels")

    w = d.weights .* keep
    W = sum(w)
    W > 0 || error("domain has zero total weight")

    # All indicators together, so the off-diagonals of V come out of the same
    # influence matrix rather than being assembled level by level.
    M = zeros(Float64, nobs(d), length(lv))
    @inbounds for (j, l) in enumerate(lv), i in eachindex(keep)
        M[i, j] = (keep[i] && !ismissing(col[i]) && col[i] == l) ? 1.0 : 0.0
    end

    phat = vec(sum(w .* M, dims = 1)) ./ W
    U = (w .* (M .- phat')) ./ W
    V, lonely = vcov_influence(d, U)
    lonely > 0 && @warn "$lonely stratum/strata with a single PSU; variance may be understated"
    V = (V .+ V') ./ 2                       # symmetry against roundoff

    n = count(keep)
    # per-level design effect, same SRS reference as the scalar case
    deffs = Float64[]
    for j in eachindex(lv)
        p = phat[j]
        vbar = sum(w .* (M[:, j] .- p) .^ 2) / W
        push!(deffs, V[j, j] / _srsvar_replace(vbar, n))
    end

    labels = [string(var, l) for l in lv]
    dfd = domain === nothing ? degf(d) : degf(d, domain)
    SurveyEstimates(var, labels, collect(lv), phat, Matrix(V), dfd, n, deffs, W)
end
