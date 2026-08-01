"""
    ComplexSurvey

Design-based inference for stratified, clustered, weighted survey samples,
using Taylor-series linearization (influence functions) rather than
replicate weights.

Targets the NHANES/BRFSS/NHIS class of design: stratified, single-stage,
with-replacement, no finite population correction.
"""
module ComplexSurvey

using DataFrames
using LinearAlgebra
using Statistics
using StatsFuns: tdistinvcdf, tdistcdf, fdistcdf

export SurveyDesign, degf, nobs,
       svymean, svytotal, svyprop, svyby,
       estimate, stderror, confint, deff,
       svyglm, coeftable, coef, vcov, coefnames, waldtest,
       Binomial, Poisson, Gaussian, modelmatrix

# ---------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------

"""
    SurveyDesign(data; strata, psu, weights)

A stratified, single-stage, with-replacement survey design.

PSU identifiers are automatically nested within strata, so the recycled
`SDMVPSU` codes (1, 2) that NHANES uses are handled correctly without a
`nest=TRUE` flag.

# Example
```julia
des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
```
"""
struct SurveyDesign
    data::DataFrame
    strata::Vector{Int}       # 1-based stratum index, per row
    psu::Vector{Int}          # 1-based PSU index, unique across strata
    psu_stratum::Vector{Int}  # stratum index, per PSU
    weights::Vector{Float64}
    nstrata::Int
    npsu::Int
end

function SurveyDesign(data::DataFrame; strata::Symbol, psu::Symbol, weights::Symbol)
    hraw = data[!, strata]
    iraw = data[!, psu]
    w = Float64.(collect(data[!, weights]))

    any(ismissing, hraw) && error("missing values in strata column $strata")
    any(ismissing, iraw) && error("missing values in psu column $psu")
    any(ismissing, w)    && error("missing values in weights column $weights")
    any(<(0), w)         && error("negative weights in $weights")

    hkeys = unique(hraw)
    hmap = Dict(k => j for (j, k) in enumerate(hkeys))
    h = Int[hmap[x] for x in hraw]

    pairs = collect(zip(hraw, iraw))
    pkeys = unique(pairs)
    pmap = Dict(k => j for (j, k) in enumerate(pkeys))
    p = Int[pmap[k] for k in pairs]

    psu_stratum = zeros(Int, length(pkeys))
    for r in eachindex(h)
        psu_stratum[p[r]] = h[r]
    end

    SurveyDesign(data, h, p, psu_stratum, w, length(hkeys), length(pkeys))
end

nobs(d::SurveyDesign) = nrow(d.data)

"""
    degf(d)

Design degrees of freedom: number of PSUs minus number of strata.
For pooled NHANES 2015-2018 this is 60 - 30 = 30.
"""
degf(d::SurveyDesign) = d.npsu - d.nstrata

function Base.show(io::IO, d::SurveyDesign)
    println(io, "SurveyDesign")
    println(io, "  observations: ", nobs(d))
    println(io, "  strata:       ", d.nstrata)
    println(io, "  PSUs:         ", d.npsu)
    println(io, "  df:           ", degf(d))
    print(io,   "  sum(weights): ", sum(d.weights))
end

# ---------------------------------------------------------------------
# The variance engine
# ---------------------------------------------------------------------

"""
    vcov_influence(d, U)

Design-based covariance matrix from an `n x p` matrix of per-observation
influence contributions.

    V = sum_h  n_h/(n_h - 1) * sum_i (z_hi - zbar_h)(z_hi - zbar_h)'

where `z_hi` is the sum of influence contributions within PSU `i` of
stratum `h`. Strata with a single contributing PSU contribute nothing
(the "certainty / adjust" convention); they are counted and returned so
the caller can warn.
"""
function vcov_influence(d::SurveyDesign, U::AbstractMatrix)
    n, p = size(U)
    n == nobs(d) || throw(DimensionMismatch("influence matrix has $n rows, design has $(nobs(d))"))

    # collapse influence contributions to PSU totals
    z = zeros(Float64, d.npsu, p)
    @inbounds for r in 1:n
        i = d.psu[r]
        for c in 1:p
            z[i, c] += U[r, c]
        end
    end

    # group PSUs by stratum
    members = [Int[] for _ in 1:d.nstrata]
    for i in 1:d.npsu
        push!(members[d.psu_stratum[i]], i)
    end

    V = zeros(Float64, p, p)
    lonely = 0
    for hh in 1:d.nstrata
        idx = members[hh]
        # PSUs contributing nothing (e.g. entirely outside a domain) still
        # count toward n_h -- that is what makes domain variances correct
        nh = length(idx)
        if nh < 2
            lonely += 1
            continue
        end
        Z = @view z[idx, :]
        Zc = Z .- mean(Z, dims = 1)
        V .+= (nh / (nh - 1)) .* (Zc' * Zc)
    end
    return V, lonely
end

# ---------------------------------------------------------------------
# Estimate container
# ---------------------------------------------------------------------

struct SurveyEstimate
    label::String
    estimate::Float64
    se::Float64
    df::Int
    n::Int
    deff::Float64
end

estimate(e::SurveyEstimate)  = e.estimate
stderror(e::SurveyEstimate)  = e.se
deff(e::SurveyEstimate)      = e.deff
degf(e::SurveyEstimate)      = e.df

"""
    confint(e; level = 0.95, method = :t)

`:t` uses the design degrees of freedom (recommended). `:z` reproduces
R survey's `confint.svystat`, which defaults to `df = Inf`.
`:logit` gives a logit-transformed interval for proportions, which stays
inside [0, 1] and behaves better at low prevalence.
"""
function confint(e::SurveyEstimate; level::Real = 0.95, method::Symbol = :t)
    a = (1 - level) / 2
    q = method === :z ? -tdistinvcdf(1e8, a) : -tdistinvcdf(e.df, a)
    if method === :logit
        p = e.estimate
        (0 < p < 1) || return (NaN, NaN)
        s = e.se / (p * (1 - p))          # delta-method SE on the logit scale
        l = log(p / (1 - p))
        lo, hi = l - q * s, l + q * s
        return (1 / (1 + exp(-lo)), 1 / (1 + exp(-hi)))
    end
    return (e.estimate - q * e.se, e.estimate + q * e.se)
end

function Base.show(io::IO, e::SurveyEstimate)
    lo, hi = confint(e)
    println(io, e.label)
    println(io, "  estimate: ", round(e.estimate, sigdigits = 6))
    println(io, "  SE:       ", round(e.se, sigdigits = 6))
    println(io, "  95% CI:   (", round(lo, sigdigits = 6), ", ", round(hi, sigdigits = 6), ")")
    println(io, "  df:       ", e.df)
    println(io, "  n:        ", e.n)
    print(io,   "  deff:     ", round(e.deff, sigdigits = 5))
end

# ---------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------

# Build the analysis mask: non-missing on `var`, intersected with `domain`.
# Rows outside the mask keep zero influence -- they are NOT dropped, which
# is what preserves the stratum/PSU structure and gives correct domain SEs.
function _mask(d::SurveyDesign, y, domain)
    keep = .!ismissing.(y)
    if domain !== nothing
        length(domain) == nobs(d) ||
            throw(DimensionMismatch("domain has length $(length(domain)), design has $(nobs(d))"))
        keep = keep .& coalesce.(domain, false)
    end
    return keep
end

_numeric(y) = Float64[ismissing(v) ? 0.0 : Float64(v) for v in y]

"""
    svymean(d, var; domain = nothing)

Design-weighted mean (or proportion, for a 0/1 variable).

`domain` is a Bool vector over *all* rows of the design. Subpopulation
estimates are computed by zeroing influence contributions outside the
domain, never by dropping rows.
"""
function svymean(d::SurveyDesign, var::Symbol; domain = nothing)
    y = d.data[!, var]
    keep = _mask(d, y, domain)
    yv = _numeric(y)
    dv = Float64.(keep)
    w = d.weights

    W = sum(w .* dv)
    W > 0 || error("domain has zero total weight")
    mu = sum(w .* dv .* yv) / W

    U = reshape((w .* dv .* (yv .- mu)) ./ W, :, 1)
    V, lonely = vcov_influence(d, U)
    lonely > 0 && @warn "$lonely stratum/strata with a single PSU; variance may be understated"

    n = count(keep)
    vbar = sum(w .* dv .* (yv .- mu) .^ 2) / W       # design-weighted variance
    srsvar = vbar / (n - 1)
    se = sqrt(V[1, 1])

    SurveyEstimate("svymean($var)", mu, se, degf(d), n, se^2 / srsvar)
end

"""
    svytotal(d, var; domain = nothing)

Design-weighted population total.
"""
function svytotal(d::SurveyDesign, var::Symbol; domain = nothing)
    y = d.data[!, var]
    keep = _mask(d, y, domain)
    yv = _numeric(y)
    dv = Float64.(keep)
    w = d.weights

    tot = sum(w .* dv .* yv)
    U = reshape(w .* dv .* yv, :, 1)
    V, lonely = vcov_influence(d, U)
    lonely > 0 && @warn "$lonely stratum/strata with a single PSU; variance may be understated"

    n = count(keep)
    W = sum(w .* dv)
    mu = tot / W
    vbar = sum(w .* dv .* (yv .- mu) .^ 2) / W
    srsvar = W^2 * vbar / (n - 1)
    se = sqrt(V[1, 1])

    SurveyEstimate("svytotal($var)", tot, se, degf(d), n, se^2 / srsvar)
end

"""
    svyprop(d, var; domain = nothing)

Alias for `svymean` on a 0/1 variable. Use `confint(..., method = :logit)`
for intervals that behave sensibly near 0 or 1.
"""
svyprop(d::SurveyDesign, var::Symbol; domain = nothing) =
    svymean(d, var; domain = domain)

"""
    svyby(d, var, by; f = svymean)

Estimate `var` within each level of `by`, returning a DataFrame.
Each level is handled as a domain of the full design.
"""
function svyby(d::SurveyDesign, var::Symbol, by::Symbol; f = svymean)
    g = d.data[!, by]
    levels = sort(unique(skipmissing(g)))
    rows = NamedTuple[]
    for lv in levels
        dom = coalesce.(g .== lv, false)
        e = f(d, var; domain = dom)
        lo, hi = confint(e)
        push!(rows, (; Symbol(by) => lv, n = e.n, estimate = e.estimate,
                     se = e.se, ci_low = lo, ci_high = hi, deff = e.deff))
    end
    DataFrame(rows)
end

include("glm.jl")

end # module
