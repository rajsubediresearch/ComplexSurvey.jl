# =====================================================================
# Point estimators
#
# Each one builds an influence matrix and hands it to vcov_influence.
# Rows outside the analysis set keep zero influence -- they are NOT
# dropped, which is what preserves the stratum/PSU structure and gives
# correct domain standard errors.
# =====================================================================

function _mask(d::SurveyDesign, y, domain)
    keep = .!ismissing.(y)
    if domain !== nothing
        length(domain) == nobs(d) || throw(DimensionMismatch(
            "domain has length $(length(domain)), design has $(nobs(d))"))
        keep = keep .& coalesce.(domain, false)
    end
    return keep
end

_numeric(y) = Float64[ismissing(v) ? 0.0 : Float64(v) for v in y]

"""
    _srsvar_replace(vbar, n)

Reference variance of a simple random sample **with replacement** — the
denominator of the design effect under R's `deff = "replace"`.

R builds its default reference as `svyvar(x, design) * (N - n)/(N*n)`, where
`svyvar` carries Kish's `n/(n-1)` divisor and `N` is the sum of weights.
Multiplied out that is

    vbar/(n - 1) * (1 - n/N)

The `(1 - n/N)` term is a finite-population correction on the SRS reference,
NOT on the design variance. It is applied in `deff` rather than here, because
it needs the weights to carry a population scale and that is not always true:
DHS normalizes weights to sum to `n`, which collapses the term entirely. See
the design-effect section of estimates.jl.

Storing the uncorrected version means both conventions come from one number.
"""
_srsvar_replace(vbar::Real, n::Integer) = n > 1 ? vbar / (n - 1) : NaN

"""
    svymean(d, var; domain = nothing)

Design-weighted mean (or proportion, for a 0/1 variable).

`domain` is a Bool vector over *all* rows of the design.
"""
function svymean(d::SurveyDesign, var::Symbol; domain = nothing)
    y = d.data[!, var]
    # A non-numeric column means "one estimate per level" -- R's
    # svymean(~factor(x), design). Dispatching on the data rather than making
    # the user call a differently-named function keeps Table 1 code uniform.
    eltype(skipmissing(y)) <: Real ||
        return svymean_categorical(d, var; domain = domain)
    keep = _mask(d, y, domain)
    yv = _numeric(y)
    dv = Float64.(keep)
    w = d.weights

    W = sum(w .* dv)
    W > 0 || error("domain has zero total weight")
    mu = sum(w .* dv .* yv) / W

    U = reshape((w .* dv .* (yv .- mu)) ./ W, :, 1)
    V = vcov_influence(d, U)

    n = count(keep)
    vbar = sum(w .* dv .* (yv .- mu) .^ 2) / W       # design-weighted variance
    se = sqrt(V[1, 1])

    dfd = domain === nothing ? degf(d) : degf(d, domain)
    SurveyEstimate("svymean($var)", mu, se, dfd, n,
                   se^2 / _srsvar_replace(vbar, n), W)
end

"""
    svytotal(d, var; domain = nothing)

Design-weighted population total.

Note this is only a population total when the weights are scaled to a
population. Normalized weights (DHS `v005/1e6`, which sum to the sample size)
give a correctly computed but sample-scaled number.
"""
function svytotal(d::SurveyDesign, var::Symbol; domain = nothing)
    y = d.data[!, var]
    keep = _mask(d, y, domain)
    yv = _numeric(y)
    dv = Float64.(keep)
    w = d.weights

    tot = sum(w .* dv .* yv)
    U = reshape(w .* dv .* yv, :, 1)
    V = vcov_influence(d, U)

    n = count(keep)
    W = sum(w .* dv)
    mu = tot / W
    vbar = sum(w .* dv .* (yv .- mu) .^ 2) / W
    se = sqrt(V[1, 1])

    dfd = domain === nothing ? degf(d) : degf(d, domain)
    SurveyEstimate("svytotal($var)", tot, se, dfd, n,
                   se^2 / (W^2 * _srsvar_replace(vbar, n)), W)
end

"""
    svyprop(d, var; domain = nothing)

Alias for `svymean` on a 0/1 variable. Use `confint(..., method = :logit)`
for intervals that behave sensibly near 0 or 1.
"""
svyprop(d::SurveyDesign, var::Symbol; domain = nothing) =
    svymean(d, var; domain = domain)

# svyby lives in svyby.jl: it needs svyratio and svyquantile defined first.
