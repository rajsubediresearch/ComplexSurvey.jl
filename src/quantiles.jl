# =====================================================================
# Design-based quantiles.
#
# Reproduces R's `svyquantile` with its DEFAULTS: qrule = "math" (= Hyndman-
# Fan type 1, a weighted order statistic) and interval.type = "mean" (a
# Woodruff interval built from a t interval on the proportion below the
# estimated quantile).
#
# R offers twelve quantile rules and five interval types. Only the default
# pair is implemented here, deliberately: matching one pair exactly is worth
# more than approximating twelve. If you need another, use R.
#
# Note also that `svyquantile` was COMPLETELY REWRITTEN in survey 4.1, with
# the previous implementation kept as `oldsvyquantile`. This follows the
# current one, so estimates published before 2021 may not match.
#
# Algorithm, from survey/R/qrule.R and survey/R/newsvyquantile.R:
#
#   qs(x, w, p):  drop zero weights; sort by x; cumw = cumsum(w)
#                 pos     = last index with cumw <= p * sum(w), else 1
#                 posnext = pos == n ? pos : pos + 1
#                 wlow    = p - cumw[pos]/sum(w)
#   qrule_math:   wlow <= 0 ? x[pos] : x[posnext]
#
#   woodruff:     phat   = svymean(x <= qhat)          # design SE
#                 p_ci   = phat +/- t(df) * SE(phat)
#                 bounds = qrule(x, w, p_lo), qrule(x, w, p_hi)
#                 se     = (upper - lower) / (2 * t(df))
# =====================================================================

struct SurveyQuantiles
    var::Symbol
    p::Vector{Float64}
    quantile::Vector{Float64}
    ci_low::Vector{Float64}
    ci_high::Vector{Float64}
    se::Vector{Float64}
    df::Int
    n::Int
end

estimate(q::SurveyQuantiles) = q.quantile
stderror(q::SurveyQuantiles) = q.se
nobs(q::SurveyQuantiles)     = q.n
degf(q::SurveyQuantiles)     = q.df
dof(q::SurveyQuantiles)      = q.df
confint(q::SurveyQuantiles)  = (q.ci_low, q.ci_high)

DataFrames.DataFrame(q::SurveyQuantiles) =
    DataFrame(p = q.p, quantile = q.quantile,
              ci_low = q.ci_low, ci_high = q.ci_high, se = q.se)

function Base.show(io::IO, q::SurveyQuantiles)
    println(io, "svyquantile(", q.var, ")  n = ", q.n, ", df = ", q.df,
            "  [qrule = :math, interval = :mean]")
    show(io, DataFrame(q))
end

# ---------------------------------------------------------------------
# The quantile rule
# ---------------------------------------------------------------------

"""
    _qrule_math(x, w, p)

Weighted order statistic, R's `qrule_math` (identical to `qrule_hf1`).

Zero-weight observations are dropped first — that is how a domain or a
missing value is excluded, so it has to happen before the cumulative sum.
"""
function _qrule_math(x::AbstractVector{<:Real}, w::AbstractVector{<:Real}, p::Real)
    idx = findall(>(0), w)
    isempty(idx) && return NaN
    xs = x[idx]; ws = w[idx]
    ord = sortperm(xs)
    xs = xs[ord]; ws = ws[ord]

    cumw  = cumsum(ws)
    total = cumw[end]
    thresh = p * total

    # R's last(a) = max(which(a)) if any(a) else 1
    pos = 1
    @inbounds for i in eachindex(cumw)
        cumw[i] <= thresh ? (pos = i) : break
    end
    if !(cumw[1] <= thresh)
        pos = 1
    end
    posnext = pos == length(xs) ? pos : pos + 1

    wlow = p - cumw[pos] / total
    return wlow <= 0 ? xs[pos] : xs[posnext]
end

# ---------------------------------------------------------------------
# svyquantile
# ---------------------------------------------------------------------

"""
    svyquantile(d, var, p; domain = nothing, level = 0.95)

Design-based quantiles with Woodruff confidence intervals.

`p` is a probability or a vector of them. Matches R's `svyquantile` with
`qrule = "math"` and `interval.type = "mean"`, which are its defaults.

The interval is *not* symmetric around the estimate and its width is driven
by the density of observations near the quantile — where data are sparse or
piled up, it can collapse entirely. That is correct behaviour, not a failure:
NHANES tops `INDFMPIR` out at 5.00, and since over a quarter of adults sit at
the cap, the 75th percentile is exactly 5.00 with a zero-width interval.

# Example
```julia
svyquantile(des, :age, [0.25, 0.5, 0.75])
svyquantile(des, :bmi, 0.5; domain = df.sex .== "Female")
```
"""
function svyquantile(d::SurveyDesign, var::Symbol, p; domain = nothing,
                     level::Real = 0.95)
    ps = p isa Real ? [float(p)] : collect(float.(p))
    all(x -> 0 < x < 1, ps) || error("probabilities must lie strictly in (0, 1)")

    col  = d.data[!, var]
    eltype(skipmissing(col)) <: Real || error("$var is not numeric")
    keep = _mask(d, col, domain)
    n    = count(keep)
    n > 1 || error("fewer than two usable observations")

    x = _numeric(col)
    w = d.weights .* keep                  # zero weight == excluded, as in R

    # na.rm = TRUE subsets the design in R, so the df follows the usable rows
    dfd   = degf(d, keep)
    a     = (1 - level) / 2
    tcrit = -tdistinvcdf(float(dfd), a)

    W = sum(w)
    qs   = similar(ps); los = similar(ps); his = similar(ps); ses = similar(ps)

    for (k, pk) in enumerate(ps)
        qhat = _qrule_math(x, w, pk)

        # proportion at or below the estimated quantile, with its design SE
        ind = Float64[(keep[i] && x[i] <= qhat) ? 1.0 : 0.0 for i in eachindex(x)]
        phat = sum(w .* ind) / W
        U = reshape((w .* (ind .- phat)) ./ W, :, 1)
        V, lonely = vcov_influence(d, U)
        lonely > 0 && @warn "$lonely stratum/strata with a single PSU"
        se_p = sqrt(max(V[1, 1], 0.0))

        plo = phat - tcrit * se_p
        phi = phat + tcrit * se_p

        lo = plo < 0 ? NaN : _qrule_math(x, w, plo)
        hi = phi > 1 ? NaN : _qrule_math(x, w, phi)

        qs[k] = qhat; los[k] = lo; his[k] = hi
        ses[k] = (hi - lo) / (2 * tcrit)
    end

    SurveyQuantiles(var, ps, qs, los, his, ses, dfd, n)
end

"""
    svymedian(d, var; kwargs...)

Convenience wrapper for `svyquantile(d, var, 0.5)`.
"""
svymedian(d::SurveyDesign, var::Symbol; kwargs...) =
    svyquantile(d, var, 0.5; kwargs...)
