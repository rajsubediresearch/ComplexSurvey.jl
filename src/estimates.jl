# =====================================================================
# Scalar estimate container
# =====================================================================

struct SurveyEstimate
    label::String
    estimate::Float64
    se::Float64
    df::Int
    n::Int
    deff_replace::Float64    # design effect with NO finite-population correction
    sumw::Float64            # sum of weights, needed to apply the correction
end

estimate(e::SurveyEstimate)  = e.estimate
stderror(e::SurveyEstimate)  = e.se
nobs(e::SurveyEstimate)      = e.n
degf(e::SurveyEstimate)      = e.df
dof(e::SurveyEstimate)       = e.df

# ---------------------------------------------------------------------
# Design effect
#
# Two conventions, and the difference only shows up when the sample is a real
# fraction of the population — or when the weights carry no population scale
# at all:
#
#   :default   V_srs = vbar/(n-1) * (1 - n/N)     R's default
#   :replace   V_srs = vbar/(n-1)                 R's deff = "replace"
#
# with N the sum of weights. The estimators store the `:replace` version,
# which is always computable, and the correction is applied here.
#
# `:replace` is the right choice for with-replacement sampling and the only
# possible one when weights are normalized to sum to the sample size. DHS does
# exactly that: v005/1e6 sums to n, so (1 - n/N) collapses to zero and the
# default design effect is undefined. R returns NA there with the warning
# "Sample size greater than population size: are weights correctly scaled?".
# ---------------------------------------------------------------------

"""
    _population_scaled(n, sumw)

Whether the weights carry a population scale, i.e. whether `1 - n/sumw` is a
meaningful finite-population correction.

A bare `sumw > n` will not do. Weights normalized to sum to the sample size
land on either side of `n` by floating-point accident — in a quick simulation,
about one normalization in six sums to fractionally MORE than `n`. When that
happens `1 - n/sumw` is around 1e-16 and the design effect comes back near
1e16 instead of undefined. Which side you land on is a property of the
rounding, not of the data, so the test needs a tolerance.
"""
_population_scaled(n::Integer, sumw::Real) =
    sumw > n && !isapprox(sumw, float(n); rtol = 1e-8)

# Shared by the scalar and per-level containers so the message lives once.
function _deff_apply_fpc(deff_replace, n::Integer, sumw::Real)
    if !_population_scaled(n, sumw)
        @warn "deff is undefined when the weights sum to essentially the sample " *
              "size (sum = $(round(sumw, digits = 2)), n = $n). Weights " *
              "normalized to sum to n — as DHS does with v005/1e6 — carry no " *
              "population scale for the finite-population correction. Use " *
              "deff(e; method = :replace), which is R's deff = \"replace\"." maxlog = 1
        return deff_replace isa Number ? NaN : fill(NaN, length(deff_replace))
    end
    return deff_replace ./ (1 - n / sumw)
end

"""
    deff(e; method = :default)

Design effect: the ratio of the design-based variance to the variance a simple
random sample of the same size would have given. `nobs(e) / deff(e)` is the
effective sample size.

`:default` matches R's default and carries a finite-population correction on
the SRS reference variance. `:replace` drops it, matching R's
`deff = "replace"` — use it for with-replacement sampling, and necessarily
whenever the weights are normalized rather than scaled to a population.
"""
function deff(e::SurveyEstimate; method::Symbol = :default)
    method in (:default, :replace) ||
        error("method must be :default or :replace, got $(repr(method))")
    method === :replace && return e.deff_replace
    return _deff_apply_fpc(e.deff_replace, e.n, e.sumw)
end

"""
    confint(e; level = 0.95, method = :t)

- `:t` uses the design degrees of freedom (recommended).
- `:z` reproduces R survey's `confint.svystat`, which defaults to `df = Inf`.
  Worth knowing when diffing output against R.
- `:logit` gives a logit-transformed interval for proportions, which stays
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
    # Check the condition directly rather than calling deff(), so that merely
    # displaying an estimate never emits a warning.
    if isnan(e.deff_replace)
        print(io, "  (no design effect for this estimate)")
    elseif _population_scaled(e.n, e.sumw)
        print(io, "  deff:     ", round(e.deff_replace / (1 - e.n / e.sumw), sigdigits = 5))
    else
        print(io, "  deff:     ", round(e.deff_replace, sigdigits = 5),
              "  (method = :replace; weights are not population-scaled)")
    end
end
