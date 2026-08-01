# =====================================================================
# Scalar estimate container
# =====================================================================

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
nobs(e::SurveyEstimate)      = e.n
degf(e::SurveyEstimate)      = e.df
dof(e::SurveyEstimate)       = e.df

"""
    deff(e)

Design effect: the ratio of the design-based variance to the variance a
simple random sample of the same size would have given. `nobs(e) / deff(e)`
is the effective sample size.
"""
deff(e::SurveyEstimate) = e.deff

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
    print(io,   "  deff:     ", round(e.deff, sigdigits = 5))
end
