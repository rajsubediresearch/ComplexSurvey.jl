# =====================================================================
# Confidence intervals for proportions -- R's svyciprop
# =====================================================================

const CIPROP_METHODS = (:logit, :beta, :wilson, :asin, :xlogit, :mean)

struct SurveyCIProp
    var::Symbol
    estimate::Float64
    se::Float64
    ci_low::Float64
    ci_high::Float64
    method::Symbol
    level::Float64
    df::Int
    n::Int
end

estimate(e::SurveyCIProp) = e.estimate
stderror(e::SurveyCIProp) = e.se
nobs(e::SurveyCIProp)     = e.n
degf(e::SurveyCIProp)     = e.df
dof(e::SurveyCIProp)      = e.df

function confint(e::SurveyCIProp; level::Real = e.level)
    level == e.level || error("this interval was computed at level $(e.level); call " *
                              "svyciprop(...; level = $level) for another")
    return (e.ci_low, e.ci_high)
end

function Base.show(io::IO, e::SurveyCIProp)
    println(io, "svyciprop(", e.var, ")  method = :", e.method)
    println(io, "  proportion: ", round(e.estimate, sigdigits = 6),
                "   SE: ", round(e.se, sigdigits = 5))
    println(io, "  ", round(100 * e.level, digits = 1), "% CI:     (",
                round(e.ci_low, sigdigits = 6), ", ", round(e.ci_high, sigdigits = 6), ")")
    print(io,   "  df: ", e.df, "   n: ", e.n)
end

"""
    svyciprop(d, var; method = :logit, domain = nothing, level = 0.95)

Confidence interval for a proportion, for a 0/1 variable -- R's `svyciprop`.
Ordinary intervals (`estimate ± t * SE`) can leave [0, 1] and cover poorly for
rare or very common outcomes; these do not have that problem, apart from
`:mean`, which is the ordinary interval.

| `method` | interval |
|:--|:--|
| `:logit` | on the log-odds scale, from an intercept-only logistic model (R's default) |
| `:beta` | Korn and Graubard's: Clopper–Pearson with a design-based effective sample size. The one the NCHS presentation standards for proportions are based on |
| `:wilson` | Wilson's score interval with an effective sample size |
| `:asin` | on the arcsine square-root scale |
| `:xlogit` | delta method on the log-odds scale; equals `:logit` for a [`SurveyDesign`](@ref) |
| `:mean` | `estimate ± t * SE` |

`domain` is a Bool vector over all rows, for a subpopulation. Rows missing
`var` are left out. Both reduce the degrees of freedom when a stratum loses all
its PSUs but one, like `subset` in R.

R's `method = "likelihood"` is not implemented. When the estimate is exactly 0
or 1 its standard error is zero and R's intervals are undefined; `:beta` then
uses the actual sample size, which gives the ordinary Clopper–Pearson interval,
and the other methods return `NaN` limits.

```julia
svyciprop(des, :htn; method = :beta)
svyciprop(des, :htn; method = :beta, domain = df.age .>= 80)
```
"""
function svyciprop(d::AbstractSurveyDesign, var::Symbol; method::Symbol = :logit,
                   domain = nothing, level::Real = 0.95)
    method in CIPROP_METHODS || throw(ArgumentError(
        "method = :$method; must be one of " * join(string.(":", CIPROP_METHODS), ", ")))
    0 < level < 1 || error("level must lie strictly between 0 and 1")
    y = d.data[!, var]
    eltype(skipmissing(y)) <: Real && all(in((0, 1)), skipmissing(y)) ||
        error("$var must be coded 0/1")

    keep = _mask(d, y, domain)
    e = svymean(d, var; domain = keep)
    p, se, n = e.estimate, e.se, e.n
    df = degf(d, keep)
    df > 0 || error("no degrees of freedom left in this domain")
    alpha = 1 - level
    tq = -tdistinvcdf(float(df), alpha / 2)
    lo, hi = NaN, NaN
    inside = 0 < p < 1 && se > 0

    if method === :mean
        lo, hi = p - tq * se, p + tq * se
    elseif method === :beta
        neff = float(n)
        if inside
            neff = p * (1 - p) / se^2 *
                   (tdistinvcdf(float(n - 1), alpha / 2) / tdistinvcdf(float(df), alpha / 2))^2
        end
        x = neff * p
        lo = p <= 0 ? 0.0 : betainvcdf(x, neff - x + 1, alpha / 2)
        hi = p >= 1 ? 1.0 : betainvcdf(x + 1, neff - x, 1 - alpha / 2)
    elseif inside
        if method === :logit || method === :xlogit
            b = log(p / (1 - p))
            s = se / (p * (1 - p))
            if method === :logit && d isa ReplicateDesign
                # replicate refits of the intercept, as R's svyglm does
                m = svyglm(d, var, Symbol[]; subset = keep)
                b, s = m.coef[1], m.se[1]
            end
            lo, hi = 1 / (1 + exp(-(b - tq * s))), 1 / (1 + exp(-(b + tq * s)))
        elseif method === :asin
            b = asin(sqrt(p))
            s = se / (2 * sqrt(p * (1 - p)))
            lo, hi = sin(b - tq * s)^2, sin(b + tq * s)^2
        else                                    # :wilson
            neff = p * (1 - p) / se^2
            den = 1 + tq^2 / neff
            mid = p + tq^2 / (2neff)
            half = tq / (2neff) * sqrt(4neff * p * (1 - p) + tq^2)
            lo, hi = (mid - half) / den, (mid + half) / den
        end
    end
    SurveyCIProp(var, p, se, lo, hi, method, level, df, n)
end
