# =====================================================================
# Linear contrasts of estimates
# =====================================================================

_cest(e::SurveyEstimates) = e.estimates
_cest(m) = coef(m)
_cdf(e::SurveyEstimates) = e.df
_cdf(m::SurveyGLM) = m.df
_cdf(m::SurveyCoxPH) = m.df_design
_cn(e::SurveyEstimates) = e.n
_cn(m) = nobs(m)

function _cweights(m, c::AbstractVector{<:Real})
    p = length(_cest(m))
    length(c) == p || throw(DimensionMismatch(
        "contrast has $(length(c)) weights, the estimate has $p: $(coefnames(m))"))
    return Float64.(c)
end

function _cweights(m, c::Union{AbstractDict,AbstractVector{<:Pair}})
    nms = coefnames(m)
    L = zeros(length(nms))
    for (k, v) in pairs(c isa AbstractDict ? c : Dict(c))
        v isa Real || error("contrast weight for $(repr(k)) is not a number")
        j = findfirst(==(string(k)), nms)
        j === nothing && error("$(repr(k)) is not among the estimates: $nms")
        L[j] += v
    end
    return L
end

# a vector of `label => contrast` pairs, where the contrasts are themselves
# vectors or name => weight collections (not single numbers)
_ismulti(c) = c isa AbstractVector{<:Pair} && !isempty(c) &&
              all(p -> !(p.second isa Real), c)

"""
    svycontrast(est, contrast; label = "contrast")

A linear combination of estimates, `sum(L .* estimate)`, with standard error
`sqrt(L' V L)` from the full covariance matrix -- R's `svycontrast`.

`est` is anything with a covariance matrix: a categorical `svymean`, an
`svyby(...; covmat = true)`, `svypredmeans`, `svyglm` or `svycoxph`.

The contrast is either a numeric vector, one weight per estimate, or weights
by name:

```julia
r = svymean(des, :race_eth)
svycontrast(r, ["race_ethNon-Hispanic White" => 1, "race_ethNon-Hispanic Black" => -1])

m = svyglm(des, :htn, [:age, :bmi])
svycontrast(m, ["age" => 10, "bmi" => 5])     # 10 years older and 5 BMI units
```

Several at once, as labelled pairs, return a [`SurveyEstimates`](@ref) with
their joint covariance:

```julia
svycontrast(r, ["white_black" => [0, 0, -1, 1, 0, 0],
                "hispanic"    => [1, 0, 0, 0, 1, 0]])
```

Only linear contrasts. For a ratio or other nonlinear function of estimates,
use the delta method on `vcov(est)`. Contrasts of `svyglm` coefficients are on
the link scale (log odds for logistic models).
"""
function svycontrast(m, c; label::AbstractString = "contrast")
    b = _cest(m); V = vcov(m)
    if _ismulti(c)
        L = reduce(hcat, [_cweights(m, p.second) for p in c])   # p x k
        est = L' * b
        VV = L' * V * L
        VV = (VV .+ VV') ./ 2
        labels = [string(p.first) for p in c]
        k = length(labels)
        return SurveyEstimates(:contrast, labels, collect(Any, labels), est,
                               Matrix(VV), _cdf(m), _cn(m), fill(NaN, k), NaN,
                               "svycontrast")
    end
    L = _cweights(m, c)
    se = sqrt(max(L' * V * L, 0.0))
    SurveyEstimate(String(label), L' * b, se, _cdf(m), _cn(m), NaN, NaN)
end
