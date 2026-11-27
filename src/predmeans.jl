# =====================================================================
# Predictive margins (marginal standardization)
# =====================================================================

# d mu / d eta, as R's family objects compute it (mu.eta)
function mueta(::Binomial, eta)
    # R's C_logit_mu_eta, THRESH = 30
    (eta > _LOGIT_THRESH || eta < -_LOGIT_THRESH) && return eps(Float64)
    opexp = 1 + exp(eta)
    return exp(eta) / (opexp * opexp)
end
mueta(::Poisson, eta)  = max(exp(eta), eps(Float64))
mueta(::Gaussian, eta) = one(eta)

"""
    svypredmeans(des, y, terms, group; family = Binomial(), refs = Dict())

Predictive margins of `y` across the levels of `group`, adjusted for `terms`
-- R's `svypredmeans` (Korn & Graubard 1999), which matches SUDAAN's
`PREDMARG`.

The model `y ~ terms + group` is fitted with [`svyglm`](@ref). Then, for each
level `g`, everyone in the sample is assigned `group = g`, their fitted values
are averaged over the design, and that average is the adjusted mean (or
adjusted prevalence, for a logistic model) for `g`. The groups are compared
as if they shared the whole population's distribution of `terms`.

The variance adds two parts, as R does: the design variance of the averaged
predictions, treating the coefficients as fixed, plus `G' V(beta) G` for the
coefficients' own uncertainty, where `G` is the derivative of each margin
with respect to the coefficients. The covariance between the two parts is
ignored, which is Korn and Graubard's approximation and what R and SUDAAN
report.

`group` enters as a main effect only; it must not also appear in `terms`.
Predictions are averaged over the rows the model was fitted on -- complete on
`y`, `terms` and `group` -- because R's `svyglm` stores its design with the
incomplete rows given zero weight, and `svypredmeans` averages over that.
Returns a [`SurveyEstimates`](@ref),
one row per level, ready for [`svycontrast`](@ref):

```julia
pm = svypredmeans(des, :htn, [:age, :sex], :race_eth)
svycontrast(pm, ["Non-Hispanic Black" => 1, "Non-Hispanic White" => -1])
```
"""
function svypredmeans(des::SurveyDesign, y::Symbol, terms::AbstractVector,
                      group::Symbol; family::SurveyFamily = Binomial(),
                      refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}())
    tvars = Symbol[v for t in terms for v in _termvars(t)]
    group in tvars && error("$group is the grouping variable; leave it out of `terms`")
    eltype(skipmissing(des.data[!, group])) <: Real &&
        error("$group is numeric; svypredmeans needs a categorical grouping variable")

    allterms = Any[collect(terms); group]
    m = svyglm(des, y, allterms; family = family, refs = refs)
    X, nms, termof = designmatrix(des.data, allterms; refs = refs)
    nms == m.coefnames || error("internal: design matrix does not match the fit")

    # rows to average over: the model's own complete cases, as in R
    rows = _completecases(des.data, y, allterms)
    w = des.weights .* rows
    W = sum(w)

    gcols = findall(==(group), termof)
    lv = _levels(des.data[!, group])
    G = length(lv); p = length(m.coef)
    fits = zeros(nobs(des), G)
    D = zeros(p, G)
    for (k, l) in enumerate(lv)
        Xg = copy(X)
        Xg[:, gcols] .= 0.0
        j = findfirst(==(string(group, l)), nms)
        j === nothing || (Xg[:, j] .= 1.0)          # nothing: the reference level
        eta = Xg * m.coef
        @inbounds for i in eachindex(eta)
            fits[i, k] = rows[i] ? linkinv(family, eta[i]) : 0.0
        end
        D[:, k] = vec(sum((w .* mueta.(Ref(family), eta)) .* Xg, dims = 1)) ./ W
    end

    est = vec(sum(w .* fits, dims = 1)) ./ W
    U = (w .* (fits .- est')) ./ W
    V = vcov_influence(des, U) .+ D' * m.vcov * D
    V = (V .+ V') ./ 2

    labels = [string(l) for l in lv]
    SurveyEstimates(group, labels, collect(Any, lv), est, Matrix(V), degf(des),
                    count(rows), fill(NaN, G), NaN, "svypredmeans($y by $group)")
end
