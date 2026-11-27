# =====================================================================
# Ratio estimation
# =====================================================================

# Shared by svyratio and svyby(covmat = true). Influence of the ratio of
# totals R = Y/X:  u_i = w_i (y_i - R x_i) / X  (survey/R/multistage.R,
# svyratio.survey.design2). Rows missing either variable, or outside the
# domain, contribute zero -- R's na.rm = TRUE.
function _ratio_parts(d::AbstractSurveyDesign, num::Symbol, den::Symbol, domain)
    y = d.data[!, num]; x = d.data[!, den]
    eltype(skipmissing(y)) <: Real || error("$num is not numeric")
    eltype(skipmissing(x)) <: Real || error("$den is not numeric")
    keep = _mask(d, y, domain) .& .!ismissing.(x)
    yv = _numeric(y); xv = _numeric(x)
    w = d.weights .* keep
    X = sum(w .* xv)
    X != 0 || error("the denominator total is zero")
    R = sum(w .* yv) / X
    return R, (w .* (yv .- R .* xv)) ./ X, keep
end

"""
    svyratio(d, num, den; domain = nothing)
    svyratio(d, num => den; domain = nothing)

Ratio of two population totals, `sum(w*num) / sum(w*den)`, with its
linearization standard error -- R's `svyratio(~num, ~den, design,
na.rm = TRUE)`. Rows missing either variable are left out.

A ratio is what a mean *per unit of something else* is: sodium per 1,000
kcal, cases per person-year. It is not the mean of the per-person ratios.
"""
function svyratio(d::AbstractSurveyDesign, num::Symbol, den::Symbol; domain = nothing)
    R, u, keep = _ratio_parts(d, num, den, domain)
    se = sqrt(max(_ratio_var(d, num, den, keep, R, u), 0.0))

    # design effect as R computes it: deff(svytotal(r)) for the linearized
    # variable r = u / w, on the same SRS reference as svytotal
    n = count(keep)
    w = d.weights .* keep
    W = sum(w)
    r = [w[i] > 0 ? u[i] / w[i] : 0.0 for i in eachindex(u)]
    rbar = sum(w .* r) / W
    vbar = sum(w .* (r .- rbar) .^ 2) / W
    deff_rep = se^2 / (W^2 * _srsvar_replace(vbar, n))

    dfd = domain === nothing ? degf(d) : degf(d, domain)
    SurveyEstimate("svyratio($num/$den)", R, se, dfd, n, deff_rep, W)
end

svyratio(d::AbstractSurveyDesign, p::Pair{Symbol,Symbol}; domain = nothing) =
    svyratio(d, p.first, p.second; domain = domain)

_ratio_var(d::SurveyDesign, num, den, keep, R, u) =
    vcov_influence(d, reshape(u, :, 1))[1, 1]

# replicate ratios: the ratio of the replicate totals, as R's svyratio does
function _ratio_var(d::ReplicateDesign, num, den, keep, R, u)
    yv = _numeric(d.data[!, num]); xv = _numeric(d.data[!, den])
    Ak = d.repweights .* keep
    T = reshape((Ak' * yv) ./ (Ak' * xv), :, 1)
    return _svrvar(d, T, [R])[1, 1]
end
