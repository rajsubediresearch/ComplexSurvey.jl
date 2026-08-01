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
    svymean(d, var; domain = nothing)

Design-weighted mean (or proportion, for a 0/1 variable).

`domain` is a Bool vector over *all* rows of the design.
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

    dfd = domain === nothing ? degf(d) : degf(d, domain)
    SurveyEstimate("svymean($var)", mu, se, dfd, n, se^2 / srsvar)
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

    dfd = domain === nothing ? degf(d) : degf(d, domain)
    SurveyEstimate("svytotal($var)", tot, se, dfd, n, se^2 / srsvar)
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
Each level is handled as a domain of the full design, so the design df
does not shrink with the subgroup.
"""
function svyby(d::SurveyDesign, var::Symbol, by::Symbol; f = svymean)
    g = d.data[!, by]
    levels = sort(collect(unique(skipmissing(g))))
    lv_out = similar(levels, 0)
    ns = Int[]; est = Float64[]; ses = Float64[]
    los = Float64[]; his = Float64[]; dfs = Float64[]
    for lv in levels
        dom = coalesce.(g .== lv, false)
        e = f(d, var; domain = dom)
        lo, hi = confint(e)
        push!(lv_out, lv); push!(ns, e.n); push!(est, e.estimate)
        push!(ses, e.se); push!(los, lo); push!(his, hi); push!(dfs, e.deff)
    end
    out = DataFrame(level = lv_out, n = ns, estimate = est,
                    se = ses, ci_low = los, ci_high = his, deff = dfs)
    rename!(out, :level => by)
    return out
end
