"""
    svyby(d, var, by; f = svymean, deff_method = :default, covmat = false, kwargs...)

Estimate `var` within each group defined by `by`, returning a DataFrame with
one row per group (one column per grouping variable, then `n`, `estimate`,
`se`, `ci_low`, `ci_high` and `deff`).

- `by` is a Symbol or a vector of Symbols. With several, groups are every
  combination that occurs in the data, ordered as R orders them: the first
  grouping variable varies fastest. Rows missing any grouping variable are
  left out of every group.
- `f` is any estimator called as `f(d, var; domain, kwargs...)`:
  `svymean`, `svytotal`, `svyratio` (with `var = :num => :den`),
  `svymedian`, or a closure such as
  `(d, v; domain) -> svyquantile(d, v, [0.25, 0.75]; domain)`. Quantile
  results give one row per probability, with a `p` column and no `deff`.
- Each group is a domain of the full design, so the design df does not
  shrink with the subgroup.

`covmat = true` (for `svymean`, `svytotal` and `svyratio`) returns a
[`SurveyEstimates`](@ref) instead, holding the **joint** covariance of the
group estimates, ready for [`svycontrast`](@ref):

```julia
by = svyby(des, :htn, :sex; covmat = true)
svycontrast(by, ["Male" => 1, "Female" => -1])
```

Groups share PSUs, so their estimates are correlated and a difference needs
the covariance. R's `svyby(covmat = TRUE)` returns zeros off the diagonal for
linearization designs; this computes them, and agrees with R's saturated-model
route (`svyglm(y ~ 0 + group)`), which does too.

`deff_method` is passed through to [`deff`](@ref); use `:replace` when the
weights are normalized rather than population-scaled.
"""
function svyby(d::AbstractSurveyDesign, var, by; f = svymean,
               deff_method::Symbol = :default, covmat::Bool = false, kwargs...)
    bys = by isa Symbol ? [by] : collect(Symbol, by)
    isempty(bys) && error("`by` needs at least one grouping variable")
    cols = [d.data[!, b] for b in bys]
    levs = [_levels(c) for c in cols]

    # R's order: interaction() levels, first variable varying fastest
    groups = Tuple[]; masks = BitVector[]
    for combo in Iterators.product(levs...)
        m = trues(nobs(d))
        for (c, l) in zip(cols, combo)
            m .&= coalesce.(c .== l, false)
        end
        any(m) || continue
        push!(groups, combo); push!(masks, m)
    end
    isempty(groups) && error("no observations in any group of $(join(bys, ", "))")

    covmat && return _svyby_joint(d, var, bys, groups, masks, f)

    byvals = [Any[] for _ in bys]
    ps = Float64[]; ns = Int[]; est = Float64[]; ses = Float64[]
    los = Float64[]; his = Float64[]; dfs = Float64[]
    quant = false
    for (combo, dom) in zip(groups, masks)
        e = f(d, var; domain = dom, kwargs...)
        if e isa SurveyEstimate
            lo, hi = confint(e)
            for (k, l) in enumerate(combo); push!(byvals[k], l); end
            push!(ns, e.n); push!(est, e.estimate); push!(ses, e.se)
            push!(los, lo); push!(his, hi)
            push!(dfs, deff(e; method = deff_method))
        elseif e isa SurveyQuantiles
            quant = true
            for j in eachindex(e.p)
                for (k, l) in enumerate(combo); push!(byvals[k], l); end
                push!(ps, e.p[j]); push!(ns, e.n); push!(est, e.quantile[j])
                push!(ses, e.se[j]); push!(los, e.ci_low[j]); push!(his, e.ci_high[j])
            end
        else
            error("svyby: `f` returned a $(typeof(e)); it must return a " *
                  "SurveyEstimate or SurveyQuantiles. For a categorical " *
                  "variable, use svymean(d, var; domain) per group or a 0/1 indicator.")
        end
    end

    out = DataFrame()
    for (k, b) in enumerate(bys)
        out[!, b] = [v for v in byvals[k]]
    end
    quant && (out.p = ps)
    out.n = ns; out.estimate = est; out.se = ses
    out.ci_low = los; out.ci_high = his
    quant || (out.deff = dfs)
    return out
end

# Influence contributions of one domain estimate, for the joint covariance.
# Same formulas as the estimators themselves.
function _domain_influence(::typeof(svymean), d::SurveyDesign, var::Symbol, dom)
    y = d.data[!, var]
    eltype(skipmissing(y)) <: Real ||
        error("covmat = true needs a numeric variable; $var is not")
    keep = _mask(d, y, dom); yv = _numeric(y); w = d.weights .* keep
    W = sum(w); mu = sum(w .* yv) / W
    return mu, (w .* (yv .- mu)) ./ W, count(keep)
end

function _domain_influence(::typeof(svytotal), d::SurveyDesign, var::Symbol, dom)
    y = d.data[!, var]
    keep = _mask(d, y, dom); yv = _numeric(y); w = d.weights .* keep
    return sum(w .* yv), w .* yv, count(keep)
end

function _domain_influence(::typeof(svyratio), d::SurveyDesign, var::Pair, dom)
    R, U, keep = _ratio_parts(d, var.first, var.second, dom)
    return R, U, count(keep)
end

_domain_influence(f, d, var, dom) =
    error("covmat = true is available for svymean, svytotal and svyratio, not $f")

# Replicate designs: each group's estimate under every weight column at once.
# Columns of W are weight vectors; returns one estimate per column.
function _domain_thetas(::typeof(svymean), d, var::Symbol, dom, W)
    y = d.data[!, var]
    eltype(skipmissing(y)) <: Real ||
        error("covmat = true needs a numeric variable; $var is not")
    keep = _mask(d, y, dom); yv = _numeric(y)
    Wk = W .* keep
    return (Wk' * yv) ./ vec(sum(Wk, dims = 1)), count(keep)
end
function _domain_thetas(::typeof(svytotal), d, var::Symbol, dom, W)
    y = d.data[!, var]
    keep = _mask(d, y, dom)
    return (W .* keep)' * _numeric(y), count(keep)
end
function _domain_thetas(::typeof(svyratio), d, var::Pair, dom, W)
    _, _, keep = _ratio_parts(d, var.first, var.second, dom)
    Wk = W .* keep
    return (Wk' * _numeric(d.data[!, var.first])) ./
           (Wk' * _numeric(d.data[!, var.second])), count(keep)
end
_domain_thetas(f, d, var, dom, W) =
    error("covmat = true is available for svymean, svytotal and svyratio, not $f")

function _svyby_joint(d::ReplicateDesign, var, bys, groups, masks, f)
    G = length(groups)
    est = zeros(G); T = zeros(nreplicates(d), G); n = 0
    for (k, dom) in enumerate(masks)
        e, nk = _domain_thetas(f, d, var, dom, reshape(d.weights, :, 1))
        est[k] = e[1]; n += nk
        T[:, k], _ = _domain_thetas(f, d, var, dom, d.repweights)
    end
    V = _svrvar(d, T, est)
    labels = [join(string.(g), ".") for g in groups]
    what = var isa Pair ? "$(var.first)/$(var.second)" : string(var)
    SurveyEstimates(Symbol(join(bys, ".")), labels, collect(Any, labels), est, V,
                    degf(d), n, fill(NaN, G), NaN,
                    "svyby($what by $(join(bys, " + ")); $(nameof(f)))")
end

function _svyby_joint(d::SurveyDesign, var, bys, groups, masks, f)
    G = length(groups)
    est = zeros(G); U = zeros(nobs(d), G); n = 0
    for (k, dom) in enumerate(masks)
        est[k], U[:, k], nk = _domain_influence(f, d, var, dom)
        n += nk
    end
    V = vcov_influence(d, U)
    V = (V .+ V') ./ 2
    labels = [join(string.(g), ".") for g in groups]
    what = var isa Pair ? "$(var.first)/$(var.second)" : string(var)
    SurveyEstimates(Symbol(join(bys, ".")), labels, collect(Any, labels), est, V,
                    degf(d), n, fill(NaN, G), NaN,
                    "svyby($what by $(join(bys, " + ")); $(nameof(f)))")
end
