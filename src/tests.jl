# =====================================================================
# Tests for two-way tables and two-group means
#
# Rao-Scott corrections follow survey/R/surveychisq.R. Three variants:
#
#   :F      second-order Rao-Scott correction, X^2 / tr(Delta) referred to
#           F(d0, d0*nu) with d0 = tr(Delta)^2 / tr(Delta^2). This is R's
#           default and what gtsummary's svy.chisq.test reports.
#   :Chisq  first-order correction. NOTE: R reports the UNCORRECTED Pearson
#           X^2 as the statistic here and applies the correction only inside
#           the p-value. Surprising, but reproduced deliberately.
#   :Wald   Wald test on the cell-count contrasts; computed from the totals
#           rather than from Delta, so agreement across all three is good
#           evidence the eigenvalue machinery is right.
# =====================================================================

struct SurveyChisq <: HypothesisTest
    rowvar::Symbol
    colvar::Symbol
    statistic::Symbol
    stat::Float64
    ndf::Float64
    ddf::Float64
    p::Float64
    n::Int
    table::Matrix{Float64}   # weighted counts, scaled to the design's row count
end

function Base.show(io::IO, r::SurveyChisq)
    name = r.statistic === :Chisq ? "X-squared" : "F"
    println(io, "Design-based test of association: ", r.rowvar, " x ", r.colvar)
    println(io, "  method:  ", r.statistic === :Wald ? "Wald" : "Pearson X^2, Rao-Scott adjustment")
    print(io,   "  ", name, " = ", round(r.stat, sigdigits = 7), ", ndf = ", round(r.ndf, sigdigits = 5))
    isnan(r.ddf) || print(io, ", ddf = ", round(r.ddf, sigdigits = 6))
    println(io, ", p = ", round(r.p, sigdigits = 5))
    print(io,   "  n = ", r.n)
end

pvalue(r::SurveyChisq) = r.p
nobs(r::SurveyChisq)   = r.n
dof(r::SurveyChisq)    = r.ndf

# cell / margin indicator matrices, row index varying fastest
function _indicators(col, levels, keep)
    M = zeros(Float64, length(col), length(levels))
    @inbounds for (k, lv) in enumerate(levels), i in eachindex(col)
        M[i, k] = (keep[i] && !ismissing(col[i]) && col[i] == lv) ? 1.0 : 0.0
    end
    return M
end

"""
    svychisq(d, rowvar, colvar; statistic = :F)

Design-based test of association in a two-way table.

`statistic` is `:F` (Rao-Scott second order, the default and the one to use),
`:Chisq` (Rao-Scott first order), or `:Wald`.

# Example
```julia
svychisq(des, :htn, :education)
```
"""
function svychisq(d::AbstractSurveyDesign, rowvar::Symbol, colvar::Symbol;
                  statistic::Symbol = :F)
    statistic in (:F, :Chisq, :Wald) ||
        error("statistic must be :F, :Chisq or :Wald, got $(repr(statistic))")

    rc = d.data[!, rowvar]
    cc = d.data[!, colvar]
    rl = _levels(rc)
    cl = _levels(cc)
    nr, nc = length(rl), length(cl)
    (nr > 1 && nc > 1) || error("both variables need at least two levels")

    keep = .!ismissing.(rc) .& .!ismissing.(cc)
    ncomplete = count(keep)
    N = nobs(d)          # R uses the FULL row count here, not complete cases
    nu = degf(d)

    mr = _indicators(rc, rl, keep)
    mc = _indicators(cc, cl, keep)

    # cell indicators, ordered with the row index varying fastest
    mm = zeros(Float64, N, nr * nc)
    @inbounds for j in 1:nc, k in 1:nr
        col = (j - 1) * nr + k
        for i in 1:N
            mm[i, col] = mr[i, k] * mc[i, j]
        end
    end

    w = d.weights .* keep
    W = sum(w)
    phat = vec(sum(w .* mm, dims = 1)) ./ W

    # weighted table rescaled to N, and the ordinary Pearson statistic on it
    tab = reshape(phat .* N, nr, nc)
    rs = vec(sum(tab, dims = 2)); cs = vec(sum(tab, dims = 1)); tot = sum(tab)
    E = rs * cs' ./ tot
    X2 = sum((tab .- E) .^ 2 ./ E)

    rowidx = repeat(1:nr, nc)
    colidx = repeat(1:nc, inner = nr)

    if statistic === :Wald
        M = hcat(mm, mr, mc, Float64.(keep))
        Vt = _vcov_totals(d, M, keep)
        t = vec(sum(w .* M, dims = 1))
        cell = t[1:nr*nc]
        R = t[nr*nc+1 : nr*nc+nr]
        C = t[nr*nc+nr+1 : nr*nc+nr+nc]
        T = t[end]

        Y = [cell[m] - R[rowidx[m]] * C[colidx[m]] / T for m in 1:nr*nc]
        J = zeros(nr * nc, nr * nc + nr + nc + 1)
        @inbounds for m in 1:nr*nc
            J[m, m] = 1.0
            J[m, nr*nc + rowidx[m]]      = -C[colidx[m]] / T
            J[m, nr*nc + nr + colidx[m]] = -R[rowidx[m]] / T
            J[m, end]                    =  R[rowidx[m]] * C[colidx[m]] / T^2
        end
        Vy = J * Vt * J'
        use = [(j - 1) * nr + k for j in 2:nc for k in 2:nr]   # drop first row/col
        Yu = Y[use]; Vu = Vy[use, use]
        df1 = (nr - 1) * (nc - 1)
        stat = (Yu' * (Symmetric(Vu) \ Yu)) / df1
        p = fdistccdf(float(df1), float(nu), stat)
        return SurveyChisq(rowvar, colvar, :Wald, stat, float(df1), float(nu),
                           p, ncomplete, tab)
    end

    # ---- Rao-Scott ----
    V = _vcov_means(d, mm, keep)

    # interaction columns made orthogonal to the main-effect columns
    X1 = hcat(ones(nr * nc),
              [Float64.(rowidx .== k) for k in 2:nr]...,
              [Float64.(colidx .== j) for j in 2:nc]...)
    Xint = reduce(hcat, [Float64.((rowidx .== k) .& (colidx .== j))
                         for j in 2:nc for k in 2:nr])
    Cmat = Xint .- X1 * (X1 \ Xint)

    iD = Diagonal([p == 0 ? 0.0 : 1 / p for p in phat])
    denom = Cmat' * (iD ./ N) * Cmat
    numr  = Cmat' * iD * V * iD * Cmat
    Delta = denom \ numr

    trD  = tr(Delta)
    trD2 = tr(Delta * Delta)
    d0   = trD^2 / trD2

    if statistic === :F
        F = X2 / trD
        p = fdistccdf(d0, d0 * nu, F)
        return SurveyChisq(rowvar, colvar, :F, F, d0, d0 * nu, p, ncomplete, tab)
    else
        k = size(Delta, 2)
        p = chisqccdf(float(k), X2 / (trD / k))
        return SurveyChisq(rowvar, colvar, :Chisq, X2, float(k), NaN, p, ncomplete, tab)
    end
end

# =====================================================================
# Two-group comparison of means
# =====================================================================

struct SurveyTTest <: HypothesisTest
    var::Symbol
    by::Symbol
    difference::Float64
    se::Float64
    t::Float64
    df::Int
    p::Float64
    ci::Tuple{Float64,Float64}
    n::Int
end

pvalue(r::SurveyTTest)  = r.p
nobs(r::SurveyTTest)    = r.n
dof(r::SurveyTTest)     = r.df
stderror(r::SurveyTTest) = r.se
confint(r::SurveyTTest; level::Real = 0.95) = r.ci

function Base.show(io::IO, r::SurveyTTest)
    println(io, "Design-based t-test: ", r.var, " by ", r.by)
    println(io, "  difference: ", round(r.difference, sigdigits = 6),
                " (SE ", round(r.se, sigdigits = 5), ")")
    println(io, "  95% CI:     (", round(r.ci[1], sigdigits = 6), ", ",
                round(r.ci[2], sigdigits = 6), ")")
    println(io, "  t = ", round(r.t, sigdigits = 6), " on ", r.df, " df, p = ",
                round(r.p, sigdigits = 5))
    print(io,   "  n = ", r.n)
end

"""
    svyttest(d, var, by; level = 0.95)

Difference in the design-weighted mean of `var` between the two levels of
`by`, fitted as a survey-weighted linear model (which is what R's `svyttest`
does). `by` must be numeric 0/1 or two-level; the reported difference is
level-2 minus level-1.

Inference uses `degf(design) - 1` df, matching R.
"""
function svyttest(d::SurveyDesign, var::Symbol, by::Symbol; level::Real = 0.95)
    yc = d.data[!, var]
    gc = d.data[!, by]
    keep = .!ismissing.(yc) .& .!ismissing.(gc)
    n = count(keep)
    n > 2 || error("too few complete cases")

    levs = _levels(gc)
    length(levs) == 2 || error("$by must have exactly two levels, found $(length(levs))")

    g = Float64[(keep[i] && gc[i] == levs[2]) ? 1.0 : 0.0 for i in eachindex(keep)]
    y = Float64[ismissing(v) ? 0.0 : Float64(v) for v in yc]
    X = hcat(Float64.(keep), g)          # intercept zeroed outside the analysis set
    w = d.weights .* keep

    A = Symmetric(X' * (w .* X))
    b = A \ (X' * (w .* y))
    r = y .- X * b
    U = (w .* r) .* X
    Vu = vcov_influence(d, U)
    Ai = inv(A)
    V = Ai * Vu * Ai
    se = sqrt(max(V[2, 2], 0.0))

    df = degf(d) - 1
    t = b[2] / se
    p = 2 * tdistccdf(float(df), abs(t))
    q = -tdistinvcdf(float(df), (1 - level) / 2)
    SurveyTTest(var, by, b[2], se, t, df, p, (b[2] - q * se, b[2] + q * se), n)
end

# Replicate designs: R's svyttest fits svyglm, whose replicate refits of
# y ~ group are exactly the difference of the two replicate domain means.
function svyttest(d::ReplicateDesign, var::Symbol, by::Symbol; level::Real = 0.95)
    yc = d.data[!, var]
    gc = d.data[!, by]
    keep = .!ismissing.(yc) .& .!ismissing.(gc)
    n = count(keep)
    n > 2 || error("too few complete cases")
    levs = _levels(gc)
    length(levs) == 2 || error("$by must have exactly two levels, found $(length(levs))")

    y = _numeric(yc)
    g2 = Float64[(keep[i] && gc[i] == levs[2]) ? 1.0 : 0.0 for i in eachindex(keep)]
    g1 = Float64.(keep) .- g2
    diffof(w) = sum(w .* g2 .* y) / sum(w .* g2) - sum(w .* g1 .* y) / sum(w .* g1)

    est = diffof(d.weights)
    T = reshape([diffof(@view d.repweights[:, r]) for r in 1:nreplicates(d)], :, 1)
    se = sqrt(max(_svrvar(d, T, [est])[1, 1], 0.0))

    df = degf(d) - 1
    t = est / se
    p = 2 * tdistccdf(float(df), abs(t))
    q = -tdistinvcdf(float(df), (1 - level) / 2)
    SurveyTTest(var, by, est, se, t, df, p, (est - q * se, est + q * se), n)
end
