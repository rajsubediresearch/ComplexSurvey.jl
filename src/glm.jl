# =====================================================================
# Survey-weighted generalized linear models
#
# Fit by IRLS on the weighted pseudo-likelihood; variance by the
# influence-function sandwich:
#
#     A     = sum_j w_j v(mu_j) x_j x_j'          (weighted information)
#     u_j   = w_j x_j (y_j - mu_j)                (score contribution)
#     V(b)  = A^-1 * vcov_influence(U) * A^-1
#
# Inference uses t with R survey's residual df convention:
#     df = degf(design) + 1 - ncoef
# (see survey/R/survey.R:1176). This is NOT the naive n - p, and using
# n - p instead silently produces intervals that are far too narrow.
# =====================================================================

# ---------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------

abstract type SurveyFamily end

struct Binomial <: SurveyFamily end   # logit link
struct Poisson  <: SurveyFamily end   # log link
struct Gaussian <: SurveyFamily end   # identity link

# R's C_logit_linkinv, reproduced exactly (THRESH = 30 in R's family.c).
#
# Without the clamp, mu reaches exactly 1.0 in Float64 once eta > ~37, the IRLS
# weight mu*(1-mu) underflows to zero, and the information matrix goes singular.
# That is what perfect separation does: a factor level whose every observation
# shares one outcome drives its coefficient to infinity. It is not rare -- the
# NHANES 80+ stratum has two race levels with n = 2 apiece, one all cases and
# one all non-cases, and R fits it without complaint precisely because of this
# clamp. The separated coefficients still diverge (|b| grows without bound),
# but they no longer take the rest of the model down with them, and the
# coefficients of interest are unaffected.
const _LOGIT_THRESH = 30.0

function linkinv(::Binomial, eta)
    tmp = eta < -_LOGIT_THRESH ? eps(Float64) :
          (eta >  _LOGIT_THRESH ? inv(eps(Float64)) : exp(eta))
    return tmp / (1 + tmp)
end

# R's log linkinv is likewise floored away from zero
linkinv(::Poisson,  eta) = max(exp(eta), eps(Float64))
linkinv(::Gaussian, eta) = eta

# variance function v(mu)
varfun(::Binomial, mu) = mu * (1 - mu)
varfun(::Poisson,  mu) = mu
varfun(::Gaussian, mu) = one(mu)

# is the coefficient naturally reported exponentiated?
expcoef(::Binomial) = true
expcoef(::Poisson)  = true
expcoef(::Gaussian) = false

effectname(::Binomial) = "OR"
effectname(::Poisson)  = "RR"
effectname(::Gaussian) = "Coef"

# ---------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------

"""
    ModelTerm

A model term is either a `Symbol` (a main effect) or a **tuple** of `Symbol`s
(an interaction). `(:sodium_1000, :sex)` is R's `sodium_1000:sex`.

Interactions must be tuples, not vectors: a vector already means "several
terms" to `waldtest`, and allowing both would make `[:a, :b]` ambiguous.

Main effects are NOT added automatically for an interaction -- list them.
`[:sodium_1000, :sex, (:sodium_1000, :sex)]` is R's `sodium_1000 * sex`.
"""
const ModelTerm = Union{Symbol,Tuple{Vararg{Symbol}}}

_termvars(t::Symbol) = (t,)
_termvars(t) = Tuple(t)

"Key used to group columns belonging to one term, e.g. `Symbol(\"sodium_1000:sex\")`."
_termkey(t::Symbol) = t
_termkey(t) = Symbol(join(string.(t), ":"))

# columns contributed by a single variable: itself if numeric, dummies if not
function _varcols(data::DataFrame, t::Symbol, refs)
    v = data[!, t]
    if eltype(skipmissing(v)) <: Real
        return [(String(t), Float64[ismissing(x) ? 0.0 : Float64(x) for x in v])]
    end
    levs = _levels(v)
    ref = get(refs, t, first(levs))
    ref in levs || error("reference level $(repr(ref)) not found in $t; levels are $levs")
    return [(string(t, l), Float64[coalesce(x == l, false) ? 1.0 : 0.0 for x in v])
            for l in levs if l != ref]
end

# columns contributed by a term: the elementwise product across its variables,
# expanded over every combination of their dummy columns
function _termcols(data::DataFrame, t, refs)
    vars = _termvars(t)
    acc = [("", ones(Float64, nrow(data)))]
    for v in vars
        blk = _varcols(data, v, refs)
        acc = [(isempty(nm1) ? nm2 : string(nm1, ":", nm2), c1 .* c2)
               for (nm1, c1) in acc for (nm2, c2) in blk]
    end
    return acc
end

"""
    designmatrix(data, terms; refs)

Build a model matrix with an intercept. Numeric columns enter as-is;
non-numeric columns are dummy-coded against a reference level (default: the
first level in sort order, override with `refs`). Interaction terms are
tuples -- see [`ModelTerm`](@ref). Set `intercept = false` for models that
do not have one (Cox).

Column names follow R's convention (`sexFemale`, `sodium_1000:sexFemale`),
so output can be compared against `survey::svyglm` line by line.

Returns `(X, names, termof)` where `termof[k]` is the term that produced
column `k` -- what `waldtest` groups on.
"""
function designmatrix(data::DataFrame, terms::AbstractVector;
                      refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}(),
                      intercept::Bool = true)
    # Cox models have no intercept: it cancels out of the partial likelihood,
    # since the baseline hazard is left unspecified.
    cols   = intercept ? Vector{Vector{Float64}}([ones(nrow(data))]) : Vector{Vector{Float64}}()
    nms    = intercept ? String["(Intercept)"] : String[]
    termof = intercept ? Symbol[Symbol("(Intercept)")] : Symbol[]

    seen = Set{Symbol}()
    for t in terms
        t isa ModelTerm || error("model terms must be Symbols or tuples of Symbols, got $(repr(t))")
        key = _termkey(t)
        # A repeated term yields duplicate columns, a rank-deficient design
        # matrix, and a SingularException from deep inside IRLS that says
        # nothing about the cause. R never surfaces this because its formula
        # machinery collapses `y ~ x + x`; we have no formula layer, so catch
        # it here. Easy to hit when building a covariate list programmatically:
        # `[:x; setdiff(covs, [:g])]` duplicates :x if :x is still in `covs`.
        key in seen && error("term $(repr(key)) appears more than once in the " *
                             "model; duplicate terms make the design matrix " *
                             "rank deficient")
        push!(seen, key)
        for (nm, c) in _termcols(data, t, refs)
            push!(cols, c); push!(nms, nm); push!(termof, key)
        end
    end
    return reduce(hcat, cols), nms, termof
end

# rows usable for the model: complete on response and every variable appearing
# in any term (interaction terms contribute all their variables).
# Named with a leading underscore: DataFrames also exports `completecases`.
function _completecases(data::DataFrame, y::Symbol, terms::AbstractVector)
    vars = Symbol[y]
    for t in terms
        append!(vars, _termvars(t))
    end
    keep = trues(nrow(data))
    for c in unique(vars)
        col = data[!, c]
        @inbounds for i in eachindex(keep)
            keep[i] &= !ismissing(col[i])
        end
    end
    return keep
end

# ---------------------------------------------------------------------
# Fit object
# ---------------------------------------------------------------------

struct SurveyGLM
    family::SurveyFamily
    response::Symbol
    X::Matrix{Float64}
    coefnames::Vector{String}
    termof::Vector{Symbol}
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    df::Int          # residual df, R convention
    df_design::Int
    n::Int
    converged::Bool
    iters::Int
end

coef(m::SurveyGLM)         = m.coef
vcov(m::SurveyGLM)         = m.vcov
stderror(m::SurveyGLM)     = m.se
nobs(m::SurveyGLM)         = m.n
coefnames(m::SurveyGLM)    = m.coefnames
modelmatrix(m::SurveyGLM)  = m.X
response(m::SurveyGLM)     = m.response
degf(m::SurveyGLM)         = m.df
dof(m::SurveyGLM)          = length(m.coef)
dof_residual(m::SurveyGLM) = m.df

"""
    confint(m; level = 0.95, exponentiate = nothing)

Wald intervals on the residual df. `exponentiate` defaults to `true` for
logistic and Poisson fits (giving odds/rate ratios), `false` otherwise.
"""
function confint(m::SurveyGLM; level::Real = 0.95, exponentiate = nothing)
    e = exponentiate === nothing ? expcoef(m.family) : exponentiate
    q = -tdistinvcdf(m.df, (1 - level) / 2)
    lo = m.coef .- q .* m.se
    hi = m.coef .+ q .* m.se
    return e ? (exp.(lo), exp.(hi)) : (lo, hi)
end

"""
    coeftable(m; exponentiate = nothing, level = 0.95)

Results as a DataFrame: effect estimate, CI, t, p.
"""
function coeftable(m::SurveyGLM; exponentiate = nothing, level::Real = 0.95)
    e = exponentiate === nothing ? expcoef(m.family) : exponentiate
    lo, hi = confint(m; level = level, exponentiate = e)
    t = m.coef ./ m.se
    # complementary CDF, not 1 - cdf: the latter underflows to exactly 0.0
    # for large |t| (age in the NHANES models), losing the p-value entirely
    p = 2 .* tdistccdf.(m.df, abs.(t))
    est = e ? exp.(m.coef) : m.coef
    # build with a fixed column name, then rename -- a `Symbol(...) => value`
    # pair cannot be mixed with keyword arguments in a DataFrame constructor
    out = DataFrame(term = m.coefnames,
                    estimate = est,
                    ci_low = lo, ci_high = hi,
                    se = m.se, t = t, p = p)
    rename!(out, :estimate => Symbol(effectname(m.family)))
    return out
end

function Base.show(io::IO, m::SurveyGLM)
    println(io, "SurveyGLM (", typeof(m.family) |> nameof, ")")
    println(io, "  n = ", m.n, "  design df = ", m.df_design, "  residual df = ", m.df)
    m.converged || println(io, "  WARNING: IRLS did not converge in ", m.iters, " iterations")
    show(io, coeftable(m))
end

# ---------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------

"""
    svyglm(des, y, terms; family = Binomial(), refs = Dict(), subset = nothing)

Survey-weighted GLM. Rows with missing values on any model variable are
excluded by zeroing their weight and influence contribution -- never by
dropping them -- so the stratum/PSU structure, and hence the design df,
is preserved.

`subset` is a Bool vector over all rows of the design, for fitting within a
subpopulation (a stratified or subgroup model). Contributions outside it are
zeroed; the design is not rebuilt. Filtering the data frame and constructing a
new `SurveyDesign` instead would drop whole PSUs from the variance calculation
and understate the standard errors.

A subset DOES reduce the degrees of freedom when it leaves some stratum with
only one contributing PSU -- see [`degf`](@ref). Rows dropped for missingness
do not, matching R, where they never leave the design object. If you want
missingness to count too (R's `subset(des, complete.cases(...))` idiom), pass
the complete-case mask as part of `subset`.

# Example
```julia
m = svyglm(des, :htn, [:sodium_1000, :age, :sex, :race_eth];
           refs = Dict(:sex => "Male", :race_eth => "Mexican American"))
coeftable(m)

# effect modification: main effects listed explicitly, interaction as a tuple
mi = svyglm(des, :htn, [:sodium_1000, :sex, (:sodium_1000, :sex), :age];
            refs = Dict(:sex => "Male"))
waldtest(mi, (:sodium_1000, :sex))

# a model within one subgroup
mf = svyglm(des, :htn, [:sodium_1000, :age]; subset = df.sex .== "Female")
```
"""
# R's dev.resids, summed: the deviance glm.fit monitors for convergence
_ylogy(y, mu) = y > 0 ? y * log(y / mu) : 0.0
_deviance(::Binomial, y, mu, w) =
    2 * sum(w[i] * (_ylogy(y[i], mu[i]) + _ylogy(1 - y[i], 1 - mu[i])) for i in eachindex(y))
_deviance(::Poisson, y, mu, w) =
    2 * sum(w[i] * (y[i] > 0 ? y[i] * log(y[i] / mu[i]) - (y[i] - mu[i]) : mu[i])
            for i in eachindex(y))
_deviance(::Gaussian, y, mu, w) = sum(w[i] * (y[i] - mu[i])^2 for i in eachindex(y))

# IRLS on the weighted pseudo-likelihood. Rows with zero weight drop out.
#
# Two stopping rules. By default, iterate until the largest coefficient step
# is below `tol` -- tighter than R. With `rstop = true`, stop as R's glm.fit
# does: when the deviance, with weights normalised to sum to one, changes by
# less than 1e-8 relative to |deviance| + 0.1. That is what R uses for the
# replicate refits in svyglm.svyrep.design, which start from the full-sample
# estimate and often stop after a single step; matching it is what makes
# replicate standard errors agree with R's beyond three or four digits.
function _irls(X, yv, w, family, b0; maxiter::Int = 25, tol::Real = 1e-10,
               rstop::Bool = false)
    b = copy(b0)
    converged = false
    it = 0
    Wv = similar(w)
    mu = similar(w)
    if rstop
        wn = w ./ sum(w)
        devold = _deviance(family, yv, linkinv.(Ref(family), X * b), wn)
    end
    for outer it in 1:maxiter
        mul_eta = X * b
        @inbounds for i in eachindex(mu)
            mu[i] = linkinv(family, mul_eta[i])
            Wv[i] = w[i] * varfun(family, mu[i])
        end
        A = X' * (Wv .* X)
        sc = X' * (w .* (yv .- mu))
        step = try
            Symmetric(A) \ sc
        catch err
            err isa LinearAlgebra.SingularException || rethrow()
            error("information matrix is singular at IRLS iteration $it. " *
                  "Usual cause is a collinear or constant column; check for a " *
                  "factor level with no observations in this subset.")
        end
        b .+= step
        if rstop
            dev = _deviance(family, yv, linkinv.(Ref(family), X * b), wn)
            if abs(dev - devold) / (abs(dev) + 0.1) < 1e-8
                converged = true
                break
            end
            devold = dev
        elseif maximum(abs, step) < tol
            converged = true
            break
        end
    end
    return b, converged, it
end

# Taylor: the influence-function sandwich.
function _glm_vcov(des::SurveyDesign, X, yv, w, keep, b, family; kwargs...)
    eta = X * b
    mu = linkinv.(Ref(family), eta)
    Wv = w .* varfun.(Ref(family), mu)
    A = Symmetric(X' * (Wv .* X))
    U = (w .* (yv .- mu)) .* X          # n x p influence contributions
    Vu = vcov_influence(des, U)
    Ainv = inv(A)
    V = Ainv * Vu * Ainv
    return (V .+ V') ./ 2               # enforce symmetry against roundoff
end

# Replicate: refit with every replicate weight, starting from the full-sample
# estimate, as R's svyglm.svyrep.design does.
function _glm_vcov(des::ReplicateDesign, X, yv, w, keep, b, family;
                   maxiter::Int = 25, tol::Real = 1e-10)
    R = nreplicates(des)
    B = zeros(R, length(b))
    for r in 1:R
        wr = des.repweights[:, r] .* keep
        if all(iszero, wr)
            B[r, :] .= NaN
            continue
        end
        B[r, :], _, _ = _irls(X, yv, wr, family, b; maxiter = maxiter, tol = tol,
                              rstop = true)
    end
    return _svrvar(des, B, b)
end

function svyglm(des::AbstractSurveyDesign, y::Symbol, terms::AbstractVector;
                family::SurveyFamily = Binomial(),
                refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}(),
                subset = nothing,
                maxiter::Int = 25, tol::Real = 1e-10)  # 25 = R glm.fit default

    data = des.data
    keep = _completecases(data, y, terms)
    if subset !== nothing
        length(subset) == nobs(des) || throw(DimensionMismatch(
            "subset has length $(length(subset)), design has $(nobs(des))"))
        keep = keep .& coalesce.(subset, false)
    end
    n = count(keep)
    n > 0 || error("no complete cases for this model")

    X, nms, termof = designmatrix(data, terms; refs = refs)
    @inbounds for i in eachindex(keep), j in axes(X, 2)
        keep[i] || (X[i, j] = 0.0)
    end

    yraw = data[!, y]
    yv = Float64[ismissing(v) ? 0.0 : Float64(v) for v in yraw]
    w = des.weights .* keep

    p = size(X, 2)
    n > p || error("only $n complete cases for $p coefficients")

    b, converged, it = _irls(X, yv, w, family, zeros(p); maxiter = maxiter, tol = tol)
    V = _glm_vcov(des, X, yv, w, keep, b, family; maxiter = maxiter, tol = tol)
    se = sqrt.(max.(diag(V), 0.0))

    dfd = subset === nothing ? degf(des) : degf(des, subset)
    dfres = dfd + 1 - p                 # R survey convention
    dfres > 0 || @warn "residual df is $dfres; model has more coefficients than the design supports"

    SurveyGLM(family, y, X, nms, termof, b, Matrix(V), se, dfres, dfd, n, converged, it)
end

# ---------------------------------------------------------------------
# Multi-df Wald test (the regTermTest analogue)
# ---------------------------------------------------------------------

struct WaldTest
    term::Symbol
    F::Float64
    df1::Int
    df2::Int
    p::Float64
end

function Base.show(io::IO, t::WaldTest)
    print(io, "Wald test of ", t.term, ": F(", t.df1, ", ", t.df2, ") = ",
          round(t.F, sigdigits = 5), ", p = ", round(t.p, sigdigits = 4))
end

"""
    waldtest(m, term)
    waldtest(m, [term1, term2, ...])

Joint test that all coefficients belonging to the given term(s) are zero -- the test
you need for a multi-level factor like race/ethnicity, where individual
dummy p-values do not answer "does this variable matter?".

Uses the F form, `F = (b' V^-1 b) / df1` on `(df1, residual df)`, matching
`survey::regTermTest(..., method = "Wald")`. R's default denominator df for an
`svyglm` is the model's RESIDUAL df, not the design df -- see the assignment of
`model.df.residual` in survey's `regtest.R`. So a 15-coefficient model on a
30-df design tests on 16 df, not 30. Single-df tests here reproduce `t^2` from
`coeftable` exactly, which is the cheapest way to confirm this is wired up
correctly.

For an interaction, pass the tuple: `waldtest(m, (:sodium_1000, :race_eth))`
gives the joint test of effect modification across all levels -- the test that
answers "does the association differ by race?", which individual interaction
p-values do not.
"""
waldtest(m::SurveyGLM, term) = waldtest(m, [term])

function waldtest(m::SurveyGLM, terms::AbstractVector)
    keys = [_termkey(t) for t in terms]
    idx = findall(k -> k in keys, m.termof)
    isempty(idx) && error("term(s) $(keys) not in model; model terms are $(unique(m.termof))")
    b = m.coef[idx]
    V = m.vcov[idx, idx]
    df1 = length(idx)
    F = (b' * (Symmetric(V) \ b)) / df1
    p = fdistccdf(float(df1), float(m.df), F)
    label = length(keys) == 1 ? keys[1] : Symbol(join(string.(keys), " + "))
    WaldTest(label, F, df1, m.df, p)
end
