# =====================================================================
# Survey-weighted generalized linear models
#
# Fit by IRLS on the weighted pseudo-likelihood; variance by the
# influence-function sandwich:
#
#     A     = sum_j w_j m_j^2/v(mu_j) x_j x_j'        (weighted information)
#     u_j   = w_j x_j (y_j - mu_j) m_j/v(mu_j)        (score contribution)
#     V(b)  = A^-1 * vcov_influence(U) * A^-1
#
# with m_j = d mu/d eta. For the canonical links m = v, so the first factor is
# v(mu_j) and the second drops out.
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

function _checklink(family, link, allowed)
    link in allowed || throw(ArgumentError(
        "$family has no link :$link; use one of " * join(string.(":", allowed), ", ")))
    return link
end

"""
    Binomial(link = :logit)

Binary outcomes. Links: `:logit` (odds ratios), `:log` (prevalence or risk
ratios), `:identity` (prevalence or risk differences), `:probit`, `:cloglog`.
"""
struct Binomial <: SurveyFamily
    link::Symbol
    Binomial(link::Symbol = :logit) =
        new(_checklink("Binomial", link, (:logit, :log, :identity, :probit, :cloglog)))
end

"""
    Poisson(link = :log)

Counts and rates; with `offset =` in [`svyglm`](@ref), rates per unit of
person-time. Also gives prevalence ratios for a binary outcome when
`Binomial(:log)` will not converge. Links: `:log`, `:identity`.
"""
struct Poisson <: SurveyFamily
    link::Symbol
    Poisson(link::Symbol = :log) = new(_checklink("Poisson", link, (:log, :identity)))
end

"""
    Gaussian(link = :identity)

Continuous outcomes. Links: `:identity`, `:log`.
"""
struct Gaussian <: SurveyFamily
    link::Symbol
    Gaussian(link::Symbol = :identity) =
        new(_checklink("Gaussian", link, (:identity, :log)))
end

# is this the family's canonical link?
_canonical(f::Binomial) = f.link === :logit
_canonical(f::Poisson)  = f.link === :log
_canonical(f::Gaussian) = f.link === :identity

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

function linkinv(f::Binomial, eta)
    f.link === :logit || return _linkinv(f.link, eta)
    tmp = eta < -_LOGIT_THRESH ? eps(Float64) :
          (eta >  _LOGIT_THRESH ? inv(eps(Float64)) : exp(eta))
    return tmp / (1 + tmp)
end

# the other links, with R's bounds (make.link in R's stats package)
function _linkinv(link::Symbol, eta)
    link === :log && return max(exp(eta), eps(Float64))
    link === :identity && return float(eta)
    if link === :probit
        t = -norminvcdf(eps(Float64))
        return normcdf(clamp(eta, -t, t))
    end
    # :cloglog
    return clamp(-expm1(-exp(eta)), eps(Float64), 1 - eps(Float64))
end

linkinv(f::Poisson,  eta) = _linkinv(f.link, eta)
linkinv(f::Gaussian, eta) = _linkinv(f.link, eta)

# eta from mu, for starting values
function _linkfun(link::Symbol, mu)
    link === :logit && return log(mu / (1 - mu))
    link === :log && return log(mu)
    link === :probit && return norminvcdf(mu)
    link === :cloglog && return log(-log1p(-mu))
    return float(mu)
end

# d mu / d eta, as R's family objects compute it (mu.eta)
function mueta(f::Binomial, eta)
    f.link === :logit || return _mueta(f.link, eta)
    # R's C_logit_mu_eta, THRESH = 30
    (eta > _LOGIT_THRESH || eta < -_LOGIT_THRESH) && return eps(Float64)
    opexp = 1 + exp(eta)
    return exp(eta) / (opexp * opexp)
end
function _mueta(link::Symbol, eta)
    link === :log && return max(exp(eta), eps(Float64))
    link === :identity && return one(float(eta))
    link === :probit && return max(normpdf(eta), eps(Float64))
    e = exp(min(eta, 700.0))                    # :cloglog
    return max(e * exp(-e), eps(Float64))
end
mueta(f::Poisson, eta)  = _mueta(f.link, eta)
mueta(f::Gaussian, eta) = _mueta(f.link, eta)

# can these fitted values occur? Links that do not respect the outcome's range
# (log-binomial, identity) step outside it during fitting
_validmu(::Binomial, mu) = 0 < mu < 1
_validmu(::Poisson,  mu) = 0 < mu < Inf
_validmu(::Gaussian, mu) = isfinite(mu)

# IRLS weight and score factor per unit of survey weight
_irlsweight(f, eta, mu) = _canonical(f) ? varfun(f, mu) : mueta(f, eta)^2 / varfun(f, mu)
_scorefactor(f, eta, mu) = _canonical(f) ? 1.0 : mueta(f, eta) / varfun(f, mu)

# variance function v(mu)
varfun(::Binomial, mu) = mu * (1 - mu)
varfun(::Poisson,  mu) = mu
varfun(::Gaussian, mu) = one(mu)

# is the coefficient naturally reported exponentiated?
expcoef(f::SurveyFamily) = f.link === :log || f.link === :logit

effectname(f::SurveyFamily) = f.link === :logit ? "OR" :
                              f.link !== :log ? "Coef" :
                              f isa Gaussian ? "Ratio" : "RR"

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
function _varcols(data::DataFrame, t::Symbol, refs, levels = nothing)
    v = data[!, t]
    if levels !== nothing                      # new data, coded as in a fitted model
        if haskey(levels, t)
            extra = [x for x in unique(skipmissing(v)) if !any(isequal(x), levels[t])]
            isempty(extra) || error("$t has levels the model was not fitted with: $extra")
        elseif !(eltype(skipmissing(v)) <: Real)
            error("$t was numeric when the model was fitted")
        end
    end
    if !(levels !== nothing && haskey(levels, t)) && eltype(skipmissing(v)) <: Real
        return [(String(t), Float64[ismissing(x) ? 0.0 : Float64(x) for x in v])]
    end
    levs = levels === nothing ? _levels(v) : levels[t]
    ref = get(refs, t, first(levs))
    ref in levs || error("reference level $(repr(ref)) not found in $t; levels are $levs")
    return [(string(t, l), Float64[coalesce(x == l, false) ? 1.0 : 0.0 for x in v])
            for l in levs if l != ref]
end

# columns contributed by a term: the elementwise product across its variables,
# expanded over every combination of their dummy columns
function _termcols(data::DataFrame, t, refs, levels = nothing)
    vars = _termvars(t)
    acc = [("", ones(Float64, nrow(data)))]
    for v in vars
        blk = _varcols(data, v, refs, levels)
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
column `k` -- what `waldtest` groups on. `levels` is used by
[`predict`](@ref) to code new data the way a fitted model was coded.
"""
function designmatrix(data::DataFrame, terms::AbstractVector;
                      refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}(),
                      intercept::Bool = true, levels = nothing)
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
        for (nm, c) in _termcols(data, t, refs, levels)
            push!(cols, c); push!(nms, nm); push!(termof, key)
        end
    end
    X = zeros(Float64, nrow(data), length(cols))
    for (j, c) in enumerate(cols)
        X[:, j] = c
    end
    return X, nms, termof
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
    # what `predict` needs to code new data the same way
    terms::Vector{Any}
    refs::Dict{Symbol,Any}
    levels::Dict{Symbol,Any}
    offset::Union{Nothing,Symbol}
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
logit and log links (giving odds, risk or rate ratios), `false` otherwise.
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
    println(io, "SurveyGLM (", typeof(m.family) |> nameof,
            _canonical(m.family) ? "" : ", $(m.family.link) link", ")")
    println(io, "  n = ", m.n, "  design df = ", m.df_design, "  residual df = ", m.df)
    m.converged || println(io, "  WARNING: IRLS did not converge in ", m.iters, " iterations")
    show(io, coeftable(m))
end

# ---------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------

# R's dev.resids, summed: the deviance glm.fit monitors for convergence
_ylogy(y, mu) = y > 0 ? y * log(y / mu) : 0.0
_deviance(::Binomial, y, mu, w) =
    2 * sum(w[i] == 0 ? 0.0 :
            w[i] * (_ylogy(y[i], mu[i]) + _ylogy(1 - y[i], 1 - mu[i])) for i in eachindex(y))
_deviance(::Poisson, y, mu, w) =
    2 * sum(w[i] == 0 ? 0.0 : w[i] * (y[i] > 0 ? y[i] * log(y[i] / mu[i]) - (y[i] - mu[i]) : mu[i])
            for i in eachindex(y))
_deviance(::Gaussian, y, mu, w) =
    sum(w[i] == 0 ? 0.0 : w[i] * (y[i] - mu[i])^2 for i in eachindex(y))

# IRLS on the weighted pseudo-likelihood. Rows with zero weight drop out.
#
# Two stopping rules. By default, iterate until the largest coefficient step
# is below `tol` -- tighter than R. With `rstop = true`, stop as R's glm.fit
# does: when the deviance, with weights normalised to sum to one, changes by
# less than 1e-8 relative to |deviance| + 0.1. That is what R uses for the
# replicate refits in svyglm.svyrep.design, which start from the full-sample
# estimate and often stop after a single step; matching it is what makes
# replicate standard errors agree with R's beyond three or four digits.
#
# `off` is the offset. For links that can leave the outcome's range, a step
# that does so is halved until it does not, as glm.fit does.
function _irls(X, yv, w, family, b0; maxiter::Int = 25, tol::Real = 1e-10,
               rstop::Bool = false, off = zeros(length(yv)))
    b = copy(b0)
    converged = false
    it = 0
    Wv = similar(w)
    mu = similar(w)
    sv = similar(w)
    canonical = _canonical(family)
    valid(b) = (eta = X * b .+ off;
                all(i -> w[i] == 0 || _validmu(family, linkinv(family, eta[i])), eachindex(w)))
    canonical || valid(b) ||
        error("the starting values give fitted values outside the outcome's range; " *
              "pass `start` with values that do not")
    if rstop
        wn = w ./ sum(w)
        devold = _deviance(family, yv, linkinv.(Ref(family), X * b .+ off), wn)
    end
    for outer it in 1:maxiter
        eta = X * b .+ off
        @inbounds for i in eachindex(mu)
            mu[i] = linkinv(family, eta[i])
            if w[i] == 0
                Wv[i] = 0.0; sv[i] = 0.0
            else
                Wv[i] = w[i] * _irlsweight(family, eta[i], mu[i])
                sv[i] = w[i] * (yv[i] - mu[i]) * _scorefactor(family, eta[i], mu[i])
            end
        end
        A = X' * (Wv .* X)
        sc = X' * sv
        step = try
            Symmetric(A) \ sc
        catch err
            err isa LinearAlgebra.SingularException || rethrow()
            error("information matrix is singular at IRLS iteration $it. " *
                  "Usual cause is a collinear or constant column; check for a " *
                  "factor level with no observations in this subset.")
        end
        b .+= step
        if !canonical
            halvings = 0
            while !valid(b)
                halvings += 1
                halvings > 60 && error("no valid step at IRLS iteration $it: the fitted " *
                                       "values leave the outcome's range. Try `start`, " *
                                       "or Poisson() for prevalence ratios.")
                step ./= 2
                b .-= step
            end
        end
        if rstop
            dev = _deviance(family, yv, linkinv.(Ref(family), X * b .+ off), wn)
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
function _glm_vcov(des::TaylorDesign, X, yv, w, keep, b, family;
                   off = zeros(length(yv)), kwargs...)
    eta = X * b .+ off
    mu = linkinv.(Ref(family), eta)
    Wv = [w[i] == 0 ? 0.0 : w[i] * _irlsweight(family, eta[i], mu[i]) for i in eachindex(w)]
    r  = [w[i] == 0 ? 0.0 : w[i] * (yv[i] - mu[i]) * _scorefactor(family, eta[i], mu[i])
          for i in eachindex(w)]
    A = Symmetric(X' * (Wv .* X))
    U = r .* X                          # n x p influence contributions
    Vu = vcov_influence(des, U)
    Ainv = inv(A)
    V = Ainv * Vu * Ainv
    return (V .+ V') ./ 2               # enforce symmetry against roundoff
end

# Replicate: refit with every replicate weight, starting from the full-sample
# estimate, as R's svyglm.svyrep.design does.
function _glm_vcov(des::ReplicateDesign, X, yv, w, keep, b, family;
                   maxiter::Int = 25, tol::Real = 1e-10, off = zeros(length(yv)))
    R = nreplicates(des)
    B = zeros(R, length(b))
    for r in 1:R
        wr = des.repweights[:, r] .* keep
        if all(iszero, wr)
            B[r, :] .= NaN
            continue
        end
        B[r, :], _, _ = _irls(X, yv, wr, family, b; maxiter = maxiter, tol = tol,
                              rstop = true, off = off)
    end
    return _svrvar(des, B, b)
end

"""
    svyglm(des, y, terms; family = Binomial(), refs = Dict(), subset = nothing,
           offset = nothing, start = nothing)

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

`family` is [`Binomial`](@ref) (logistic by default), [`Poisson`](@ref) or
[`Gaussian`](@ref), each taking a link: `Binomial(:log)` gives prevalence
ratios, `Binomial(:identity)` prevalence differences.

`offset` names a column added to the linear predictor with its coefficient
fixed at one. For rates per person-time it is the *log* of person-time.

`start` gives starting values, one per coefficient. The log-binomial and
identity links constrain the fitted probabilities to lie below one, so with
continuous covariates the maximum may lie on that boundary and the fit fail or
report `converged = false`. `Poisson()` on the same 0/1 outcome estimates
prevalence ratios too, and its design-based standard errors remain valid.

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

# prevalence ratios
svyglm(des, :htn, [:sex, :education]; family = Binomial(:log))

# mortality rate ratios per person-time
df.logmonths = log.(df.time)
svyglm(des, :event, [:age, :sex]; family = Poisson(), offset = :logmonths)
```
"""
function svyglm(des::AbstractSurveyDesign, y::Symbol, terms::AbstractVector;
                family::SurveyFamily = Binomial(),
                refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}(),
                subset = nothing, offset::Union{Nothing,Symbol} = nothing,
                start = nothing,
                maxiter::Int = _canonical(family) ? 25 : 100,  # 25 = R glm.fit default
                tol::Real = 1e-10)

    data = des.data
    keep = _completecases(data, y, terms)
    if offset !== nothing
        keep = keep .& .!ismissing.(data[!, offset])
    end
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
    off = zeros(nobs(des))
    if offset !== nothing
        for i in eachindex(off)
            keep[i] && (off[i] = Float64(data[i, offset]))
        end
        all(isfinite, off) || error("offset $offset has infinite or NaN values" *
                                    " (the log of a zero person-time, perhaps)")
    end

    p = size(X, 2)
    n > p || error("only $n complete cases for $p coefficients")

    if start === nothing
        b0 = _glmstart(family, p, yv, w, off)
    else
        length(start) == p || error("$(length(start)) starting values for $p coefficients: $nms")
        b0 = collect(float.(start))
    end
    b, converged, it = _irls(X, yv, w, family, b0; maxiter = maxiter, tol = tol, off = off)
    V = _glm_vcov(des, X, yv, w, keep, b, family; maxiter = maxiter, tol = tol, off = off)
    se = sqrt.(max.(diag(V), 0.0))

    dfd = subset === nothing ? degf(des) : degf(des, subset)
    dfres = dfd + 1 - p                 # R survey convention
    dfres > 0 || @warn "residual df is $dfres; model has more coefficients than the design supports"

    levs = Dict{Symbol,Any}()
    for t in terms, v in _termvars(t)
        eltype(skipmissing(data[!, v])) <: Real || (levs[v] = _levels(data[!, v]))
    end
    SurveyGLM(family, y, X, nms, termof, b, Matrix(V), se, dfres, dfd, n, converged, it,
              collect(Any, terms), Dict{Symbol,Any}(refs), levs, offset)
end

# Starting values: zero for canonical links without an offset; otherwise the
# intercept-only fit, which is always inside the outcome's range.
function _glmstart(family, p, yv, w, off)
    b = zeros(p)
    _canonical(family) && all(iszero, off) && return b
    ybar = sum(w .* yv) / sum(w)
    if family isa Binomial
        ybar = clamp(ybar, 1e-6, 1 - 1e-6)
    elseif family.link === :log
        ybar > 0 || error("a log link needs a positive mean outcome")
    end
    b[1] = _linkfun(family.link, ybar)
    if !all(iszero, off)
        b[1] -= family.link === :log ? log(sum(w .* exp.(off)) / sum(w)) : sum(w .* off) / sum(w)
    end
    return b
end

# ---------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------

"""
    predict(m::SurveyGLM, newdata; type = :response, level = 0.95)

Fitted values for the rows of `newdata`, with design-based standard errors and
confidence intervals, as a DataFrame with columns `estimate`, `se`, `ci_low`
and `ci_high`. R's `predict.svyglm`.

`type = :response` predicts on the outcome's scale (probabilities, means,
rates); `type = :link` on the linear predictor's. `newdata` needs every
variable in the model, including the offset if there is one; rows with missing
values give missing predictions.

For `:response` the standard error is the delta-method one R reports, but the
interval is computed on the link scale and transformed, so a predicted
probability never has a limit outside [0, 1]. Unlike R's `predict.svyglm`,
which leaves the offset out, the offset is included.

```julia
m = svyglm(des, :htn, [:age, :sex])
predict(m, DataFrame(age = [40, 60], sex = ["Male", "Male"]))
```
"""
function predict(m::SurveyGLM, newdata::DataFrame; type::Symbol = :response,
                 level::Real = 0.95)
    type in (:response, :link) ||
        throw(ArgumentError("type must be :response or :link, got :$type"))
    vars = unique(Symbol[v for t in m.terms for v in _termvars(t)])
    m.offset === nothing || push!(vars, m.offset)
    absent = [v for v in vars if !(v in propertynames(newdata))]
    isempty(absent) || error("newdata needs columns $absent")
    ok = trues(nrow(newdata))
    for v in vars
        ok .&= .!ismissing.(newdata[!, v])
    end

    X, nms, _ = designmatrix(newdata, m.terms; refs = m.refs, levels = m.levels)
    nms == m.coefnames || error("internal: new data coded differently from the fit")
    eta = X * m.coef
    if m.offset !== nothing
        eta .+= coalesce.(newdata[!, m.offset], 0.0)
    end
    s = sqrt.(max.(vec(sum((X * m.vcov) .* X, dims = 2)), 0.0))
    q = -tdistinvcdf(float(m.df), (1 - level) / 2)
    lo, hi = eta .- q .* s, eta .+ q .* s
    if type === :response
        s = s .* mueta.(Ref(m.family), eta)
        eta, lo, hi = (linkinv.(Ref(m.family), v) for v in (eta, lo, hi))
    end
    blank(v) = all(ok) ? v : [ok[i] ? v[i] : missing for i in eachindex(v)]
    return DataFrame(estimate = blank(eta), se = blank(s), ci_low = blank(lo),
                     ci_high = blank(hi))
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
