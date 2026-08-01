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

linkinv(::Binomial, eta) = 1 / (1 + exp(-eta))
linkinv(::Poisson,  eta) = exp(eta)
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
    designmatrix(data, terms; refs)

Build a model matrix with an intercept. Numeric columns enter as-is;
non-numeric columns are dummy-coded against a reference level (default:
the first level in sort order, override with `refs`).

Column names follow R's convention, e.g. `sexFemale`, so output can be
compared against `survey::svyglm` line by line.

Returns `(X, names, termof)` where `termof[k]` is the source variable of
column `k` -- needed by `waldtest` to group dummies belonging to one
factor.
"""
function designmatrix(data::DataFrame, terms::Vector{Symbol};
                     refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}())
    n = nrow(data)
    cols = Vector{Vector{Float64}}([ones(n)])
    nms = String["(Intercept)"]
    termof = Symbol[Symbol("(Intercept)")]

    for t in terms
        v = data[!, t]
        if eltype(skipmissing(v)) <: Real
            push!(cols, Float64[ismissing(x) ? 0.0 : Float64(x) for x in v])
            push!(nms, String(t))
            push!(termof, t)
        else
            levs = sort(unique(skipmissing(v)))
            ref = get(refs, t, first(levs))
            ref in levs || error("reference level $(repr(ref)) not found in $t; levels are $levs")
            for l in levs
                l == ref && continue
                push!(cols, Float64[coalesce(x == l, false) ? 1.0 : 0.0 for x in v])
                push!(nms, string(t, l))
                push!(termof, t)
            end
        end
    end
    return reduce(hcat, cols), nms, termof
end

# rows usable for the model: complete on response and all predictors.
# Named with a leading underscore: DataFrames also exports `completecases`.
function _completecases(data::DataFrame, y::Symbol, terms::Vector{Symbol})
    keep = trues(nrow(data))
    for c in vcat(y, terms)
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
    svyglm(des, y, terms; family = Binomial(), refs = Dict(), maxiter = 50)

Survey-weighted GLM. Rows with missing values on any model variable are
excluded by zeroing their weight and influence contribution -- never by
dropping them -- so the stratum/PSU structure, and hence the design df,
is preserved.

# Example
```julia
m = svyglm(des, :htn, [:sodium_1000, :age, :sex, :race_eth];
           refs = Dict(:sex => "Male", :race_eth => "Mexican American"))
coeftable(m)
```
"""
function svyglm(des::SurveyDesign, y::Symbol, terms::Vector{Symbol};
                family::SurveyFamily = Binomial(),
                refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}(),
                maxiter::Int = 50, tol::Real = 1e-10)

    data = des.data
    keep = _completecases(data, y, terms)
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

    # ---- IRLS ----
    b = zeros(p)
    converged = false
    it = 0
    Wv = similar(w)
    mu = similar(w)
    for outer it in 1:maxiter
        mul_eta = X * b
        @inbounds for i in eachindex(mu)
            mu[i] = linkinv(family, mul_eta[i])
            Wv[i] = w[i] * varfun(family, mu[i])
        end
        A = X' * (Wv .* X)
        s = X' * (w .* (yv .- mu))
        step = Symmetric(A) \ s
        b .+= step
        if maximum(abs, step) < tol
            converged = true
            break
        end
    end

    # ---- sandwich ----
    eta = X * b
    @inbounds for i in eachindex(mu)
        mu[i] = linkinv(family, eta[i])
        Wv[i] = w[i] * varfun(family, mu[i])
    end
    A = Symmetric(X' * (Wv .* X))
    U = (w .* (yv .- mu)) .* X          # n x p influence contributions
    Vu, lonely = vcov_influence(des, U)
    lonely > 0 && @warn "$lonely stratum/strata with a single PSU; variance may be understated"

    Ainv = inv(A)
    V = Ainv * Vu * Ainv
    V = (V .+ V') ./ 2                  # enforce symmetry against roundoff
    se = sqrt.(max.(diag(V), 0.0))

    dfd = degf(des)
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

Joint test that all coefficients belonging to `term` are zero -- the test
you need for a multi-level factor like race/ethnicity, where individual
dummy p-values do not answer "does this variable matter?".

Uses the F form, `F = (b' V^-1 b) / df1` on `(df1, residual df)`, matching
`survey::regTermTest(..., method = "Wald")` with `df = degf(design)`.
"""
function waldtest(m::SurveyGLM, term::Symbol)
    idx = findall(==(term), m.termof)
    isempty(idx) && error("term $term not in model; terms are $(unique(m.termof))")
    b = m.coef[idx]
    V = m.vcov[idx, idx]
    df1 = length(idx)
    F = (b' * (Symmetric(V) \ b)) / df1
    p = fdistccdf(df1, m.df, F)
    WaldTest(term, F, df1, m.df, p)
end
