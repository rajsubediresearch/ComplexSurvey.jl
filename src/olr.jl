# =====================================================================
# Proportional-odds (ordinal logistic) regression -- R's svyolr
# =====================================================================

"""
    SurveyOLR

A survey-weighted proportional-odds model. `coef` holds the slopes and then
the cut-points ("zeta", named `"a|b"`), in R's order and parameterisation:

    logit P(Y <= k) = zeta_k - x'beta

so a positive slope means higher categories are more likely.
"""
struct SurveyOLR
    response::Symbol
    levels::Vector{Any}
    coefnames::Vector{String}
    termof::Vector{Symbol}
    beta::Vector{Float64}
    zeta::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    df::Int
    df_design::Int
    n::Int
    converged::Bool
    iters::Int
end

coef(m::SurveyOLR)         = [m.beta; m.zeta]
vcov(m::SurveyOLR)         = m.vcov
stderror(m::SurveyOLR)     = m.se
nobs(m::SurveyOLR)         = m.n
coefnames(m::SurveyOLR)    = m.coefnames
dof_residual(m::SurveyOLR) = m.df

function coeftable(m::SurveyOLR; level::Real = 0.95)
    b = coef(m); se = m.se
    q = -tdistinvcdf(m.df, (1 - level) / 2)
    t = b ./ se
    DataFrame(term = m.coefnames, estimate = b, se = se, t = t,
              p = 2 .* tdistccdf.(m.df, abs.(t)),
              ci_low = b .- q .* se, ci_high = b .+ q .* se)
end

function Base.show(io::IO, m::SurveyOLR)
    println(io, "Survey proportional-odds model for ", m.response,
            " (", join(string.(m.levels), " < "), ")")
    println(io, "  n = ", m.n, ", residual df = ", m.df)
    show(io, coeftable(m))
end

_plogis(t) = t >= 0 ? 1 / (1 + exp(-t)) : exp(t) / (1 + exp(t))
_dlogis(t) = (p = _plogis(t); p * (1 - p))
_ddlogis(t) = (p = _plogis(t); p * (1 - p) * (1 - 2p))

# Per-observation log-likelihood pieces at theta = (beta, zeta). Returns the
# weighted log-likelihood, its gradient and Hessian, and the per-row gradient.
function _olr_derivs(X, yi, w, theta, pc, q; need_rows::Bool = false)
    n = size(X, 1); k = pc + q
    beta = view(theta, 1:pc); zeta = view(theta, pc+1:k)
    eta = pc > 0 ? X * beta : zeros(n)
    ll = 0.0; g = zeros(k); H = zeros(k, k)
    G = need_rows ? zeros(n, k) : zeros(0, 0)
    dp = zeros(k)
    for i in 1:n
        w[i] == 0 && continue
        y = yi[i]
        a = y <= q ? zeta[y] - eta[i] : Inf
        b = y >= 2 ? zeta[y-1] - eta[i] : -Inf
        Fa = isfinite(a) ? _plogis(a) : 1.0
        Fb = isfinite(b) ? _plogis(b) : 0.0
        fa = isfinite(a) ? _dlogis(a) : 0.0
        fb = isfinite(b) ? _dlogis(b) : 0.0
        ga = isfinite(a) ? _ddlogis(a) : 0.0
        gb = isfinite(b) ? _ddlogis(b) : 0.0
        p = Fa - Fb
        p > 0 || return -Inf, g, H, G
        ll += w[i] * log(p)
        fill!(dp, 0.0)
        for j in 1:pc
            dp[j] = -X[i, j] * (fa - fb)
        end
        y <= q && (dp[pc + y] += fa)
        y >= 2 && (dp[pc + y - 1] -= fb)
        for j in 1:k
            g[j] += w[i] * dp[j] / p
            need_rows && (G[i, j] = dp[j] / p)
        end
        # second derivatives of p
        for j in 1:pc, l in 1:pc
            H[j, l] += w[i] * X[i, j] * X[i, l] * (ga - gb) / p
        end
        if y <= q
            H[pc+y, pc+y] += w[i] * ga / p
            for j in 1:pc
                H[j, pc+y] += -w[i] * X[i, j] * ga / p
                H[pc+y, j] += -w[i] * X[i, j] * ga / p
            end
        end
        if y >= 2
            H[pc+y-1, pc+y-1] += -w[i] * gb / p
            for j in 1:pc
                H[j, pc+y-1] += w[i] * X[i, j] * gb / p
                H[pc+y-1, j] += w[i] * X[i, j] * gb / p
            end
        end
        for j in 1:k, l in 1:k
            H[j, l] -= w[i] * dp[j] * dp[l] / p^2
        end
    end
    return ll, g, H, G
end

function _olr_fit(X, yi, w, theta0, pc, q; maxiter::Int = 100, tol::Real = 1e-10)
    theta = copy(theta0)
    ll, g, H, _ = _olr_derivs(X, yi, w, theta, pc, q)
    isfinite(ll) || error("starting values give a zero-probability observation")
    converged = false; it = 0
    for outer it in 1:maxiter
        step = -(Symmetric(H) \ g)
        t = 1.0
        local newtheta, newll
        while true
            newtheta = theta .+ t .* step
            ordered = all(diff(newtheta[pc+1:end]) .> 0)
            newll = ordered ? _olr_derivs(X, yi, w, newtheta, pc, q)[1] : -Inf
            (isfinite(newll) && newll >= ll - 1e-12 * abs(ll)) && break
            t /= 2
            t < 1e-12 && error("svyolr: Newton step failed to improve the likelihood")
        end
        theta = newtheta
        ll, g, H, _ = _olr_derivs(X, yi, w, theta, pc, q)
        if maximum(abs, t .* step) < tol
            converged = true
            break
        end
    end
    return theta, H, converged, it
end

"""
    svyolr(des, y, terms; refs = Dict(), subset = nothing)

Survey-weighted proportional-odds (ordinal logistic) regression -- R's
`svyolr`, which follows `MASS::polr`. `y` must have three or more levels;
their order is the column's declared order for a `CategoricalArray` and
sorted otherwise, so make an ordinal outcome categorical with its levels in
order. Coefficients, cut-points and the parameterisation match R's:
`logit P(Y <= k) = zeta_k - x'beta`.

The fit is Newton-Raphson with exact derivatives; R uses BFGS with a
finite-difference Hessian, so R's default output agrees to about four or
five digits and to more with its optimiser tightened. The variance is the
sandwich through the design (Taylor), or replicate refits (replicate
designs). Residual df is `degf(design) - number of slopes`, as in R.
"""
function svyolr(des::AbstractSurveyDesign, y::Symbol, terms::AbstractVector;
                refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}(), subset = nothing,
                maxiter::Int = 100, tol::Real = 1e-10)
    data = des.data
    keep = _completecases(data, y, terms)
    if subset !== nothing
        length(subset) == nobs(des) || throw(DimensionMismatch(
            "subset has length $(length(subset)), design has $(nobs(des))"))
        keep = keep .& coalesce.(subset, false)
    end
    lev = _levels(data[!, y])
    K = length(lev); K >= 3 || error("$y needs three or more levels, found $K")
    q = K - 1
    ycol = data[!, y]
    yi = [keep[i] ? findfirst(isequal(ycol[i]), lev) : 1 for i in eachindex(ycol)]

    X1, nms1, termof1 = designmatrix(data, terms; refs = refs)
    X = X1[:, 2:end]; nms = nms1[2:end]; termof = termof1[2:end]
    pc = size(X, 2)
    @inbounds for i in eachindex(keep), j in 1:pc
        keep[i] || (X[i, j] = 0.0)
    end
    w = des.weights .* keep
    n = count(keep)

    # R's starting values: a logistic regression of y > K %/% 2
    q1 = K ÷ 2
    y1 = Float64.(yi .> q1)
    b0, _, _ = _irls(hcat(Float64.(keep), X), y1, w, Binomial(), zeros(pc + 1))
    spacing = log.(((1:q) ./ (q + 1)) ./ (1 .- (1:q) ./ (q + 1))) ./ 1.7
    gammas = -b0[1] .+ spacing .- spacing[q1]
    theta0 = [b0[2:end]; gammas]

    theta, H, converged, it = _olr_fit(X, yi, w, theta0, pc, q; maxiter = maxiter, tol = tol)
    converged || @warn "svyolr did not converge in $maxiter iterations"

    V = _olr_vcov(des, X, yi, w, keep, theta, H, pc, q; maxiter = maxiter, tol = tol)
    names = [nms; ["$(lev[j])|$(lev[j+1])" for j in 1:q]]
    dfd = subset === nothing ? degf(des) : degf(des, subset)
    SurveyOLR(y, collect(Any, lev), names, [termof; fill(:zeta, q)],
              theta[1:pc], theta[pc+1:end], V, sqrt.(max.(diag(V), 0.0)),
              dfd - pc, dfd, n, converged, it)
end

# Taylor: score contributions times the inverse information, through the design
function _olr_vcov(des::SurveyDesign, X, yi, w, keep, theta, H, pc, q; kwargs...)
    _, _, Hf, G = _olr_derivs(X, yi, w, theta, pc, q; need_rows = true)
    U = (w .* G) * inv(-Hf)
    V = vcov_influence(des, U)
    return (V .+ V') ./ 2
end

# Replicate: refit with every replicate weight from the full-sample estimate
function _olr_vcov(des::ReplicateDesign, X, yi, w, keep, theta, H, pc, q;
                   maxiter::Int = 100, tol::Real = 1e-10)
    R = nreplicates(des)
    B = zeros(R, length(theta))
    for r in 1:R
        B[r, :], _, _, _ = _olr_fit(X, yi, des.repweights[:, r] .* keep, theta, pc, q;
                                    maxiter = maxiter, tol = tol)
    end
    return _svrvar(des, B, theta)
end
