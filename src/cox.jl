# =====================================================================
# Survey-weighted Cox proportional hazards.
#
# Same architecture as everything else here, and R's svycoxph is the same:
#
#     fit a weighted Cox model
#     take the weighted dfbeta residuals
#     hand them to the design-based variance kernel
#
# There is no new variance theory. dfbeta already absorbs the inverse
# information, so `vcov_influence` consumes it unchanged and there is not even
# a sandwich to assemble.
#
# NOTATION (weights w, linear predictor eta = x'b, r = exp(eta))
#   R(t)  = {j : y_j >= t}                       risk set
#   S0(t) = sum_{R(t)} w_j r_j
#   S1(t) = sum_{R(t)} w_j r_j x_j     xbar = S1/S0
#   S2(t) = sum_{R(t)} w_j r_j x_j x_j'
#
# STRATA AND DELAYED ENTRY only change who is in the risk set: with strata,
# members of the event's own stratum; with entry times, those already under
# observation, entry_j < t <= y_j.
#
# TIES. `:efron` (the default, matching R) and `:breslow`. Efron treats a tied
# event as only partially at risk for its own event time: with m events tied at
# t, the l-th of m terms scales that subject's contribution by (1 - l/m).
# Breslow ignores this. The difference is small when tied sets are small
# relative to the risk set -- on NHANES linked mortality, where 99.7% of events
# fall in tied sets, it still moves coefficients by under 0.1% -- but Efron is
# what `coxph` does by default, so it is the default here too.
#
# COMPLEXITY is O(n * K) per Newton step, K = number of distinct event times.
# Fine for the monthly follow-up NHANES uses (K around 60). With continuous
# times and many events an incremental risk-set accumulation would be better;
# correctness came first.
# =====================================================================

struct SurveyCoxPH
    time::Symbol
    event::Symbol
    coefnames::Vector{String}
    termof::Vector{Symbol}
    coef::Vector{Float64}
    vcov::Matrix{Float64}          # design-based
    naive_vcov::Matrix{Float64}    # model-based, inverse information
    se::Vector{Float64}
    n::Int
    nevent::Int
    df_design::Int
    ties::Symbol
    converged::Bool
    iters::Int
    entry::Union{Nothing,Symbol}
    strata::Vector{Symbol}
end

coef(m::SurveyCoxPH)       = m.coef
vcov(m::SurveyCoxPH)       = m.vcov
stderror(m::SurveyCoxPH)   = m.se
nobs(m::SurveyCoxPH)       = m.n
coefnames(m::SurveyCoxPH)  = m.coefnames
dof(m::SurveyCoxPH)        = length(m.coef)
degf(m::SurveyCoxPH)       = m.df_design
dof_residual(m::SurveyCoxPH) = m.df_design

"""
    naive_vcov(m)

Model-based covariance (the inverse information), ignoring the survey design.
Useful only for showing how much the design matters: on NHANES linked
mortality the naive standard error for `age` is about 0.0054 against a
design-based 0.0083, while for `sex` the two agree to two digits. Do not
report it.
"""
naive_vcov(m::SurveyCoxPH) = m.naive_vcov

"""
    confint(m::SurveyCoxPH; level = 0.95, exponentiate = true)

Wald intervals on the **normal** scale, matching R — `coxph` and `svycoxph`
report `z`, not `t`. `exponentiate = true` returns hazard ratios.
"""
function confint(m::SurveyCoxPH; level::Real = 0.95, exponentiate::Bool = true)
    q = -norminvcdf((1 - level) / 2)
    lo = m.coef .- q .* m.se
    hi = m.coef .+ q .* m.se
    return exponentiate ? (exp.(lo), exp.(hi)) : (lo, hi)
end

function coeftable(m::SurveyCoxPH; level::Real = 0.95, exponentiate::Bool = true)
    lo, hi = confint(m; level = level, exponentiate = exponentiate)
    z = m.coef ./ m.se
    p = 2 .* normccdf.(abs.(z))
    DataFrame(term = m.coefnames,
              coef = m.coef,
              HR = exp.(m.coef),
              ci_low = lo, ci_high = hi,
              se = m.se, z = z, p = p)
end

function Base.show(io::IO, m::SurveyCoxPH)
    println(io, "SurveyCoxPH  (ties = :", m.ties, ")")
    m.entry === nothing || println(io, "  delayed entry at :", m.entry)
    isempty(m.strata) || println(io, "  stratified by ", join(string.(m.strata), ", "))
    println(io, "  n = ", m.n, ", events = ", m.nevent, ", design df = ", m.df_design)
    m.converged || println(io, "  WARNING: Newton-Raphson did not converge in ", m.iters, " iterations")
    show(io, coeftable(m))
end

# ---------------------------------------------------------------------
# Fit and residuals
# ---------------------------------------------------------------------

# Calls f(at, ev) for every distinct event time in every stratum: `at` the rows
# at risk, `ev` those with an event at that time.
function _eachriskset(f, y, delta, entry, stratum)
    groups = stratum === nothing ? [collect(eachindex(y))] :
             _grouprows(stratum, collect(eachindex(y)))
    for g in groups
        for t in sort(unique(y[[i for i in g if delta[i] == 1]]))
            at = [i for i in g if y[i] >= t && (entry === nothing || entry[i] < t)]
            ev = [i for i in at if y[i] == t && delta[i] == 1]
            f(at, ev)
        end
    end
    return nothing
end

# Returns (score, information) at the current beta.
function _cox_score_info(y, delta, X, w, b, ties::Symbol; entry = nothing, stratum = nothing)
    n, p = size(X)
    eta = X * b
    eta .-= maximum(eta)                  # shift for stability; cancels in S1/S0
    rw = exp.(eta) .* w

    U = zeros(p); I = zeros(p, p)
    _eachriskset(y, delta, entry, stratum) do at, ev
        Xa = @view X[at, :]; ra = @view rw[at]

        S0r = sum(ra)
        S1r = vec(sum(ra .* Xa, dims = 1))
        S2r = (ra .* Xa)' * Xa

        if ties === :breslow
            xbar = S1r ./ S0r
            dw = sum(w[ev])
            U .+= vec(sum(w[ev] .* (X[ev, :] .- xbar'), dims = 1))
            I .+= dw .* (S2r ./ S0r .- xbar * xbar')
        else                               # :efron
            Xe = @view X[ev, :]; re = @view rw[ev]
            S0d = sum(re)
            S1d = vec(sum(re .* Xe, dims = 1))
            S2d = (re .* Xe)' * Xe
            mm = length(ev)
            meanwt = sum(w[ev]) / mm
            U .+= vec(sum(w[ev] .* Xe, dims = 1))
            for l in 0:(mm - 1)
                f = l / mm
                S0 = S0r - f * S0d
                S1 = S1r .- f .* S1d
                S2 = S2r .- f .* S2d
                xbar = S1 ./ S0
                U .-= meanwt .* xbar
                I .+= meanwt .* (S2 ./ S0 .- xbar * xbar')
            end
        end
    end
    return U, I
end

"""
    _cox_dfbeta(y, delta, X, w, b, I, ties)

Weighted dfbeta residuals: `w_i * L_i * I^-1`, where `L_i` is subject `i`'s
score residual. `sum_i w_i L_i` is the score, which is zero at the solution —
a cheap check that the residuals are right, and the one that catches an error
in the tie bookkeeping.
"""
function _cox_dfbeta(y, delta, X, w, b, I, ties::Symbol; entry = nothing, stratum = nothing)
    n, p = size(X)
    eta = X * b
    eta .-= maximum(eta)
    r = exp.(eta)
    rw = r .* w

    L = zeros(n, p)
    _eachriskset(y, delta, entry, stratum) do at, ev
        Xa = @view X[at, :]

        S0r = sum(@view rw[at])
        S1r = vec(sum((@view rw[at]) .* Xa, dims = 1))

        if ties === :breslow
            xbar = S1r ./ S0r
            dw = sum(@view w[ev])
            @inbounds for (k, i) in enumerate(at)
                c = dw / S0r * r[i]
                for j in 1:p
                    L[i, j] -= c * (X[i, j] - xbar[j])
                end
            end
            @inbounds for i in ev, j in 1:p
                L[i, j] += X[i, j] - xbar[j]
            end
        else                               # :efron
            S0d = sum(@view rw[ev])
            S1d = vec(sum((@view rw[ev]) .* (@view X[ev, :]), dims = 1))
            mm = length(ev)
            meanwt = sum(@view w[ev]) / mm
            isev = falses(n); isev[ev] .= true

            xbar_sum = zeros(p)
            for l in 0:(mm - 1)
                f = l / mm
                d0 = S0r - f * S0d
                xbar = (S1r .- f .* S1d) ./ d0
                xbar_sum .+= xbar
                # a_jkl: an event at this time is only (1 - l/m) at risk for it
                @inbounds for i in at
                    a = isev[i] ? (1.0 - f) : 1.0
                    c = meanwt * a * r[i] / d0
                    for j in 1:p
                        L[i, j] -= c * (X[i, j] - xbar[j])
                    end
                end
            end
            xbar_bar = xbar_sum ./ mm
            @inbounds for i in ev, j in 1:p
                L[i, j] += X[i, j] - xbar_bar[j]
            end
        end
    end
    return (w .* L) * inv(I)
end

# Newton-Raphson on the weighted partial likelihood.
function _cox_fit(y, delta, X, w, ties, b0; maxiter::Int = 30, tol::Real = 1e-10,
                  entry = nothing, stratum = nothing)
    p = size(X, 2)
    b = copy(b0)
    converged = false
    it = 0
    for outer it in 1:maxiter
        U, I = _cox_score_info(y, delta, X, w, b, ties; entry = entry, stratum = stratum)
        step = Symmetric(I) \ U
        b .+= step
        if maximum(abs, step) < tol
            converged = true
            break
        end
    end
    _, Ifinal = _cox_score_info(y, delta, X, w, b, ties; entry = entry, stratum = stratum)
    return b, Ifinal, converged, it
end

# Taylor: weighted dfbeta residuals through the design.
function _cox_vcov(des::TaylorDesign, idx, y, delta, X, w, b, Ifinal, ties;
                   entry = nothing, stratum = nothing, kwargs...)
    p = length(b)
    dfb_sub = _cox_dfbeta(y, delta, X, w, b, Ifinal, ties; entry = entry, stratum = stratum)
    # Influence is zero for rows outside the analysis set, exactly as for every
    # other estimator here -- the design is not rebuilt, so all PSUs still
    # enter the variance sum.
    U = zeros(nobs(des), p)
    @inbounds for (k, i) in enumerate(idx), j in 1:p
        U[i, j] = dfb_sub[k, j]
    end
    V = vcov_influence(des, U)
    return (V .+ V') ./ 2
end

# Replicate: refit with every replicate weight from the full-sample estimate,
# as R's svycoxph.svyrep.design does -- including its 1e-10 added to every
# weight, because coxph refuses zero weights. That keeps zero-weight rows in
# the risk sets and in Efron's count of tied deaths, which is what R does.
function _cox_vcov(des::ReplicateDesign, idx, y, delta, X, w, b, Ifinal, ties;
                   maxiter::Int = 30, tol::Real = 1e-10, entry = nothing,
                   stratum = nothing)
    R = nreplicates(des)
    B = zeros(R, length(b))
    s = sum(des.weights) / nobs(des)
    for r in 1:R
        wr = des.repweights[idx, r] ./ s .+ 1e-10
        B[r, :], _, _, _ = _cox_fit(y, delta, X, wr, ties, b; maxiter = maxiter, tol = tol,
                                    entry = entry, stratum = stratum)
    end
    return _svrvar(des, B, b)
end

"""
    svycoxph(des, time, event, terms; ties = :efron, refs = Dict(), subset = nothing,
             entry = nothing, strata = nothing)

Survey-weighted Cox proportional hazards regression.

`time` is follow-up time and `event` a 0/1 indicator. `ties` is `:efron`
(default, matching R's `coxph`) or `:breslow`.

`entry` names a column with the time each person came under observation, for
left truncation (delayed entry); `time` is then the time they left it, on the
same scale. Use it for age as the time scale: `entry` is age at baseline and
`time` age at the end of follow-up. R's `Surv(entry, time, event)`.

`strata` names one or more columns whose combinations each get their own
baseline hazard, with the coefficients shared. R's `strata()`. These are
strata of the model, unrelated to the strata of the survey design.

Standard errors are design-based: the weighted dfbeta residuals go through the
same influence-function kernel used everywhere else in this package. The
model-based ("naive") covariance is kept in `naive_vcov(m)` for comparison —
weights alone give you the right point estimate and the wrong standard error.

Inference is normal-based (`z`), matching R.

# Example
```julia
m = svycoxph(des, :time, :event, [:age, :sex, :race_eth];
             refs = Dict(:sex => "Male", :race_eth => "Mexican American"))
coeftable(m)
waldtest(m, :race_eth)

# age as the time scale, separate baseline hazards for men and women
df.age_in  = df.age .* 12
df.age_out = df.age_in .+ df.time
svycoxph(des, :age_out, :event, [:smoking]; entry = :age_in, strata = :sex)
```
"""
function svycoxph(des::AbstractSurveyDesign, time::Symbol, event::Symbol,
                  terms::AbstractVector;
                  ties::Symbol = :efron,
                  refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}(),
                  subset = nothing, entry::Union{Nothing,Symbol} = nothing,
                  strata = nothing, maxiter::Int = 30, tol::Real = 1e-10)

    ties in (:efron, :breslow) ||
        error("ties must be :efron or :breslow, got $(repr(ties))")

    data = des.data
    keep = _completecases(data, time, terms)
    for i in eachindex(keep)
        keep[i] &= !ismissing(data[i, event])
    end
    svars = _columns(strata)
    for v in (entry === nothing ? svars : [svars; entry])
        keep = keep .& .!ismissing.(data[!, v])
    end
    if subset !== nothing
        length(subset) == nobs(des) || throw(DimensionMismatch(
            "subset has length $(length(subset)), design has $(nobs(des))"))
        keep = keep .& coalesce.(subset, false)
    end

    idx = findall(keep)
    n = length(idx)
    n > 1 || error("fewer than two complete cases")

    Xfull, nms, termof = designmatrix(data, terms; refs = refs, intercept = false)
    X = Xfull[idx, :]
    y = Float64[Float64(data[i, time]) for i in idx]
    delta = Int[Int(data[i, event]) for i in idx]
    nevent = count(==(1), delta)
    nevent > 0 || error("no events")
    ent = nothing
    if entry === nothing
        all(>(0), y) || error("follow-up times must be strictly positive")
    else
        ent = Float64[Float64(data[i, entry]) for i in idx]
        all(ent .< y) || error("every `$time` must be later than its `$entry`")
    end
    strat = isempty(svars) ? nothing :
            _groupindex(Tuple(data[i, v] for v in svars) for i in idx)

    # rescale weights to mean 1 for numerical stability, as svycoxph does.
    # dfbeta is invariant: scaling w by c scales both the score and the
    # information by c, so w*L*I^-1 is unchanged.
    wfull = des.weights[idx]
    w = wfull ./ (sum(wfull) / n)

    p = size(X, 2)
    b, Ifinal, converged, it = _cox_fit(y, delta, X, w, ties, zeros(p);
                                        maxiter = maxiter, tol = tol,
                                        entry = ent, stratum = strat)
    V = _cox_vcov(des, idx, y, delta, X, w, b, Ifinal, ties;
                  maxiter = maxiter, tol = tol, entry = ent, stratum = strat)

    naive = inv(Symmetric(Ifinal))
    dfd = subset === nothing ? degf(des) : degf(des, subset)

    SurveyCoxPH(time, event, nms, termof, b, Matrix(V), Matrix(naive),
                sqrt.(max.(diag(V), 0.0)), n, nevent, dfd, ties, converged, it,
                entry, svars)
end

# waldtest works on Cox fits too: same coef/vcov/termof contract.
waldtest(m::SurveyCoxPH, term) = waldtest(m, [term])

function waldtest(m::SurveyCoxPH, terms::AbstractVector)
    keys = [_termkey(t) for t in terms]
    idx = findall(k -> k in keys, m.termof)
    isempty(idx) && error("term(s) $(keys) not in model; model terms are $(unique(m.termof))")
    b = m.coef[idx]; V = m.vcov[idx, idx]
    df1 = length(idx)
    F = (b' * (Symmetric(V) \ b)) / df1
    p = fdistccdf(float(df1), float(m.df_design), F)
    label = length(keys) == 1 ? keys[1] : Symbol(join(string.(keys), " + "))
    WaldTest(label, F, df1, m.df_design, p)
end
