# =====================================================================
# Post-stratification, raking and calibration
#
# Each adjusts the weights to known population totals and, for a Taylor
# design, records how to adjust the influence functions so the variance
# reflects the adjustment -- R's svyrecvar "postStrata" machinery
# (survey/R/multistage.R). Replicate designs instead adjust every replicate
# weight the same way, as R does.
# =====================================================================

abstract type _Adjustment end

# ordinary post-stratification: remove post-stratum means, weighted by the
# weights before adjustment
struct _PostStratAdj <: _Adjustment
    index::Vector{Int}
    oldw::Vector{Float64}
    neww::Vector{Float64}
end

# raking: 10 rounds of unweighted within-category centring over every margin,
# each margin with the weights it had after its step in the final pass
struct _RakeAdj <: _Adjustment
    margins::Vector{Tuple{Vector{Int},Vector{Float64}}}
end

# calibrate(): residuals from the weighted regression on the calibration
# variables (generalised regression)
struct _GregAdj <: _Adjustment
    M::Matrix{Float64}
    w0::Vector{Float64}      # weights before calibration
    wcal::Vector{Float64}    # weights after
end

# calibration within clusters: residuals within each stage-`stage` unit,
# applied to the variance from the stages below it
struct _ClusterCalAdj <: _Adjustment
    stage::Int
    M::Matrix{Float64}
    cw::Vector{Float64}      # weight within the cluster, before calibration
    calw::Vector{Float64}    # stage weight * sqrt(cw) * g
end

function _clusterresid!(x::AbstractMatrix, rows::Vector{Int}, a::_ClusterCalAdj)
    s = [a.calw[r] == 0 ? 0.0 : 1 / a.calw[r] for r in rows]
    Y = x[rows, :] .* s
    Mw = a.M[rows, :] .* sqrt.(a.cw[rows])
    x[rows, :] = (Y .- Mw * (pinv(Mw) * Y)) .* a.calw[rows]
    return x
end

_adjname(::_ClusterCalAdj) = "calibrate (within clusters)"
_adjname(::_PostStratAdj) = "postStratify"
_adjname(::_RakeAdj) = "rake"
_adjname(::_GregAdj) = "calibrate"

function _adjust!(U::Matrix{Float64}, a::_PostStratAdj)
    psw = copy(a.neww)
    for i in eachindex(psw)
        (psw[i] == 0 && a.oldw[i] == 0) && (psw[i] = 1.0)
    end
    G = maximum(a.index); p = size(U, 2)
    num = zeros(G, p); den = zeros(G)
    @inbounds for i in axes(U, 1)
        g = a.index[i]
        den[g] += a.oldw[i]
        f = a.oldw[i] / psw[i]
        for j in 1:p
            num[g, j] += U[i, j] * f
        end
    end
    @inbounds for i in axes(U, 1)
        g = a.index[i]
        for j in 1:p
            U[i, j] -= num[g, j] / den[g] * psw[i]
        end
    end
    return U
end

function _adjust!(U::Matrix{Float64}, a::_RakeAdj)
    p = size(U, 2)
    for _ in 1:10
        for (index, psw) in a.margins
            G = maximum(index)
            s = zeros(G, p); c = zeros(Int, G)
            @inbounds for i in axes(U, 1)
                g = index[i]; c[g] += 1
                psw[i] == 0 && continue
                for j in 1:p
                    s[g, j] += U[i, j] / psw[i]
                end
            end
            @inbounds for i in axes(U, 1)
                g = index[i]
                for j in 1:p
                    U[i, j] -= psw[i] * s[g, j] / c[g]
                end
            end
        end
    end
    return U
end

function _adjust!(U::Matrix{Float64}, a::_GregAdj)
    whalf = sqrt.(a.w0)
    gwh = [whalf[i] > 0 ? a.wcal[i] / whalf[i] : 0.0 for i in eachindex(whalf)]
    Y = similar(U)
    @inbounds for i in axes(U, 1), j in axes(U, 2)
        Y[i, j] = gwh[i] > 0 ? U[i, j] / gwh[i] : 0.0
    end
    Mw = a.M .* whalf
    Q = qr(Mw, ColumnNorm())
    res = Y .- Mw * (Q \ Y)
    U .= res .* gwh
    return U
end

# ---------------------------------------------------------------------
# Categories and population tables
# ---------------------------------------------------------------------

_asvec(s::Symbol) = [s]
_asvec(s) = collect(Symbol, s)

# category index per row for the combination of `vars`, keyed by the string
# form of each value so a population table read from CSV matches the data
function _categories(data::DataFrame, vars::Vector{Symbol})
    keys_ = Vector{Tuple}(undef, nrow(data))
    for i in 1:nrow(data)
        t = Tuple(data[i, v] for v in vars)
        any(ismissing, t) && error("missing value in $(join(vars, ", ")) at row $i")
        keys_[i] = Tuple(string.(t))
    end
    ulev = unique(keys_)
    lookup = Dict(k => j for (j, k) in enumerate(ulev))
    return [lookup[k] for k in keys_], ulev
end

# population totals aligned to the sample's categories
function _poptotals(population::DataFrame, vars::Vector{Symbol}, ulev; partial::Bool)
    all(v -> v in propertynames(population), vars) ||
        error("population table needs columns $(vars)")
    rest = setdiff(propertynames(population), vars)
    length(rest) == 1 || error("population table needs exactly one column of " *
                               "totals besides $(vars); found $(rest)")
    tot = Dict(Tuple(string.(Tuple(r[v] for v in vars))) => Float64(r[rest[1]])
               for r in eachrow(population))
    for k in ulev
        haskey(tot, k) || error("category $(k) is in the sample but not the population table")
    end
    extra = [k for (k, v) in tot if !(k in ulev) && v != 0]
    if !isempty(extra)
        partial || error("population categories absent from the sample: $(extra); " *
                         "use partial = true to ignore them")
        @warn "some population categories are absent from the sample and are ignored"
    end
    return [tot[k] for k in ulev]
end

_cattotals(w, index, G) = (s = zeros(G); for i in eachindex(w); s[index[i]] += w[i]; end; s)

# ---------------------------------------------------------------------
# postStratify
# ---------------------------------------------------------------------

"""
    postStratify(des, strata, population; partial = false)

Post-stratify: scale the weights within each category of `strata` (a column
or a vector of columns, crossed) so the weighted counts equal the population
counts in `population`, a DataFrame with the same columns plus one column of
totals. R's `postStratify`.

On a [`SurveyDesign`](@ref) the variance then removes the post-stratum means
from every influence function, as R does. On a [`ReplicateDesign`](@ref),
every replicate weight is post-stratified to the same totals.
"""
function postStratify(des::SurveyDesign, strata, population::DataFrame; partial::Bool = false)
    vars = _asvec(strata)
    index, ulev = _categories(des.data, vars)
    pop = _poptotals(population, vars, ulev; partial = partial)
    samp = _cattotals(des.weights, index, length(ulev))
    neww = des.weights .* (pop ./ samp)[index]
    _reweight(des, neww, _PostStratAdj(index, copy(des.weights), neww))
end

function postStratify(des::ReplicateDesign, strata, population::DataFrame; partial::Bool = false)
    vars = _asvec(strata)
    index, ulev = _categories(des.data, vars)
    pop = _poptotals(population, vars, ulev; partial = partial)
    G = length(ulev)
    w = des.weights .* (pop ./ _cattotals(des.weights, index, G))[index]
    A = copy(des.repweights)
    for r in axes(A, 2)
        A[:, r] .*= (pop ./ _cattotals(view(A, :, r), index, G))[index]
    end
    ReplicateDesign(des.data, w, A, des.type, des.scale, des.rscales, des.mse,
                    des.rho, _repdf(A))
end

# ---------------------------------------------------------------------
# rake
# ---------------------------------------------------------------------

"""
    rake(des, margins, populations; maxit = 10, epsilon = 1)

Raking (iterative proportional fitting): post-stratify to each margin in
turn until the weighted margins stop changing. `margins` is a vector of
columns (or vectors of columns), `populations` a matching vector of
population tables as for [`postStratify`](@ref). R's `rake`, including its
stopping rule: stop when no weighted margin count moves by `epsilon` or more
(an absolute count; a value below 1 is taken as a fraction of the total
weight), or after `maxit` passes, with a warning.
"""
function rake(des::AbstractSurveyDesign, margins::AbstractVector,
              populations::AbstractVector; maxit::Int = 10, epsilon::Real = 1)
    length(margins) == length(populations) ||
        error("margins and populations do not match")
    mvars = [_asvec(m) for m in margins]
    cats = [_categories(des.data, v) for v in mvars]
    idx = [c[1] for c in cats]
    G = [length(c[2]) for c in cats]
    pops = [_poptotals(populations[k], mvars[k], cats[k][2]; partial = false)
            for k in eachindex(margins)]
    rep = des isa ReplicateDesign
    w = copy(des.weights)
    A = rep ? copy(des.repweights) : nothing
    eps_ = epsilon < 1 ? epsilon * sum(w) : float(epsilon)

    tables(w) = [_cattotals(w, idx[k], G[k]) for k in eachindex(idx)]
    old = tables(w)
    last = Tuple{Vector{Int},Vector{Float64}}[]
    iter = 0; converged = false
    while iter < maxit
        last = Tuple{Vector{Int},Vector{Float64}}[]
        for k in eachindex(idx)
            w = w .* (pops[k] ./ _cattotals(w, idx[k], G[k]))[idx[k]]
            push!(last, (idx[k], copy(w)))
            if rep
                for r in axes(A, 2)
                    A[:, r] .*= (pops[k] ./ _cattotals(view(A, :, r), idx[k], G[k]))[idx[k]]
                end
            end
        end
        new = tables(w)
        delta = maximum(maximum(abs.(new[k] .- old[k])) for k in eachindex(new))
        if delta < eps_
            converged = true
            break
        end
        old = new
        iter += 1
    end
    converged || @warn "raking did not converge after $iter iterations"

    if rep
        return ReplicateDesign(des.data, w, A, des.type, des.scale, des.rscales,
                               des.mse, des.rho, _repdf(A))
    end
    _reweight(des, w, _RakeAdj(last))
end

# ---------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------

# R's calibration functions: Fm1(u) = F(u) - 1 and its derivative dF
function _calfun(calfun::Symbol, L, U)
    if calfun === :linear
        Fm1 = u -> clamp(u + 1, L, U) - 1
        dF  = u -> (u < U - 1 && u > L - 1) ? 1.0 : 0.0
    elseif calfun === :raking
        Fm1 = u -> clamp(exp(u), L, U) - 1
        dF  = u -> (u < U - 1 && u > L - 1) ? exp(u) : 0.0
    elseif calfun === :logit
        (isfinite(L) && isfinite(U)) || error("logit calibration needs finite bounds")
        Ac = (U - L) / ((U - 1) * (1 - L))
        Fm1 = u -> begin
            e = exp(Ac * u)
            (L * (U - 1) + U * (1 - L) * e) / (U - 1 + (1 - L) * e) - 1
        end
        dF = u -> begin
            e = exp(Ac * u); den = U - 1 + (1 - L) * e
            U * (1 - L) * e * Ac / den -
                ((L * (U - 1) + U * (1 - L) * e) * ((1 - L) * e * Ac)) / den^2
        end
    else
        error("calfun must be :linear, :raking or :logit, got $(repr(calfun))")
    end
    return Fm1, dF
end

# R's grake: Newton iterations on the calibration equations
function _grake(M, ww, Fm1, dF, pop; maxit::Int, epsilon::Real)
    st = M' * ww
    k = size(M, 2)
    eta = zeros(k)
    xeta = M * eta
    g = 1 .+ Fm1.(xeta); deriv = dF.(xeta)
    iter = 1
    scales = pop ./ st
    sc = nothing
    if minimum(scales) > 20
        sc = sum(scales) / length(scales)
        ww = ww .* sc; st = st .* sc
    end
    while true
        T = (M .* (ww .* deriv))' * M
        misfit = pop .- st .- M' * (ww .* Fm1.(xeta))
        deta = pinv(T; rtol = 256 * eps()) * misfit
        eta .+= deta
        xeta = M * eta
        g = 1 .+ Fm1.(xeta); deriv = dF.(xeta)
        while iter < maxit && (any(!isfinite, g) || any(!isfinite, deriv))
            iter += 1
            deta ./= 2; eta .-= deta
            xeta = M * eta
            g = 1 .+ Fm1.(xeta); deriv = dF.(xeta)
        end
        misfit = pop .- st .- M' * (ww .* Fm1.(xeta))
        all(abs.(misfit) ./ (1 .+ abs.(pop)) .< epsilon) && break
        iter += 1
        if iter > maxit
            error("calibration failed to converge: largest relative misfit " *
                  "$(maximum(abs.(misfit) ./ (1 .+ abs.(pop)))) after $maxit iterations")
        end
    end
    sc === nothing || (g = g .* sc)
    return g
end

# closed-form linear calibration (R's regcalibrate)
function _greg(M, ww, pop)
    T = (M .* ww)' * M
    return 1 .+ M * (T \ (pop .- M' * ww))
end

function _calfactors(M, ww, pop, calfun, bounds; maxit, epsilon)
    L, U = bounds
    if calfun === :linear && L == -Inf && U == Inf
        return _greg(M, ww, pop)
    end
    Fm1, dF = _calfun(calfun, L, U)
    return _grake(M, ww, Fm1, dF, pop; maxit = maxit, epsilon = epsilon)
end

function _calmatrix(des, terms, population, refs)
    for t in terms, v in _termvars(t)
        any(ismissing, des.data[!, v]) && error("missing values in calibration variable $v")
    end
    M, nms, _ = designmatrix(des.data, terms; refs = refs)
    pop = if population isa AbstractDict
        missing_ = setdiff(nms, string.(keys(population)))
        isempty(missing_) || error("population totals missing for $(missing_); " *
                                   "the calibration columns are $(nms)")
        d = Dict(string(k) => float(v) for (k, v) in population)
        [d[n] for n in nms]
    else
        length(population) == length(nms) ||
            error("$(length(population)) population totals for $(length(nms)) columns: $(nms)")
        Float64.(collect(population))
    end
    # drop columns zero in both sample and population, as R does
    keep = [!(pop[j] == 0 && all(iszero, view(M, :, j))) for j in eachindex(pop)]
    return M[:, keep], pop[keep], nms[keep]
end

"""
    calibrate(des, terms, population; calfun = :linear, bounds = (-Inf, Inf),
              maxit = 50, epsilon = 1e-7, refs = Dict(), stage = 0)

Calibrate the weights so that weighted totals of the model matrix for
`terms` (with an intercept; the same coding as [`svyglm`](@ref)) equal
`population`: a `Dict` from column name to total, such as
`Dict("(Intercept)" => N, "sexMale" => n_male, ...)`, or a vector in column
order. R's `calibrate`.

- `calfun = :linear` (GREG; closed form when unbounded), `:raking`
  (multiplicative, like `rake` but on any totals) or `:logit` (bounded,
  needs finite `bounds`).
- `bounds = (L, U)` limits the weight adjustment factors g to `L <= g <= U`.

On a [`SurveyDesign`](@ref) the variance uses the residuals of the
calibration regression, as R does; on a [`ReplicateDesign`](@ref), every
replicate weight is calibrated to the same totals.

# Calibration within clusters

When population totals are known only for the clusters that were sampled,
`stage = 1` calibrates within each first-stage unit (`stage = 2` within each
second-stage unit, and so on). `population` is then a DataFrame with one row
per cluster: its identifier column(s), then one column per calibration total,
named as the model-matrix columns.

```julia
des = SurveyDesign(df; psu = [:dnum, :snum], fpc = [:fpc1, :fpc2])
pop = DataFrame("dnum" => ids, "(Intercept)" => nschools, "api99" => totals)
calibrate(des, [:api99], pop; stage = 1)
```

This changes the variance only through the later sampling stages, so the design
needs `fpc` and at least one stage below `stage`. Only unbounded linear
calibration is available, as in R.
"""
function calibrate(des::AbstractSurveyDesign, terms::AbstractVector, population;
                   calfun::Symbol = :linear, bounds = (-Inf, Inf), maxit::Int = 50,
                   epsilon::Real = 1e-7,
                   refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}(), stage::Int = 0)
    if stage > 0
        calfun === :linear && bounds[1] == -Inf && bounds[2] == Inf ||
            error("calibration within clusters is linear and unbounded only")
        return _calibrate_within(des, terms, population, stage, refs)
    end
    M, pop, _ = _calmatrix(des, terms, population, refs)
    g = _calfactors(M, des.weights, pop, calfun, bounds; maxit = maxit, epsilon = epsilon)
    w = des.weights .* g
    if des isa ReplicateDesign
        A = copy(des.repweights)
        for r in axes(A, 2)
            A[:, r] .*= _calfactors(M, A[:, r], pop, calfun, bounds;
                                    maxit = maxit, epsilon = epsilon)
        end
        # R recomputes the rank-based df after unbounded linear calibration
        # (regcalibrate) but keeps the old value after raking or logit
        # calibration (grake) -- matched here, inconsistency and all
        closed = calfun === :linear && bounds[1] == -Inf && bounds[2] == Inf
        return ReplicateDesign(des.data, w, A, des.type, des.scale, des.rscales,
                               des.mse, des.rho, closed ? _repdf(A) : des.df)
    end
    _reweight(des, w, _GregAdj(M, copy(des.weights), w))
end

_calibrate_within(::AbstractSurveyDesign, args...) =
    error("calibration within clusters needs a multistage SurveyDesign")

function _calibrate_within(des::SurveyDesign, terms, population, stage::Int, refs)
    st = des.stages
    st === nothing && error("calibration within clusters needs a multistage design " *
                            "with `fpc`: without it only the first stage has variance")
    stage < size(st.ids, 2) ||
        error("the design has $(size(st.ids, 2)) sampling stage(s); calibration at " *
              "stage $stage needs a stage below it")
    st.stageweights === nothing &&
        error("calibration within clusters needs the weight from each stage: leave " *
              "`weights` out so they come from `fpc`, or give one column per stage")
    population isa DataFrame ||
        error("population must be a DataFrame with one row per cluster")
    for t in terms, v in _termvars(t)
        any(ismissing, des.data[!, v]) && error("missing values in calibration variable $v")
    end
    M, nms, _ = designmatrix(des.data, terms; refs = refs)
    absent = setdiff(nms, names(population))
    isempty(absent) || error("population needs columns $(absent)")
    ids = st.idvars[1:stage]
    all(v -> v in propertynames(population), ids) ||
        error("population needs the cluster identifier column(s) $(ids)")
    keyvars = vcat([v for v in st.stratavars[1:min(stage, end)]
                    if v in propertynames(population)], ids)
    lookup = Dict{Any,Int}()
    for i in 1:nrow(population)
        k = Tuple(string(population[i, v]) for v in keyvars)
        haskey(lookup, k) && error("population has more than one row for cluster $k")
        lookup[k] = i
    end

    sw = vec(prod(st.stageweights[:, 1:stage], dims = 2))
    cw = [sw[i] > 0 ? des.weights[i] / sw[i] : 0.0 for i in eachindex(sw)]
    g = ones(nobs(des))
    for rows in _grouprows(view(st.ids, :, stage), collect(1:nobs(des)))
        all(r -> isapprox(sw[r], sw[rows[1]]; rtol = 1e-8), rows) ||
            error("stage-$stage weights vary within a sampling unit")
        k = Tuple(string(des.data[rows[1], v]) for v in keyvars)
        haskey(lookup, k) || error("no population totals for cluster $k")
        pop = Float64[population[lookup[k], nm] for nm in nms]
        Mi = M[rows, :]; ci = cw[rows]
        use = [!(pop[j] == 0 && all(iszero, view(Mi, :, j))) for j in eachindex(pop)]
        Mi = Mi[:, use]; pop = pop[use]
        rank(Mi) == size(Mi, 2) ||
            error("cluster $k has too few distinct sampled units to calibrate on $(nms[use])")
        T = (Mi .* ci)' * Mi
        g[rows] = 1 .+ Mi * (T \ (pop .- Mi' * ci))
    end
    _reweight(des, des.weights .* g, _ClusterCalAdj(stage, M, cw, sw .* sqrt.(cw) .* g))
end

# ---------------------------------------------------------------------
# Two-phase designs: calibration at phase 2
# ---------------------------------------------------------------------

"""
    calibrate(d::TwoPhaseDesign, terms, population = nothing; calfun = :linear, ...)

Calibrate the phase-2 weights so the phase-2 sample reproduces totals of
the model matrix for `terms` -- by default the phase-1 totals, which is the
point: information everyone has at phase 1 sharpens estimates that need
phase-2 variables (Breslow et al. 2009). When phase 1 is a weighted survey,
these are the unweighted totals of the phase-1 sample. R's `calibrate(design, phase = 2,
formula)`. The calibration variables must be complete at phase 1. The
variance then uses calibration residuals in its phase-2 component only.
"""
function calibrate(d::TwoPhaseDesign, terms::AbstractVector, population = nothing;
                   calfun::Symbol = :linear, bounds = (-Inf, Inf), maxit::Int = 50,
                   epsilon::Real = 1e-7,
                   refs::Dict{Symbol,<:Any} = Dict{Symbol,Any}())
    if population === nothing
        for t in terms, v in _termvars(t)
            any(ismissing, d.data1[!, v]) &&
                error("calibration variable $v has missing values at phase 1")
        end
        M1, nms1, _ = designmatrix(d.data1, terms; refs = refs)
        population = Dict(nms1 .=> vec(sum(M1, dims = 1)))
    end
    M, pop, _ = _calmatrix(d, terms, population, refs)
    # phase-2 weights are calibrated to the phase-1 sample, as in R; any
    # phase-1 weight is a separate factor
    w2 = d.weights ./ d.w1
    g = _calfactors(M, w2, pop, calfun, bounds; maxit = maxit, epsilon = epsilon)
    TwoPhaseDesign(d.data1, d.data, d.rows, d.stratum, d.nstrata, d.p, d.weights .* g,
                   Any[d.adjustments; _GregAdj(M, w2, w2 .* g)], d.w1, d.phase1)
end

postStratify(::TwoPhaseDesign, args...; kwargs...) =
    error("postStratify is not available for two-phase designs, as in R; use calibrate")
rake(::TwoPhaseDesign, args...; kwargs...) =
    error("rake is not available for two-phase designs; use calibrate(...; calfun = :raking)")
