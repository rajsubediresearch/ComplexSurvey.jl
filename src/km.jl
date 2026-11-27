# =====================================================================
# Survey-weighted Kaplan-Meier (R's svykm)
# =====================================================================

"""
    SurveyKM

A weighted survival curve. `time` and `surv` are the curve; `varlog` is the
design-based variance of `log(surv)` at each point when standard errors were
requested, otherwise `nothing`.

Without standard errors the curve is the weighted product-limit estimate,
starting at time 0. With them it is R's: `exp(-H)` for the weighted
Nelson-Aalen cumulative hazard `H`, with one point per death (tied deaths
each get a point) and a delta-method variance -- what R's `svykm(se = TRUE)`
returns.
"""
struct SurveyKM
    time::Vector{Float64}
    surv::Vector{Float64}
    varlog::Union{Nothing,Vector{Float64}}
    n::Int
    nevent::Int
end

nobs(k::SurveyKM) = k.n

function Base.show(io::IO, k::SurveyKM)
    q = quantile(k, [0.75, 0.5, 0.25])
    print(io, "Weighted survival curve: n = ", k.n, ", events = ", k.nevent,
          k.varlog === nothing ? "" : ", with standard errors",
          "\n  Q1 = ", q[1], "  median = ", q[2], "  Q3 = ", q[3])
end

function _km_rows(des, time, event, domain)
    t = des.data[!, time]; e = des.data[!, event]
    keep = .!ismissing.(t) .& .!ismissing.(e)
    if domain !== nothing
        length(domain) == nobs(des) || throw(DimensionMismatch(
            "domain has length $(length(domain)), design has $(nobs(des))"))
        keep .&= coalesce.(domain, false)
    end
    tv = Float64[ismissing(x) ? 0.0 : Float64(x) for x in t]
    ev = Int[ismissing(x) ? 0 : Int(x) for x in e]
    all(in((0, 1)), ev[keep]) || error("$event must be coded 0/1")
    return tv, ev, keep
end

# R's svykm_fit
function _km_plain(tv, ev, w, keep)
    idx = findall(keep)
    tt = sort(unique(tv[idx]))
    pos = Dict(t => j for (j, t) in enumerate(tt))
    dw = zeros(length(tt)); aw = zeros(length(tt))
    for i in idx
        j = pos[tv[i]]
        aw[j] += w[i]
        ev[i] == 1 && (dw[j] += w[i])
    end
    W = sum(aw)
    N = [W; W; W .- cumsum(aw[1:end-1])]
    d = [0.0; dw]
    surv = max.(0.0, cumprod(1 .- d ./ N))
    return [0.0; tt], surv
end

# R's km.stderr: delta method on the totals of the death indicators and the
# numbers at risk, through the design
function _km_se(des, tv, ev, keep)
    w = des.weights .* keep
    evrows = findall(i -> keep[i] && ev[i] == 1 && w[i] != 0, eachindex(keep))
    oo = sortperm(tv[evrows])                   # stable, as R's order()
    rows = evrows[oo]
    K = length(rows)
    K == 0 && return Float64[], Float64[], Float64[]
    n = nobs(des)
    M = zeros(n, 2K)
    for (k, r) in enumerate(rows)
        M[r, k] = 1.0
        tk = tv[r]
        @inbounds for i in 1:n
            M[i, K + k] = tv[i] >= tk ? 1.0 : 0.0
        end
    end
    tot = vec(sum(w .* M, dims = 1))
    V0 = _vcov_totals(des, M, keep)
    dN = tot[1:K]; y = tot[K+1:end]
    h = cumsum(dN ./ y)
    a = 1 ./ y; b = dN ./ y .^ 2
    Vnn = V0[1:K, 1:K]; Vyy = V0[K+1:end, K+1:end]; Vny = V0[1:K, K+1:end]
    dV = Vnn .* (a * a') .+ Vyy .* (b * b') .- Vny .* (a * b')
    dV = dV .- (Vny .* (a * b'))'
    # V[i] = sum of dV over the leading i x i block
    V = zeros(K)
    acc = 0.0
    for i in 1:K
        acc += sum(@view dV[1:i-1, i]) + sum(@view dV[i, 1:i])
        V[i] = acc
    end
    return tv[rows], exp.(-h), V
end

function _svykm1(des, tv, ev, keep, se)
    n = count(keep); ne = count(i -> keep[i] && ev[i] == 1, eachindex(keep))
    if se
        t, s, v = _km_se(des, tv, ev, keep)
        return SurveyKM(t, s, v, n, ne)
    end
    t, s = _km_plain(tv, ev, des.weights, keep)
    return SurveyKM(t, s, nothing, n, ne)
end

"""
    svykm(des, time, event; se = false, domain = nothing, by = nothing)

Survey-weighted survival curve -- R's `svykm`. `event` is 0/1 (1 = event).

- `se = false`: the weighted product-limit (Kaplan-Meier) curve.
- `se = true`: R's version with standard errors -- `exp(-H)` from the weighted
  cumulative hazard, one point per death, with the design-based variance of
  `log S(t)` in `varlog`. Works on replicate designs too, where R stops.
- `domain`: a subpopulation, kept within the full design.
- `by`: a column; returns a vector of `level => curve` pairs, one curve per
  level, each estimated as a domain.

Use `confint(curve, times)` for pointwise intervals and
`quantile(curve, p; ci = true)` for survival-time quantiles.
"""
function svykm(des::AbstractSurveyDesign, time::Symbol, event::Symbol;
               se::Bool = false, domain = nothing, by = nothing)
    tv, ev, keep = _km_rows(des, time, event, domain)
    by === nothing && return _svykm1(des, tv, ev, keep, se)
    g = des.data[!, by]
    return [l => _svykm1(des, tv, ev, keep .& coalesce.(g .== l, false), se)
            for l in _levels(g)]
end

"""
    confint(k::SurveyKM, times; level = 0.95)

Pointwise intervals for survival at `times`, on the log scale and capped at
1, from the last curve point at or before each time -- R's `confint.svykm`.
Needs a curve fitted with `se = true`. Returns an `n x 2` matrix.
"""
function confint(k::SurveyKM, times; level::Real = 0.95)
    k.varlog === nothing && error("no standard errors: fit with svykm(...; se = true)")
    z = -norminvcdf((1 - level) / 2)
    ts = times isa Real ? [times] : collect(times)
    out = zeros(length(ts), 2)
    for (j, t) in enumerate(ts)
        i = findlast(<=(t), k.time)
        i === nothing && error("time $t is before the first point of the curve")
        s = sqrt(k.varlog[i])
        out[j, 1] = exp(log(k.surv[i]) - z * s)
        out[j, 2] = min(exp(log(k.surv[i]) + z * s), 1.0)
    end
    return out
end

"""
    quantile(k::SurveyKM, p; ci = false, level = 0.95)

Survival-time quantiles: the first time the curve reaches `p` or below, or
`Inf` if it never does. Note `p` is a *survival* probability, so 0.5 is the
median survival time. With `ci = true`, also returns intervals from the
pointwise confidence band, as R's `quantile.svykm` does.
"""
function Statistics.quantile(k::SurveyKM, p; ci::Bool = false, level::Real = 0.95)
    ps = p isa Real ? [float(p)] : collect(float.(p))
    first_le(s, q) = (i = findfirst(<=(q), s); i === nothing ? Inf : k.time[i])
    q = [first_le(k.surv, pk) for pk in ps]
    ci || return q
    k.varlog === nothing && error("no standard errors: fit with svykm(...; se = true)")
    z = -norminvcdf((1 - level) / 2)
    su = exp.(log.(k.surv) .+ z .* sqrt.(k.varlog))
    sl = exp.(log.(k.surv) .- z .* sqrt.(k.varlog))
    return q, hcat([first_le(sl, pk) for pk in ps], [first_le(su, pk) for pk in ps])
end
