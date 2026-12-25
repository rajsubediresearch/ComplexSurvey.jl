# =====================================================================
# Replicate-weight designs
#
# A replicate design carries the full-sample weights plus R columns of
# replicate weights. Every estimate is recomputed with each replicate
# column, and the variance is R's svrVar (survey/R/surveyrep.R):
#
#     V = scale * sum_r rscales_r (theta_r - centre)(theta_r - centre)'
#
# with centre = the full-sample estimate when mse = true, and otherwise the
# plain mean of the replicates with rscales_r > 0 -- R's default
# (options(survey.replicates.mse = FALSE)), except for ACS weights, where R
# switches mse on.
# =====================================================================

const REPLICATE_TYPES = (:BRR, :Fay, :JK1, :JKn, :bootstrap, :ACS,
                         :successive_difference, :JK2, :other)

"""
    ReplicateDesign(data; weights, repweights, type, scale = nothing,
                    rscales = nothing, rho = nothing, mse = nothing,
                    combined_weights = true, degf = nothing)

A survey design described by replicate weights instead of strata and PSUs --
R's `svrepdesign`. Use it for data that ship replicate weights (ACS PUMS,
MEPS, many national surveys whose public files withhold the design
variables), or build one from a [`SurveyDesign`](@ref) with
[`as_replicate`](@ref).

- `weights`: the full-sample weight column.
- `repweights`: the replicate weight columns, as a vector of names, a
  `Regex` matched against the column names (`r"^PWGTP\\d+\$"`), or an
  `n x R` matrix.
- `type`: how the replicates were made, which fixes the variance multipliers
  exactly as `svrepdesign` does:

| `type` | `scale` | `rscales` |
|:--|:--|:--|
| `:BRR` | `1/R` | 1 |
| `:Fay` (needs `rho`) | `1/(R (1-rho)^2)` | 1 |
| `:JK1` | `(R-1)/R` unless given | 1 |
| `:JKn` | 1 | must be given, `(n_h-1)/n_h` per replicate |
| `:bootstrap` | `1/(R-1)` unless given; pass your data's (R's `as.svrepdesign(type = "bootstrap")` uses `m/((m-1)(R-1))`, `m` the harmonic mean of the strata's PSU counts) | 1 |
| `:ACS`, `:successive_difference` | `4/R` | 1 |
| `:JK2` | 1 | 1 |
| `:other` | as given (default 1) | as given (default 1) |

- `mse`: centre the variance on the full-sample estimate rather than the
  mean of the replicates. Defaults to `false`, R's default, except for `:ACS`,
  where it is `true` as the Census Bureau's formula requires.
- `combined_weights = false` means the replicate columns are multipliers of
  the full-sample weight rather than weights in their own right.
- `degf`: design degrees of freedom. By default the rank of the replicate
  weight matrix minus one, as R computes it.

```julia
acs = ReplicateDesign(pums; weights = :PWGTP, repweights = r"^PWGTP\\d+\$",
                      type = :ACS)
svymean(acs, :AGEP)
```
"""
struct ReplicateDesign <: AbstractSurveyDesign
    data::DataFrame
    weights::Vector{Float64}       # full-sample weights
    repweights::Matrix{Float64}    # n x R analysis weights (combined)
    type::Symbol
    scale::Float64
    rscales::Vector{Float64}
    mse::Bool
    rho::Float64
    df::Int
end

function _repcols(data::DataFrame, repweights)
    if repweights isa AbstractMatrix
        size(repweights, 1) == nrow(data) || throw(DimensionMismatch(
            "repweights has $(size(repweights, 1)) rows, data has $(nrow(data))"))
        return Matrix{Float64}(repweights)
    end
    names_ = repweights isa Regex ?
        [Symbol(c) for c in names(data) if occursin(repweights, c)] :
        collect(Symbol, repweights)
    isempty(names_) && error("no replicate weight columns matched $(repr(repweights))")
    M = zeros(Float64, nrow(data), length(names_))
    for (j, c) in enumerate(names_)
        col = data[!, c]
        any(ismissing, col) && error("missing values in replicate weight column $c")
        M[:, j] = Float64.(col)
    end
    return M
end

# R: qr(weights(design, "analysis"), tol = 1e-5)$rank - 1. A rank, so the
# exact tolerance only matters for near-degenerate weights; the dependencies
# that matter (JKn: the two replicates of a two-PSU stratum sum to twice the
# full weight) are exact.
_repdf(A::AbstractMatrix) = isempty(A) ? 0 : rank(A; rtol = 1e-5) - 1

function ReplicateDesign(data::DataFrame; weights::Symbol, repweights,
                         type::Symbol, scale = nothing, rscales = nothing,
                         rho = nothing, mse = nothing,
                         combined_weights::Bool = true, degf = nothing)
    type in REPLICATE_TYPES || throw(ArgumentError(
        "type = :$type; must be one of " * join(string.(":", REPLICATE_TYPES), ", ")))
    w = data[!, weights]
    any(ismissing, w) && error("missing values in weights column $weights")
    w = Float64.(collect(w))
    any(<(0), w) && error("negative weights in $weights")

    A = _repcols(data, repweights)
    combined_weights || (A = A .* w)
    R = size(A, 2)
    R >= 2 || error("need at least two replicate weight columns, found $R")

    rs = rscales === nothing ? nothing :
         (rscales isa Real ? fill(float(rscales), R) : Float64.(collect(rscales)))
    rs === nothing || length(rs) == R ||
        error("rscales has length $(length(rs)), there are $R replicates")

    sc = scale === nothing ? nothing : float(scale)
    rh = 0.0
    if type === :BRR
        sc = 1 / R
    elseif type === :Fay
        rho === nothing && error("type = :Fay needs `rho`")
        rh = float(rho)
        sc = 1 / (R * (1 - rh)^2)
    elseif type === :JK1
        sc === nothing && (sc = (R - 1) / R)
    elseif type === :JKn
        rs === nothing && error("type = :JKn needs `rscales`, (n_h - 1)/n_h for each replicate")
    elseif type === :bootstrap
        sc === nothing && (sc = 1 / (R - 1))
    elseif type in (:ACS, :successive_difference)
        sc = 4 / R; rs = ones(R)
    elseif type === :JK2
        sc = 1.0; rs = ones(R)
    end
    sc === nothing && (sc = 1.0)
    rs === nothing && (rs = ones(R))
    m = mse === nothing ? (type === :ACS) : Bool(mse)

    df = degf === nothing ? _repdf(A) : Int(degf)
    ReplicateDesign(data, w, A, type, sc, rs, m, rh, df)
end

nobs(d::ReplicateDesign) = nrow(d.data)
degf(d::ReplicateDesign) = d.df
dof(d::ReplicateDesign) = d.df

"""
    degf(d::ReplicateDesign, mask)

Degrees of freedom for the rows in `mask`: the rank of their replicate
weights minus one, which is what R recomputes when a replicate design is
subset.
"""
function degf(d::ReplicateDesign, mask::AbstractVector)
    length(mask) == nobs(d) || throw(DimensionMismatch(
        "mask has length $(length(mask)), design has $(nobs(d))"))
    rows = findall(x -> coalesce(x, false), mask)
    return _repdf(@view d.repweights[rows, :])
end

nreplicates(d::ReplicateDesign) = size(d.repweights, 2)

function Base.show(io::IO, d::ReplicateDesign)
    println(io, "ReplicateDesign (", d.type, ")")
    println(io, "  observations: ", nobs(d))
    println(io, "  replicates:   ", nreplicates(d))
    println(io, "  scale:        ", round(d.scale, sigdigits = 6),
            all(==(1), d.rscales) ? "" : "  (rscales vary by replicate)")
    println(io, "  mse:          ", d.mse)
    println(io, "  df:           ", d.df)
    print(io,   "  sum(weights): ", sum(d.weights))
end

"""
    as_replicate(des::SurveyDesign; type = nothing, replicates = 200, rho = nothing,
                 mse = false, rng = Random.default_rng())

Replicate weights built from a [`SurveyDesign`](@ref) -- R's `as.svrepdesign`.

| `type` | what it does | needs |
|:--|:--|:--|
| `:JKn` | leaves out one PSU at a time, rescaling its stratum | 2+ PSUs per stratum |
| `:JK1` | leaves out one PSU at a time | an unstratified design |
| `:BRR` | balanced half-samples | an even number of PSUs per stratum |
| `:Fay` | BRR with weights `2 - rho` and `rho` instead of 2 and 0 | as BRR, and `0 < rho < 1` |
| `:bootstrap` | resamples `n_h` of the `n_h` PSUs in each stratum (Canty and Davison) | 2+ PSUs per stratum |
| `:subbootstrap` | resamples `n_h - 1` PSUs (Rao and Wu) | 2+ PSUs per stratum |

The default is `:JKn` for a stratified design and `:JK1` otherwise. For
publication with a bootstrap, set `rng` (for example
`rng = Random.MersenneTwister(1)`) and use at least several hundred
`replicates`.

Jackknife weights are the same as R's. For BRR and Fay a different balanced
(Hadamard) matrix may be used, so individual replicates differ from R's, but
the variance of a total does not depend on which one is chosen when every
stratum has two PSUs. Strata with more than two PSUs are split into pairs in
data order, as R does. Bootstrap weights are random, so they agree with R's
only up to simulation error.

A first-stage finite population correction is carried into the jackknife; BRR
and the bootstraps drop it with a warning. Later sampling stages are always
dropped. Convert first and calibrate afterwards: calibrated designs are an
error, as in R.
"""
function as_replicate(des::SurveyDesign; type::Union{Nothing,Symbol} = nothing,
                      replicates::Int = 200, rho = nothing, mse::Bool = false,
                      rng::Random.AbstractRNG = Random.default_rng())
    isempty(des.adjustments) ||
        error("post-stratify, rake or calibrate the design after adding replicate " *
              "weights, not before")
    ty = type === nothing ? (des.nstrata > 1 ? :JKn : :JK1) : type
    ty in (:JKn, :JK1, :BRR, :Fay, :bootstrap, :subbootstrap) || error(
        "as_replicate cannot build type = :$ty; use :JKn, :JK1, :BRR, :Fay, " *
        ":bootstrap or :subbootstrap")
    ty === :JK1 && des.nstrata > 1 &&
        error("JK1 is for unstratified designs; use type = :JKn")

    members = [Int[] for _ in 1:des.nstrata]
    for i in 1:des.npsu
        push!(members[des.psu_stratum[i]], i)
    end
    any(length(m) < 2 for m in members) &&
        error("a stratum has a single PSU; replicate weights need at least two per stratum")

    # first-stage sampling fraction, per stratum
    f = zeros(des.nstrata)
    if des.stages !== nothing
        st = des.stages
        for i in eachindex(des.strata)
            f[des.strata[i]] = min(st.sampsize[i, 1] / st.popsize[i, 1], 1.0)
        end
        size(st.ids, 2) > 1 && any(>(0), f) &&
            @warn "only the first sampling stage is used for replicate weights"
        ty in (:JKn, :JK1) || all(iszero, f) ||
            @warn "the finite population correction is dropped for type = :$ty"
    end

    rh = 0.0
    if ty === :JKn || ty === :JK1
        # one replicate per PSU, in stratum order
        R = des.npsu
        M = ones(des.npsu, R); rs = zeros(R); r = 0
        for h in 1:des.nstrata, i in members[h]
            r += 1
            nh = length(members[h])
            M[members[h], r] .= nh / (nh - 1)
            M[i, r] = 0.0
            rs[r] = (1 - f[h]) * (nh - 1) / nh
        end
        scale = 1.0
        if ty === :JK1
            scale = rs[1]; rs = ones(R)
        end
    elseif ty === :BRR || ty === :Fay
        if ty === :Fay
            rho === nothing && error("type = :Fay needs `rho`")
            rh = float(rho)
            0 <= rh < 1 || error("rho must be at least 0 and below 1")
        end
        M = _brrmultipliers(members, des.npsu, rh)
        R = size(M, 2); rs = ones(R)
        scale = 1 / (R * (1 - rh)^2)
    else
        replicates >= 2 || error("need at least two replicates")
        R = replicates; rs = ones(R)
        M = zeros(des.npsu, R)
        for r in 1:R, m in members
            nh = length(m)
            if ty === :bootstrap
                for i in rand(rng, m, nh)
                    M[i, r] += 1
                end
            else
                for i in rand(rng, m, nh - 1)
                    M[i, r] += nh / (nh - 1)
                end
            end
        end
        if ty === :bootstrap
            hm = des.nstrata / sum(1 / length(m) for m in members)   # harmonic mean
            scale = hm / ((hm - 1) * (R - 1))
        else
            scale = 1 / (R - 1)
        end
    end

    A = des.weights .* M[des.psu, :]
    label = ty === :subbootstrap ? :bootstrap : ty
    ReplicateDesign(des.data, copy(des.weights), A, label, scale, rs, mse, rh, _repdf(A))
end

# Half-sample multipliers: 2 - rho for the PSU kept in each pair, rho for the
# other, by the rows of a Hadamard matrix after its first (constant) row.
function _brrmultipliers(members, npsu::Int, rho::Float64)
    pairs_ = Tuple{Int,Int}[]
    for m in members
        iseven(length(m)) || error("BRR needs an even number of PSUs in every " *
                                   "stratum; use :JKn or a bootstrap instead")
        for k in 1:2:length(m)
            push!(pairs_, (m[k], m[k+1]))
        end
    end
    H = _hadamard(length(pairs_) + 1)
    M = zeros(npsu, size(H, 2))
    for r in axes(H, 2), (k, (i, j)) in enumerate(pairs_)
        first_ = H[k+1, r] > 0
        M[i, r] = first_ ? 2 - rho : rho
        M[j, r] = first_ ? rho : 2 - rho
    end
    return M
end

_isprime(n::Int) = n > 1 && all(k -> n % k != 0, 2:isqrt(n))

"""
    _hadamard(n)

A Hadamard matrix of the smallest order `m >= n` that can be built from the
Paley constructions and doubling, with a constant first row.
"""
function _hadamard(n::Int)
    m = max(4, 4 * cld(n, 4))
    while true
        H = _hadamard_exact(m)
        if H !== nothing
            H = H .* H[1:1, :]                 # make the first row all ones
            H * H' == m * I || error("internal: Hadamard construction failed for order $m")
            return H
        end
        m += 4
    end
end

function _hadamard_exact(m::Int)
    m == 1 && return ones(Int, 1, 1)
    m == 2 && return [1 1; 1 -1]
    m % 4 == 0 || return nothing
    if _isprime(m - 1)                         # Paley I: m - 1 = 3 (mod 4)
        S = _paleycore(m - 1)
        S[2:end, 1] .= -1
        return S + Matrix{Int}(I, m, m)
    end
    q = m ÷ 2 - 1
    if _isprime(q) && q % 4 == 1               # Paley II
        S = _paleycore(q)
        S[2:end, 1] .= 1
        return kron(S, [1 1; 1 -1]) + kron(Matrix{Int}(I, q + 1, q + 1), [1 -1; -1 -1])
    end
    H = _hadamard_exact(m ÷ 2)
    H === nothing && return nothing
    return [H H; H -H]
end

# bordered matrix of quadratic residue symbols chi(i - j) modulo a prime q
function _paleycore(q::Int)
    chi = fill(-1, q)
    chi[1] = 0
    for k in 1:q-1
        chi[(k * k) % q + 1] = 1
    end
    S = zeros(Int, q + 1, q + 1)
    S[1, 2:end] .= 1
    for i in 1:q, j in 1:q
        S[i+1, j+1] = chi[mod(i - j, q) + 1]
    end
    return S
end

# ---------------------------------------------------------------------
# Any statistic at all
# ---------------------------------------------------------------------

"""
    withreplicates(f, des::ReplicateDesign; labels = nothing)
    withreplicates(des::ReplicateDesign, f; labels = nothing)

Design-based standard error for any statistic you can compute from weights --
R's `withReplicates`. `f(w, data)` receives a weight vector and the design's
DataFrame and returns a number or a vector of numbers. It is called once with
the full-sample weights and once with every column of replicate weights.

A number gives a [`SurveyEstimate`](@ref) and a vector a
[`SurveyEstimates`](@ref), with its covariance matrix, ready for
[`svycontrast`](@ref).

```julia
rep = as_replicate(des)
withreplicates(rep) do w, d              # ratio of two mean BMIs
    ok = .!ismissing.(d.bmi)
    m = ok .& (d.sex .== "Male"); f = ok .& (d.sex .== "Female")
    (sum(w[m] .* d.bmi[m]) / sum(w[m])) / (sum(w[f] .* d.bmi[f]) / sum(w[f]))
end
```

`f` must handle missing values itself, and must use the weights it is given
rather than the design's own weight column. The jackknife (`:JKn`, `:JK1`) can
be inconsistent for statistics that are not smooth, such as quantiles; use BRR
or a bootstrap for those.
"""
function withreplicates(f, des::ReplicateDesign; labels = nothing)
    full = f(des.weights, des.data)
    full isa Union{Real,AbstractVector{<:Real}} ||
        error("the function must return a number or a vector of numbers, " *
              "got $(typeof(full))")
    est = full isa Real ? [float(full)] : collect(float.(full))
    T = zeros(nreplicates(des), length(est))
    for r in 1:nreplicates(des)
        t = f(des.repweights[:, r], des.data)
        length(t) == length(est) ||
            error("the function returned $(length(t)) values for replicate $r and " *
                  "$(length(est)) for the full sample")
        T[r, :] .= t
    end
    V = _svrvar(des, T, est)
    if full isa Real
        name = labels === nothing ? "withreplicates" : string(labels isa AbstractVector ? only(labels) : labels)
        return SurveyEstimate(name, est[1], sqrt(max(V[1, 1], 0.0)), degf(des), nobs(des),
                              NaN, sum(des.weights))
    end
    labs = labels === nothing ? string.("theta", eachindex(est)) : string.(collect(labels))
    length(labs) == length(est) || error("$(length(labs)) labels for $(length(est)) values")
    return SurveyEstimates(:theta, labs, collect(Any, labs), est, Matrix((V .+ V') ./ 2),
                           degf(des), nobs(des), fill(NaN, length(est)), NaN, "withreplicates")
end

withreplicates(des::ReplicateDesign, f; kwargs...) = withreplicates(f, des; kwargs...)

# ---------------------------------------------------------------------
# The replicate variance (R's svrVar)
# ---------------------------------------------------------------------

"""
    _svrvar(d, thetas, theta)

`thetas` is R x p (one row per replicate), `theta` the full-sample estimate.
Replicates giving non-finite estimates -- a domain with no weight in that
replicate -- are dropped with a warning, as R does.
"""
function _svrvar(d::ReplicateDesign, thetas::AbstractMatrix, theta::AbstractVector)
    ok = [all(isfinite, @view thetas[r, :]) for r in axes(thetas, 1)]
    rs = d.rscales
    if !all(ok)
        nbad = count(!, ok)
        nbad == length(ok) && error("all replicates gave non-finite estimates")
        @warn "$nbad replicates gave non-finite results and were discarded" maxlog = 1
        thetas = thetas[ok, :]; rs = rs[ok]
    end
    centre = d.mse ? collect(theta)' :
             sum(thetas[rs .> 0, :], dims = 1) ./ count(>(0), rs)
    D = (thetas .- centre) .* sqrt.(rs)
    V = d.scale .* (D' * D)
    return (V .+ V') ./ 2
end

# ---------------------------------------------------------------------
# Means and totals of the columns of M over the rows in `keep`. These are
# what most estimators reduce to; each design type supplies its own.
# ---------------------------------------------------------------------

function _vcov_means(d::TaylorDesign, M::AbstractMatrix, keep::AbstractVector)
    w = d.weights .* keep
    W = sum(w)
    m = vec(sum(w .* M, dims = 1)) ./ W
    return vcov_influence(d, (w .* (M .- m')) ./ W)
end

_vcov_totals(d::TaylorDesign, M::AbstractMatrix, keep::AbstractVector) =
    vcov_influence(d, (d.weights .* keep) .* M)

function _vcov_means(d::ReplicateDesign, M::AbstractMatrix, keep::AbstractVector)
    w = d.weights .* keep
    theta = vec(sum(w .* M, dims = 1)) ./ sum(w)
    Ak = d.repweights .* keep
    T = (Ak' * M) ./ vec(sum(Ak, dims = 1))
    return _svrvar(d, T, theta)
end

function _vcov_totals(d::ReplicateDesign, M::AbstractMatrix, keep::AbstractVector)
    theta = vec(sum((d.weights .* keep) .* M, dims = 1))
    T = (d.repweights .* keep)' * M
    return _svrvar(d, T, theta)
end
