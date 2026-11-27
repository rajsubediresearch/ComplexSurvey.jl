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
| `:bootstrap` | `1/(R-1)` unless given; pass your data's (R's Rao–Wu weights from `as.svrepdesign` use `mean(n_h/(n_h-1))/(R-1)`) | 1 |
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
    as_replicate(des::SurveyDesign; type = :JKn)

Replicate weights built from a stratified cluster design -- R's
`as.svrepdesign(design, type = "JKn")`. One replicate per PSU: that PSU's
weights are set to zero and the other PSUs in its stratum are scaled up by
`n_h/(n_h - 1)`. `rscales` are `(n_h - 1)/n_h`.

Only `:JKn` is built here. BRR and Fay weights depend on R's particular
Hadamard matrices and bootstrap weights on its random-number stream; to
reproduce R's, export them from R and pass them to [`ReplicateDesign`](@ref).

Single-PSU strata cannot be jackknifed and are an error.
"""
function as_replicate(des::SurveyDesign; type::Symbol = :JKn, mse::Bool = false)
    type === :JKn || error("as_replicate builds :JKn only; see the docstring for other types")
    members = [Int[] for _ in 1:des.nstrata]
    for i in 1:des.npsu
        push!(members[des.psu_stratum[i]], i)
    end
    any(length(m) < 2 for m in members) &&
        error("a stratum has a single PSU; JKn needs at least two per stratum")
    R = des.npsu
    A = zeros(nobs(des), R)
    rs = zeros(R)
    r = 0
    for h in 1:des.nstrata, i in members[h]          # replicates in stratum order
        r += 1
        nh = length(members[h])
        rs[r] = (nh - 1) / nh
        @inbounds for row in 1:nobs(des)
            p = des.psu[row]
            A[row, r] = p == i ? 0.0 :
                        (des.psu_stratum[p] == h ? des.weights[row] * nh / (nh - 1) :
                                                    des.weights[row])
        end
    end
    ReplicateDesign(des.data, copy(des.weights), A, :JKn, 1.0, rs, mse, 0.0, _repdf(A))
end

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

function _vcov_means(d::SurveyDesign, M::AbstractMatrix, keep::AbstractVector)
    w = d.weights .* keep
    W = sum(w)
    m = vec(sum(w .* M, dims = 1)) ./ W
    return vcov_influence(d, (w .* (M .- m')) ./ W)
end

_vcov_totals(d::SurveyDesign, M::AbstractMatrix, keep::AbstractVector) =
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
