# =====================================================================
# Two-phase designs -- R's twophase(method = "full") for the design
# epidemiology uses: an independent phase-1 sample (a cohort), and a
# stratified simple random subsample of it at phase 2 (case-cohort studies,
# validation substudies).
#
# R builds the variance from n x n joint-inclusion ("Delta-check")
# matrices. With an independent phase 1 they collapse to
#
#   phase 1:  sum_i p_i x_i x_i'
#   phase 2:  sum_h (1 - p_h) n_h/(n_h - 1) sum_i (x_i - xbar_h)(x_i - xbar_h)'
#
# where p_h = n_h/N_h is the phase-2 sampling fraction of stratum h. That is
# R's twophase2var exactly, in linear time. Calibration at phase 2 replaces
# x by its calibration residuals in the phase-2 term only, as R does.
#
# With a clustered or stratified phase 1 the first term is a quadratic form in
# the phase-1 matrix D1 and its elementwise product with the phase-2 matrix.
# Both have block structure, so it too is computed in linear time -- see
# vcov_influence below.
# =====================================================================

"""
    TwoPhaseDesign(data; subset, strata = nothing, phase1_psu = nothing,
                   phase1_strata = nothing, phase1_weights = nothing,
                   phase1_fpc = nothing)

A two-phase design: `data` is the phase-1 sample, one row per person, and
`subset` a Bool column marking who was selected at phase 2, by stratified
simple random sampling of individuals within the levels of `strata` (one or
more phase-1 columns; `nothing` for one stratum).

By default phase 1 is an independent sample such as a cohort: R's
`twophase(id = list(~id, ~id), strata = list(NULL, ~strata), subset = ~subset)`
with its default `method = "full"`. When phase 1 is itself a survey, describe
it with `phase1_psu`, `phase1_strata`, `phase1_weights` and `phase1_fpc`, as in
[`SurveyDesign`](@ref) with one sampling stage.

Phase-2 sampling fractions are the observed ones, `n_h / N_h`, and every
estimator runs on the phase-2 sample with weights `N_h / n_h`, times the
phase-1 weight if there is one. The variance has a phase-1 and a phase-2
component, as in R.

```julia
# case-cohort: all cases, plus a random subcohort
cc = TwoPhaseDesign(nwtco; subset = :cc, strata = :rel)
svycoxph(cc, :edrel, :rel, [:stage_c, :histol_c, :age_yr])

# then calibrate phase 2 to phase-1 totals (Breslow et al. 2009)
svycoxph(calibrate(cc, [:stage_c, :histol_c, :instit_c]), :edrel, :rel, [...])

# a stored-sample substudy of a clustered, stratified survey
TwoPhaseDesign(df; subset = :assayed, strata = [:sex, :agegrp],
               phase1_strata = :SDMVSTRA, phase1_psu = :SDMVPSU,
               phase1_weights = :WTMEC2YR)
```

Without `phase1_fpc`, phase-1 clusters are treated as sampled with
replacement, the usual approximation for national surveys. R needs the
phase-1 sampling fraction instead: given clusters or strata but neither
`probs` nor `fpc`, its `"full"` method takes the phase-1 probabilities to be
one and so leaves out the phase-1 variance.
"""
struct TwoPhaseDesign <: AbstractSurveyDesign
    data1::DataFrame              # phase 1: the full sample
    data::DataFrame               # phase 2 rows
    rows::Vector{Int}             # their positions in data1
    stratum::Vector{Int}          # phase-2 stratum of each phase-2 row
    nstrata::Int
    p::Vector{Float64}            # phase-2 sampling fraction of each row
    weights::Vector{Float64}
    adjustments::Vector{Any}      # phase-2 calibration
    w1::Vector{Float64}           # phase-1 weight of each phase-2 row
    phase1::Any                   # _Phase1, or `nothing` for an independent sample
end

# phase-1 sampling, for each phase-2 row
struct _Phase1
    psu::Vector{Int}
    stratum::Vector{Int}
    n::Vector{Float64}            # PSUs sampled at phase 1 in the row's stratum
    f::Vector{Float64}            # phase-1 sampling fraction; 0 = with replacement
end

const TaylorDesign = Union{SurveyDesign,TwoPhaseDesign}

function _phase1(data, rows, psu, strata, weights, fpc)
    all(isnothing, (psu, strata, weights, fpc)) && return nothing, ones(length(rows))
    d = data
    if weights === nothing && fpc === nothing
        d = copy(data)
        d[!, :_phase1_weight] = ones(nrow(d))
        weights = :_phase1_weight
    end
    length(_columns(psu)) <= 1 ||
        error("phase 1 can have one sampling stage only; give the first-stage clusters")
    des = SurveyDesign(d; psu = psu, strata = strata, weights = weights, fpc = fpc)
    if des.stages === nothing
        n = _unitcounts(des.psu, des.strata)
        f = zeros(nobs(des))
    else
        n = des.stages.sampsize[:, 1]
        f = min.(n ./ des.stages.popsize[:, 1], 1.0)
    end
    return _Phase1(des.psu[rows], des.strata[rows], n[rows], f[rows]), des.weights[rows]
end

function TwoPhaseDesign(data::DataFrame; subset::Symbol, strata = nothing,
                        phase1_psu = nothing, phase1_strata = nothing,
                        phase1_weights = nothing, phase1_fpc = nothing)
    s = data[!, subset]
    any(ismissing, s) && error("missing values in subset column $subset")
    sel = Bool.(collect(s))
    any(sel) || error("no rows are selected at phase 2")
    if strata === nothing
        index = ones(Int, nrow(data)); H = 1
    else
        index, lev = _categories(data, _asvec(strata))
        H = length(lev)
    end
    N = zeros(Int, H); n = zeros(Int, H)
    for i in eachindex(index)
        N[index[i]] += 1
        sel[i] && (n[index[i]] += 1)
    end
    any(==(0), n) && error("some phase-2 strata have zero sampling fraction")
    rows = findall(sel)
    p = [n[index[i]] / N[index[i]] for i in rows]
    ph1, w1 = _phase1(data, rows, phase1_psu, phase1_strata, phase1_weights, phase1_fpc)
    TwoPhaseDesign(data, data[rows, :], rows, index[rows], H, p, w1 ./ p, Any[], w1, ph1)
end

nobs(d::TwoPhaseDesign) = nrow(d.data)

"""
    degf(d::TwoPhaseDesign)

Phase-2 sample size minus the number of phase-2 strata -- R's
`degf(design\$phase2)`.
"""
degf(d::TwoPhaseDesign) = nobs(d) - d.nstrata
dof(d::TwoPhaseDesign) = degf(d)

function degf(d::TwoPhaseDesign, mask::AbstractVector)
    length(mask) == nobs(d) || throw(DimensionMismatch(
        "mask has length $(length(mask)), design has $(nobs(d))"))
    m = coalesce.(mask, false)
    return count(m) - length(unique(d.stratum[m]))
end

# x' D1 x over the rows given, where D1 is the phase-1 design matrix: 1 - f
# within a PSU, -(1 - f)/(n - 1) between PSUs of one stratum, 0 otherwise
function _phase1quad(x, rows::Vector{Int}, ph::_Phase1)
    k = size(x, 2)
    Q = zeros(k, k)
    for g in _grouprows(ph.stratum, rows)
        n = ph.n[g[1]]; f = ph.f[g[1]]
        f >= 1 && continue
        z = _grouptotals(x, _grouprows(ph.psu, g))
        if n < 2
            Q .+= (1 - f) .* (z' * z)
        else
            t = vec(sum(z, dims = 1))
            Q .+= ((1 - f) / (n - 1)) .* (n .* (z' * z) .- t * t')
        end
    end
    return Q
end

# phase-1 component: x' (D1 - D1 .* D2) x, with D2 the phase-2 design matrix
# (1 - p on the diagonal, -(1 - p)/(n_h - 1) within a phase-2 stratum)
function _phase1var(d::TwoPhaseDesign, U, members)
    ph = d.phase1
    ph === nothing && return (U .* d.p)' * U
    V = _phase1quad(U, collect(1:nobs(d)), ph)
    for idx in members
        nh = length(idx)
        nh == 0 && continue
        a = 1 - d.p[idx[1]]
        b = nh == 1 ? 0.0 : -a / (nh - 1)
        Z = U[idx, :]
        V .-= (a - b) .* ((Z .* (1 .- ph.f[idx]))' * Z)
        b == 0 || (V .-= b .* _phase1quad(U, idx, ph))
    end
    return V
end

function vcov_influence(d::TwoPhaseDesign, U::AbstractMatrix)
    n, k = size(U)
    n == nobs(d) || throw(DimensionMismatch(
        "influence matrix has $n rows, design has $(nobs(d))"))
    X2 = Matrix{Float64}(U)
    for adj in d.adjustments
        _adjust!(X2, adj)
    end
    V2 = zeros(k, k)
    members = [Int[] for _ in 1:d.nstrata]
    for i in 1:n
        push!(members[d.stratum[i]], i)
    end
    V1 = _phase1var(d, U, members)
    for idx in members
        nh = length(idx)
        nh == 0 && continue
        ph = d.p[idx[1]]
        Z = X2[idx, :]
        if nh == 1
            V2 .+= (1 - ph) .* (Z' * Z)
        else
            Zc = Z .- sum(Z, dims = 1) ./ nh
            V2 .+= ((1 - ph) * nh / (nh - 1)) .* (Zc' * Zc)
        end
    end
    V = V1 .+ V2
    return (V .+ V') ./ 2
end

function Base.show(io::IO, d::TwoPhaseDesign)
    println(io, "TwoPhaseDesign")
    println(io, "  phase 1:        ", nrow(d.data1),
            d.phase1 === nothing ? " (independent sample)" : " (survey sample)")
    println(io, "  phase 2:        ", nobs(d), " in ", d.nstrata,
            d.nstrata == 1 ? " stratum" : " strata")
    println(io, "  sampling fractions: ", join(round.(sort(unique(d.p)), sigdigits = 4), ", "))
    print(io,   "  df:             ", degf(d))
    isempty(d.adjustments) || print(io, "\n  phase 2 calibrated")
end
