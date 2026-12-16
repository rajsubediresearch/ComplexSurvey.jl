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
# =====================================================================

"""
    TwoPhaseDesign(data; subset, strata = nothing)

A two-phase design: `data` is the phase-1 sample -- an independent sample
such as a cohort, one row per person -- and `subset` a Bool column marking
who was selected at phase 2, by stratified simple random sampling within
the levels of `strata` (a phase-1 column; `nothing` for one stratum). R's
`twophase(id = list(~id, ~id), strata = list(NULL, ~strata), subset = ~subset)`
with its default `method = "full"`.

Phase-2 sampling fractions are the observed ones, `n_h / N_h`, and every
estimator runs on the phase-2 sample with weights `N_h / n_h`. The variance
has a phase-1 and a phase-2 component, as in R.

```julia
# case-cohort: all cases, plus a random subcohort
cc = TwoPhaseDesign(nwtco; subset = :cc, strata = :rel)
svycoxph(cc, :edrel, :rel, [:stage_c, :histol_c, :age_yr])

# then calibrate phase 2 to phase-1 totals (Breslow et al. 2009)
svycoxph(calibrate(cc, [:stage_c, :histol_c, :instit_c]), :edrel, :rel, [...])
```

Clustered, stratified or weighted phase-1 designs are not supported: phase
1 must be an independent sample with equal weight.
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
end

const TaylorDesign = Union{SurveyDesign,TwoPhaseDesign}

function TwoPhaseDesign(data::DataFrame; subset::Symbol, strata = nothing)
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
    TwoPhaseDesign(data, data[rows, :], rows, index[rows], H, p, 1 ./ p, Any[])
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

function vcov_influence(d::TwoPhaseDesign, U::AbstractMatrix)
    n, k = size(U)
    n == nobs(d) || throw(DimensionMismatch(
        "influence matrix has $n rows, design has $(nobs(d))"))
    V1 = (U .* d.p)' * U
    X2 = Matrix{Float64}(U)
    for adj in d.adjustments
        _adjust!(X2, adj)
    end
    V2 = zeros(k, k)
    members = [Int[] for _ in 1:d.nstrata]
    for i in 1:n
        push!(members[d.stratum[i]], i)
    end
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
    println(io, "  phase 1:        ", nrow(d.data1), " (independent sample)")
    println(io, "  phase 2:        ", nobs(d), " in ", d.nstrata,
            d.nstrata == 1 ? " stratum" : " strata")
    println(io, "  sampling fractions: ", join(round.(sort(unique(d.p)), sigdigits = 4), ", "))
    print(io,   "  df:             ", degf(d))
    isempty(d.adjustments) || print(io, "\n  phase 2 calibrated")
end
