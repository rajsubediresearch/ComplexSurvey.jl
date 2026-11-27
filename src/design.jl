# =====================================================================
# The survey design object
# =====================================================================

"""
    AbstractSurveyDesign

Supertype of [`SurveyDesign`](@ref) (strata, PSUs, Taylor linearization) and
[`ReplicateDesign`](@ref) (replicate weights). Every estimator accepts either.
"""
abstract type AbstractSurveyDesign end

"""
    SurveyDesign(data; strata, psu, weights, lonely_psu = :fail)

A stratified, single-stage, with-replacement survey design.

`lonely_psu` says what to do with strata that contain a single PSU, which
have no within-stratum variance to estimate. The options and their results
match R's `options(survey.lonely.psu = ...)`:

| option       | single-PSU stratum contributes                                   |
|:-------------|:-----------------------------------------------------------------|
| `:fail`      | nothing -- construction errors (R's default)                     |
| `:certainty` | zero (treated as sampled with certainty)                         |
| `:remove`    | zero (identical to `:certainty` for the variance, as in R)       |
| `:adjust`    | its PSU total centred on the grand mean of all PSU totals        |
| `:average`   | the average of the other strata (total variance scaled up)       |

`:adjust` is the conservative choice most analysts use; `:certainty` is
right only when the stratum really was a certainty selection. Designs in
which every stratum has two or more PSUs (NHANES, most DHS surveys) are
unaffected by this setting.

As in R with its default `survey.adjust.domain.lonely = FALSE`, a stratum
that has several PSUs but only one inside a domain is *not* treated as
lonely: the out-of-domain PSUs contribute zeros, which is the standard
domain estimator.

PSU identifiers are automatically nested within strata, so the recycled
`SDMVPSU` codes (1, 2) that NHANES uses are handled correctly without a
`nest = TRUE` flag.

# Example
```julia
des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
```
"""
struct SurveyDesign <: AbstractSurveyDesign
    data::DataFrame
    strata::Vector{Int}       # 1-based stratum index, per row
    psu::Vector{Int}          # 1-based PSU index, unique across strata
    psu_stratum::Vector{Int}  # stratum index, per PSU
    weights::Vector{Float64}
    nstrata::Int
    npsu::Int
    lonely_psu::Symbol        # :fail, :certainty, :remove, :adjust or :average
    # variance adjustments from postStratify / rake / calibrate, applied in
    # order to the influence matrix before it is collapsed to PSU totals
    adjustments::Vector{Any}
end

SurveyDesign(data, strata, psu, psu_stratum, weights, nstrata, npsu, lonely_psu) =
    SurveyDesign(data, strata, psu, psu_stratum, weights, nstrata, npsu, lonely_psu, Any[])

const LONELY_PSU_OPTIONS = (:fail, :certainty, :remove, :adjust, :average)

function SurveyDesign(data::DataFrame; strata::Symbol, psu::Symbol, weights::Symbol,
                      lonely_psu::Symbol = :fail)
    lonely_psu in LONELY_PSU_OPTIONS || throw(ArgumentError(
        "lonely_psu = :$lonely_psu; must be one of " *
        join(string.(":", LONELY_PSU_OPTIONS), ", ")))
    hraw = data[!, strata]
    iraw = data[!, psu]
    wraw = data[!, weights]

    any(ismissing, hraw) && error("missing values in strata column $strata")
    any(ismissing, iraw) && error("missing values in psu column $psu")
    any(ismissing, wraw) && error("missing values in weights column $weights")

    w = Float64.(collect(wraw))
    any(<(0), w) && error("negative weights in $weights")

    hkeys = unique(hraw)
    hmap = Dict(k => j for (j, k) in enumerate(hkeys))
    h = Int[hmap[x] for x in hraw]

    pairs = collect(zip(hraw, iraw))
    pkeys = unique(pairs)
    pmap = Dict(k => j for (j, k) in enumerate(pkeys))
    p = Int[pmap[k] for k in pairs]

    psu_stratum = zeros(Int, length(pkeys))
    for r in eachindex(h)
        psu_stratum[p[r]] = h[r]
    end

    H = length(hkeys)
    npsu_h = zeros(Int, H)
    for s in psu_stratum
        npsu_h[s] += 1
    end
    single = findall(==(1), npsu_h)
    if lonely_psu === :fail && !isempty(single)
        shown = join(string.(hkeys[single[1:min(end, 5)]]), ", ")
        more = length(single) > 5 ? ", ..." : ""
        throw(ArgumentError(
            "$(length(single)) stratum/strata of $strata have a single PSU " *
            "($shown$more), so their variance cannot be estimated. Choose how " *
            "to handle them with `lonely_psu =` :adjust (conservative; " *
            "the usual choice), :average, :certainty or :remove. " *
            "These match R's options(survey.lonely.psu = ...)."))
    end

    SurveyDesign(data, h, p, psu_stratum, w, H, length(pkeys), lonely_psu)
end

"""
    nsingleton(d)

Number of strata in the design that contain a single PSU.
"""
function nsingleton(d::SurveyDesign)
    cnt = zeros(Int, d.nstrata)
    for s in d.psu_stratum
        cnt[s] += 1
    end
    return count(==(1), cnt)
end

nobs(d::SurveyDesign) = nrow(d.data)

"""
    degf(d)

Design degrees of freedom: number of PSUs minus number of strata.
For pooled NHANES 2015-2018 this is 60 - 30 = 30.

Also available as `dof(d)`, the StatsAPI spelling.
"""
degf(d::SurveyDesign) = d.npsu - d.nstrata

dof(d::SurveyDesign) = degf(d)

"""
    degf(d, mask)

Design df restricted to a subpopulation: PSUs contributing at least one row
under `mask`, minus strata doing likewise.

This matters when a subgroup is small enough that some stratum contributes
only one PSU -- the df drops and confidence intervals widen. It is *not* the
same as rebuilding the design from filtered data: the variance calculation
still counts every PSU in each stratum (see `vcov_influence`); only the
reference distribution changes.

Mirrors R's `degf.survey.design2`, which counts units with nonzero sampling
weight. Note the asymmetry this implies, and which R also has: an explicit
subset reduces the df, but rows dropped for missingness inside a model fit
do not, because they never leave the design.
"""
function degf(d::SurveyDesign, mask::AbstractVector)
    length(mask) == nobs(d) || throw(DimensionMismatch(
        "mask has length $(length(mask)), design has $(nobs(d))"))
    psus = Set{Int}(); strata = Set{Int}()
    @inbounds for i in eachindex(mask)
        if coalesce(mask[i], false)
            push!(psus, d.psu[i]); push!(strata, d.strata[i])
        end
    end
    return length(psus) - length(strata)
end

function Base.show(io::IO, d::SurveyDesign)
    println(io, "SurveyDesign")
    println(io, "  observations: ", nobs(d))
    println(io, "  strata:       ", d.nstrata)
    println(io, "  PSUs:         ", d.npsu)
    println(io, "  df:           ", degf(d))
    print(io,   "  sum(weights): ", sum(d.weights))
    isempty(d.adjustments) ||
        print(io, "\n  weights adjusted by: ", join(_adjname.(d.adjustments), ", "))
    k = nsingleton(d)
    k > 0 && print(io, "\n  single-PSU strata: ", k, " (lonely_psu = :", d.lonely_psu, ")")
end

"""
    _levels(v)

Levels of a grouping or factor column, in the order that decides the reference
category and the output order: the column's declared order when it has one (a
`CategoricalArray`, via `DataAPI.levels`), otherwise sorted, as R sorts the
levels of a character vector. Levels declared but absent from the data are
dropped, so an unused level never becomes an all-zero dummy column.
"""
function _levels(v)
    present = unique(skipmissing(v))
    return [l for l in DataAPI.levels(v) if any(isequal(l), present)]
end
