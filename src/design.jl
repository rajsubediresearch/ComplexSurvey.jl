# =====================================================================
# The survey design object
# =====================================================================

"""
    AbstractSurveyDesign

Supertype of [`SurveyDesign`](@ref) (strata, PSUs, Taylor linearization),
[`ReplicateDesign`](@ref) (replicate weights) and [`TwoPhaseDesign`](@ref)
(two-phase sampling). Every estimator accepts any of them.
"""
abstract type AbstractSurveyDesign end

"""
    SurveyDesign(data; weights, strata = nothing, psu = nothing, fpc = nothing,
                 lonely_psu = :fail)

A stratified, clustered survey design, analysed by Taylor linearization.

- `weights`: the sampling weight column. May be left out when `fpc` gives the
  population sizes at every stage, in which case the weights are
  `population / sample` multiplied over stages. For a multistage design it can
  also be a vector of columns, one weight per stage, which are multiplied.
- `strata`: the stratum column, or `nothing` for an unstratified design. For
  multistage designs, a vector gives the strata at each stage.
- `psu`: the cluster column, or `nothing` when individuals were sampled
  directly. A vector such as `[:district, :school]` gives the units sampled at
  each stage, first stage first.
- `fpc`: finite population corrections. Leave it out for with-replacement
  sampling, or when the sampled fraction is tiny -- the usual treatment of
  NHANES, DHS and BRFSS. Otherwise a column (or one per stage) holding either
  the number of units in the population of each stratum or the fraction
  sampled.

```julia
# NHANES: stratified, clustered, no finite population correction
SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)

# weights only
SurveyDesign(df; weights = :wt)

# two-stage sample: districts, then schools within districts
SurveyDesign(df; psu = [:dnum, :snum], fpc = [:n_districts, :n_schools])
```

Later stages add to the variance only through `fpc`: without a first-stage
correction the first-stage units carry all of it, so `psu = [:a, :b]` with no
`fpc` gives the same answers as `psu = :a`. R does the same.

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
unaffected by this setting. A stratum whose population is a single unit,
according to `fpc`, was sampled completely and is never lonely.

As in R with its default `survey.adjust.domain.lonely = FALSE`, a stratum
that has several PSUs but only one inside a domain is *not* treated as
lonely: the out-of-domain PSUs contribute zeros, which is the standard
domain estimator.

PSU identifiers are automatically nested within strata, so the recycled
`SDMVPSU` codes (1, 2) that NHANES uses are handled correctly without a
`nest = TRUE` flag. Later-stage units are nested within earlier ones.
"""
struct SurveyDesign <: AbstractSurveyDesign
    data::DataFrame
    strata::Vector{Int}       # 1-based first-stage stratum index, per row
    psu::Vector{Int}          # 1-based PSU index, unique across strata
    psu_stratum::Vector{Int}  # stratum index, per PSU
    weights::Vector{Float64}
    nstrata::Int
    npsu::Int
    lonely_psu::Symbol        # :fail, :certainty, :remove, :adjust or :average
    # variance adjustments from postStratify / rake / calibrate, applied in
    # order to the influence matrix before it is collapsed to PSU totals
    adjustments::Vector{Any}
    # finite population corrections and later sampling stages; `nothing` for
    # the with-replacement, ultimate-cluster design
    stages::Any
end

# One column per sampling stage, one row per observation
struct _Stages
    ids::Matrix{Int}           # sampling unit, nested, unique across parents
    strata::Matrix{Int}        # stratum, nested within the previous stage's unit
    sampsize::Matrix{Float64}  # units sampled in the stratum
    popsize::Matrix{Float64}   # units in the population; Inf = with replacement
    # sampling weight contributed by each stage, or `nothing` when only the
    # overall weight of a multistage design is known
    stageweights::Union{Nothing,Matrix{Float64}}
    idvars::Vector{Symbol}
    stratavars::Vector{Symbol}
end

const LONELY_PSU_OPTIONS = (:fail, :certainty, :remove, :adjust, :average)

# the same design with new weights and one more variance adjustment
_reweight(d::SurveyDesign, w, adj) =
    SurveyDesign(d.data, d.strata, d.psu, d.psu_stratum, w, d.nstrata, d.npsu,
                 d.lonely_psu, Any[d.adjustments; adj], d.stages)

# 1-based group index in order of first appearance
function _groupindex(keys_)
    seen = Dict{Any,Int}()
    return Int[get!(seen, k, length(seen) + 1) for k in keys_]
end

_columns(::Nothing) = Symbol[]
_columns(s::Symbol) = [s]
_columns(s) = collect(Symbol, s)

# number of distinct units in each row's stratum
function _unitcounts(ids::AbstractVector{Int}, strata::AbstractVector{Int})
    cnt = zeros(Int, maximum(strata))
    seen = falses(maximum(ids))
    for i in eachindex(ids)
        seen[ids[i]] && continue
        seen[ids[i]] = true
        cnt[strata[i]] += 1
    end
    return Float64[cnt[h] for h in strata]
end

# population size per row and stage from the fpc columns
function _popsizes(data, fpcvars, samp, strs)
    N, S = size(samp)
    F = reduce(hcat, [Float64.(data[!, v]) for v in fpcvars]; init = zeros(N, 0))
    any(x -> isnan(x) || x < 0, F) && error("negative or NaN values in fpc")
    counts = any(>(1), F)
    counts && any(<(1), F) &&
        error("fpc must be all population sizes (>= 1) or all sampling " *
              "fractions (<= 1), not a mixture")
    pop = fill(Inf, N, S)
    for s in axes(F, 2)
        pop[:, s] = counts ? F[:, s] : samp[:, s] ./ F[:, s]
        first_ = Dict{Int,Float64}()
        for i in 1:N
            isapprox(get!(first_, strs[i, s], pop[i, s]), pop[i, s]; rtol = 1e-8) ||
                pop[i, s] == first_[strs[i, s]] ||
                error("fpc column $(fpcvars[s]) varies within a stage-$s stratum")
            pop[i, s] >= samp[i, s] * (1 - 1e-8) ||
                error("fpc column $(fpcvars[s]) implies more units sampled " *
                      "($(Int(samp[i, s]))) than exist ($(pop[i, s])) at row $i")
        end
    end
    return pop
end

function SurveyDesign(data::DataFrame; weights = nothing, strata = nothing,
                      psu = nothing, fpc = nothing, lonely_psu::Symbol = :fail)
    lonely_psu in LONELY_PSU_OPTIONS || throw(ArgumentError(
        "lonely_psu = :$lonely_psu; must be one of " *
        join(string.(":", LONELY_PSU_OPTIONS), ", ")))
    idv, stv, wtv, fpv = _columns(psu), _columns(strata), _columns(weights), _columns(fpc)
    N = nrow(data)
    N > 0 || error("the data have no rows")
    S = max(length(idv), 1)                       # number of sampling stages
    length(stv) <= S || error("$(length(stv)) strata columns for $S sampling stage(s)")
    length(fpv) <= S || error("$(length(fpv)) fpc columns for $S sampling stage(s)")
    length(wtv) in (0, 1, S) ||
        error("weights must be one column, or one per sampling stage ($S)")
    isempty(wtv) && isempty(fpv) &&
        throw(ArgumentError("give `weights`, or `fpc` from which to compute them"))
    for (role, vars) in (("strata", stv), ("psu", idv), ("weights", wtv), ("fpc", fpv)), v in vars
        any(ismissing, data[!, v]) && error("missing values in $role column $v")
    end

    ids = zeros(Int, N, S); strs = zeros(Int, N, S); samp = zeros(N, S)
    for s in 1:S
        parent = s == 1 ? ones(Int, N) : ids[:, s-1]
        if s <= length(stv)
            col = data[!, stv[s]]
            strs[:, s] = _groupindex((parent[i], col[i]) for i in 1:N)
        else
            strs[:, s] = _groupindex(parent)
        end
        if isempty(idv)
            ids[:, s] = 1:N
        else
            col = data[!, idv[s]]
            ids[:, s] = _groupindex((strs[i, s], col[i]) for i in 1:N)
        end
        samp[:, s] = _unitcounts(ids[:, s], strs[:, s])
    end
    pop = isempty(fpv) ? nothing : _popsizes(data, fpv, samp, strs)

    # weights
    stagew = nothing
    if isempty(wtv)
        any(isinf, pop) && error("weights cannot be computed from fpc: it is missing " *
                                 "or zero at some stage. Give `weights`.")
        stagew = pop ./ samp
        w = vec(prod(stagew, dims = 2))
    else
        W = reduce(hcat, [Float64.(collect(data[!, v])) for v in wtv]; init = zeros(N, 0))
        any(<(0), W) && error("negative weights in $(join(wtv, ", "))")
        w = vec(prod(W, dims = 2))
        length(wtv) == S && (stagew = W)
    end

    h = strs[:, 1]; p = ids[:, 1]
    H = maximum(h); npsu = maximum(p)
    psu_stratum = zeros(Int, npsu)
    for r in eachindex(h)
        psu_stratum[p[r]] = h[r]
    end

    if lonely_psu === :fail
        lonely(s) = findall(i -> samp[i, s] < 2 && (pop === nothing || pop[i, s] > 1), 1:N)
        single = lonely(1)
        if !isempty(single)
            isempty(stv) && throw(ArgumentError(
                "the design has a single PSU, so no variance can be estimated"))
            labels = unique(data[single, stv[1]])
            shown = join(string.(labels[1:min(end, 5)]), ", ")
            more = length(labels) > 5 ? ", ..." : ""
            throw(ArgumentError(
                "$(length(labels)) stratum/strata of $(stv[1]) have a single PSU " *
                "($shown$more), so their variance cannot be estimated. " *
                "Choose how to handle them with `lonely_psu =` :adjust (conservative; " *
                "the usual choice), :average, :certainty or :remove. " *
                "These match R's options(survey.lonely.psu = ...)."))
        end
        for s in 2:S
            pop === nothing && break
            any(isinf, @view pop[:, s-1]) && break     # no later-stage variance
            isempty(lonely(s)) || throw(ArgumentError(
                "some stage-$s strata have a single sampled unit out of several in " *
                "the population, so their variance cannot be estimated. Choose how " *
                "to handle them with `lonely_psu =`."))
        end
    end

    stages = pop === nothing ? nothing : _Stages(ids, strs, samp, pop, stagew, idv, stv)
    SurveyDesign(data, h, p, psu_stratum, w, H, npsu, lonely_psu, Any[], stages)
end

"""
    nsingleton(d)

Number of strata in the design that contain a single PSU. Strata whose whole
population is one PSU, according to `fpc`, do not count.
"""
function nsingleton(d::SurveyDesign)
    if d.stages !== nothing
        st = d.stages
        return length(unique(d.strata[i] for i in eachindex(d.strata)
                             if st.sampsize[i, 1] < 2 && st.popsize[i, 1] > 1))
    end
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
    if d.stages !== nothing
        S = size(d.stages.ids, 2)
        println(io, "  sampling:     ", S == 1 ? "one stage" : "$S stages",
                ", finite population correction")
    end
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
