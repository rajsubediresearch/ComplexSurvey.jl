# =====================================================================
# The survey design object
# =====================================================================

"""
    SurveyDesign(data; strata, psu, weights)

A stratified, single-stage, with-replacement survey design.

PSU identifiers are automatically nested within strata, so the recycled
`SDMVPSU` codes (1, 2) that NHANES uses are handled correctly without a
`nest = TRUE` flag.

# Example
```julia
des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
```
"""
struct SurveyDesign
    data::DataFrame
    strata::Vector{Int}       # 1-based stratum index, per row
    psu::Vector{Int}          # 1-based PSU index, unique across strata
    psu_stratum::Vector{Int}  # stratum index, per PSU
    weights::Vector{Float64}
    nstrata::Int
    npsu::Int
end

function SurveyDesign(data::DataFrame; strata::Symbol, psu::Symbol, weights::Symbol)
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

    SurveyDesign(data, h, p, psu_stratum, w, length(hkeys), length(pkeys))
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

function Base.show(io::IO, d::SurveyDesign)
    println(io, "SurveyDesign")
    println(io, "  observations: ", nobs(d))
    println(io, "  strata:       ", d.nstrata)
    println(io, "  PSUs:         ", d.npsu)
    println(io, "  df:           ", degf(d))
    print(io,   "  sum(weights): ", sum(d.weights))
end
