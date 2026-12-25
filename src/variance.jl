# =====================================================================
# The variance engine.
#
# Everything else in this package reduces to producing an influence
# matrix and handing it to `vcov_influence`. If this file is right, the
# rest follows; if it is wrong, everything is wrong. Change with care.
# =====================================================================

"""
    vcov_influence(d, U)

Design-based covariance matrix from an `n x p` matrix of per-observation
influence contributions.

    V = sum_h  n_h/(n_h - 1) * sum_i (z_hi - zbar_h)(z_hi - zbar_h)'

where `z_hi` is the sum of influence contributions within PSU `i` of
stratum `h`.

Note that `n_h` counts *all* PSUs in the stratum, including any whose
contributions are entirely zero because they fall outside a domain or
were dropped for missingness. That is exactly what makes subpopulation
variances correct, and it is the most common thing to get wrong when
reimplementing this.

Strata with a single PSU are handled according to `d.lonely_psu`,
following R's `survey.lonely.psu` (as implemented in survey's C++
variance code, the default path in survey >= 4.2):

- `:certainty`, `:remove` -- the stratum contributes nothing. (R treats the
  two identically for variance.)
- `:adjust` -- the lonely PSU total is centred on the grand mean of PSU
  totals across *all* strata, `sum(z) / npsu`, with no `n/(n-1)` factor.
  For a mean or a regression the influence sums to zero, so this is just
  `z^2`; for a total it is not.
- `:average` -- the variance from the non-singleton strata is scaled up by
  `H / (H - n_singleton)`.

`:fail` never reaches here: the design constructor refuses it when a
singleton stratum exists.

With finite population corrections the first stage is multiplied by
`1 - n_h/N_h`, and each sampled PSU adds the variance of its own subsample
times `n_h/N_h`, recursively over stages -- R's `multistage`.
"""
function vcov_influence(d::SurveyDesign, U::AbstractMatrix)
    n, p = size(U)
    n == nobs(d) || throw(DimensionMismatch(
        "influence matrix has $n rows, design has $(nobs(d))"))
    if !isempty(d.adjustments)
        U = Matrix{Float64}(U)
        for adj in d.adjustments
            adj isa _ClusterCalAdj || _adjust!(U, adj)
        end
    end
    if d.stages !== nothing
        cals = Any[a for a in d.adjustments if a isa _ClusterCalAdj]
        x = isempty(cals) ? U : copy(U)       # within-cluster residuals overwrite x
        V = _multistage(x, collect(1:n), d.stages, 1, d.lonely_psu, cals)
        return (V .+ V') ./ 2
    end

    # collapse influence contributions to PSU totals
    z = zeros(Float64, d.npsu, p)
    @inbounds for r in 1:n
        i = d.psu[r]
        for c in 1:p
            z[i, c] += U[r, c]
        end
    end

    # group PSUs by stratum
    members = [Int[] for _ in 1:d.nstrata]
    for i in 1:d.npsu
        push!(members[d.psu_stratum[i]], i)
    end

    method = d.lonely_psu
    grand = method === :adjust ? vec(sum(z, dims = 1)) ./ d.npsu : nothing

    V = zeros(Float64, p, p)
    nsingle = 0
    for hh in 1:d.nstrata
        idx = members[hh]
        nh = length(idx)
        if nh < 2
            nsingle += 1
            if method === :adjust
                zc = vec(z[idx[1], :]) .- grand
                V .+= zc * zc'
            elseif method === :fail
                # unreachable through the public constructor; kept as a guard
                error("stratum $hh has a single PSU and lonely_psu = :fail")
            end
            continue
        end
        Z = @view z[idx, :]
        Zc = Z .- mean(Z, dims = 1)
        V .+= (nh / (nh - 1)) .* (Zc' * Zc)
    end

    if method === :average && nsingle > 0
        nok = d.nstrata - nsingle
        V .*= nok > 0 ? d.nstrata / nok : NaN
    end
    return V
end

# ---------------------------------------------------------------------
# Finite population corrections and multistage sampling
# ---------------------------------------------------------------------

# rows grouped by an index, groups in order of first appearance
function _grouprows(index::AbstractVector{Int}, rows::Vector{Int})
    pos = Dict{Int,Int}()
    groups = Vector{Int}[]
    for r in rows
        k = get!(pos, index[r], length(groups) + 1)
        k > length(groups) && push!(groups, Int[])
        push!(groups[k], r)
    end
    return groups
end

# totals of x within each group, one row per group
function _grouptotals(x::AbstractMatrix, groups::Vector{Vector{Int}})
    z = zeros(length(groups), size(x, 2))
    @inbounds for (k, g) in enumerate(groups), c in axes(x, 2), r in g
        z[k, c] += x[r, c]
    end
    return z
end

# variance contributed by one sampling stage, over the rows given
function _onestage(x, rows, st::_Stages, s::Int, lonely::Symbol)
    p = size(x, 2)
    V = zeros(p, p)
    ids = view(st.ids, :, s)
    strata = _grouprows(view(st.strata, :, s), rows)
    nh(g) = st.sampsize[g[1], s]
    grand = lonely === :adjust ?
        vec(sum(view(x, rows, :), dims = 1)) ./ sum(nh, strata) : zeros(p)
    nsingle = 0
    for g in strata
        n = nh(g); N = st.popsize[g[1], s]
        f = isinf(N) ? 0.0 : min(n / N, 1.0)
        if n < 2
            N <= 1 && continue                 # the whole population: no variance
            nsingle += 1
            if lonely === :adjust
                zc = vec(sum(view(x, g, :), dims = 1)) .- grand
                V .+= (1 - f) .* (zc * zc')
            elseif lonely === :fail
                error("a stage-$s stratum has a single sampled unit and lonely_psu = :fail")
            end
            continue
        end
        z = _grouptotals(x, _grouprows(ids, g))
        zc = z .- sum(z, dims = 1) ./ n
        V .+= ((1 - f) * n / (n - 1)) .* (zc' * zc)
    end
    if lonely === :average && nsingle > 0
        nok = length(strata) - nsingle
        V .*= nok > 0 ? length(strata) / nok : NaN
    end
    return V
end

function _multistage(x, rows, st::_Stages, s::Int, lonely::Symbol, cals)
    V = _onestage(x, rows, st, s, lonely)
    if s < size(st.ids, 2)
        for g in _grouprows(view(st.ids, :, s), rows)
            f = st.sampsize[g[1], s] / st.popsize[g[1], s]
            f == 0 && continue                 # with replacement: nothing below counts
            for c in cals
                c.stage == s && _clusterresid!(x, g, c)
            end
            V .+= f .* _multistage(x, g, st, s + 1, lonely, cals)
        end
    end
    return V
end
