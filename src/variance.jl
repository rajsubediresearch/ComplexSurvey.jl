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

Returns `(V, lonely)` where `lonely` is the number of strata with fewer
than two PSUs; those contribute nothing and the caller should warn.
"""
function vcov_influence(d::SurveyDesign, U::AbstractMatrix)
    n, p = size(U)
    n == nobs(d) || throw(DimensionMismatch(
        "influence matrix has $n rows, design has $(nobs(d))"))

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

    V = zeros(Float64, p, p)
    lonely = 0
    for hh in 1:d.nstrata
        idx = members[hh]
        nh = length(idx)
        if nh < 2
            lonely += 1
            continue
        end
        Z = @view z[idx, :]
        Zc = Z .- mean(Z, dims = 1)
        V .+= (nh / (nh - 1)) .* (Zc' * Zc)
    end
    return V, lonely
end
