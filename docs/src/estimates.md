# Estimates

```julia
svymean(des, :bmi)                                    # numeric: one estimate
svymean(des, :race_eth)                               # categorical: one per level
svytotal(des, :htn)
svyratio(des, :sodium, :kcal)
svyquantile(des, :bmi, [0.25, 0.5, 0.75])
```

## Subgroups

```julia
svymean(des, :htn; domain = df.sex .== "Female")
svyby(des, :htn, [:sex, :age_grp])
```

## Proportions

`confint(svymean(...))` is the ordinary symmetric interval. For rare or common
outcomes, or small subgroups, use [`svyciprop`](@ref):

```julia
svyciprop(des, :htn; method = :beta, domain = df.age .>= 80)
```

## Differences between groups

Groups share PSUs, so their estimates are correlated. Ask for the covariance
and form the contrast:

```julia
by = svyby(des, :htn, :sex; covmat = true)
svycontrast(by, ["Male" => 1, "Female" => -1])
```

## Tests

```julia
svychisq(des, :htn, :education)                       # Rao-Scott
svyttest(des, :bmi, :sex)
```

## Any other statistic

With replicate weights, [`withreplicates`](@ref) gives a standard error for
anything you can compute from a weight vector and the data:

```julia
rep = as_replicate(des)
withreplicates(rep) do w, d
    ok = .!ismissing.(d.bmi)
    x, v = d.bmi[ok], w[ok]
    m = sum(v .* x) / sum(v)
    sqrt(sum(v .* (x .- m) .^ 2) / sum(v)) / m        # coefficient of variation
end
```
