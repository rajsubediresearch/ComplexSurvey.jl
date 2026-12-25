# Models

Terms are a vector of column names. An interaction is a tuple, and main effects
are listed explicitly: `[:a, :b, (:a, :b)]` is R's `a * b`. Set reference levels
with `refs`.

## Regression

```julia
m = svyglm(des, :htn, [:age, :sex, :race_eth]; refs = Dict(:sex => "Male"))
coeftable(m)                                          # odds ratios
waldtest(m, :race_eth)                                # joint test of a factor
```

| Quantity | Call |
|:--|:--|
| Odds ratio | `family = Binomial()` |
| Prevalence or risk ratio | `family = Binomial(:log)`, or `Poisson()` if it will not converge |
| Prevalence or risk difference | `family = Binomial(:identity)` |
| Rate ratio | `family = Poisson(), offset = :log_person_time` |
| Difference in means | `family = Gaussian()` |

## Predictions and adjusted means

```julia
predict(m, DataFrame(age = [40, 60], sex = "Male", race_eth = "Mexican American"))
svypredmeans(des, :htn, [:age, :sex], :race_eth)      # adjusted prevalence by group
```

## Survival

```julia
svycoxph(des, :time, :event, [:age, :sex])
svycoxph(des, :time, :event, [:age, :smoking]; strata = :sex)

# age as the time scale: people enter at their age at baseline
svycoxph(des, :age_out, :event, [:sex, :smoking]; entry = :age_in)

svykm(des, :time, :event; se = true)
```

## Ordinal outcomes

```julia
svyolr(des, :education, [:age, :sex])                 # proportional odds
```
