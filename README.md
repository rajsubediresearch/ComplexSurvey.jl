# ComplexSurvey.jl

Design-based inference for complex survey samples in Julia, using **Taylor-series
linearization** (influence functions) rather than replicate weights.

Built for the NHANES / BRFSS / NHIS class of design: stratified, single-stage,
with-replacement, few PSUs per stratum, no finite population correction.

Every estimator is validated coefficient-by-coefficient against R's
[`survey`](https://cran.r-project.org/package=survey) package on pooled
NHANES 2015–2018 (30 strata, 60 PSUs, 30 design df, n = 10,739).

## Why this and not Survey.jl

[Survey.jl](https://github.com/xKDR/Survey.jl) computes standard errors from
bootstrap or jackknife replicate weights. That is a legitimate approach, but it
does not reproduce the linearized standard errors that CDC's analytic guidelines
assume and that published NHANES estimates use. If you need numbers that match
R's `survey` — for a manuscript, or to check an existing analysis — you need
linearization. That is what this package does.

The trade-off runs the other way too: replicate methods handle estimators with no
closed-form influence function, which this package cannot. Pick accordingly.

## Install

```julia
] add https://github.com/rajsubediresearch/ComplexSurvey.jl
```

## Usage

```julia
using ComplexSurvey, DataFrames

df.WTMEC4YR = df.WTMEC2YR ./ 2          # 4-year pooled MEC weight
des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)

degf(des)                                # 30

# prevalence with a design-based CI and design effect
svymean(des, :htn)
# svymean(htn)
#   estimate: 0.508086   SE: 0.00898   95% CI: (0.489728, 0.526444)
#   df: 30   n: 10739   deff: 3.4653

# subpopulations: influence contributions are zeroed outside the domain,
# rows are never dropped, so the design df does not shrink
svymean(des, :htn; domain = df.sex .== "Female")
svyby(des, :htn, :race_eth)

# survey-weighted logistic regression
m = svyglm(des, :htn, [:sodium_1000, :age, :sex, :race_eth, :education, :pir];
           refs = Dict(:sex => "Male", :race_eth => "Mexican American",
                       :education => "< High school"))
coeftable(m)                             # OR, 95% CI, SE, t, p

# joint test of a multi-level factor -- what you want instead of squinting
# at four separate dummy p-values
waldtest(m, :race_eth)

# tables and two-group means
svychisq(des, :htn, :education)          # Rao-Scott second-order F (R's default)
svyttest(des, :age, :htn)
```

## What's implemented

| | |
|---|---|
| `SurveyDesign` | stratified, single-stage, auto-nested PSUs |
| `svymean`, `svytotal`, `svyprop` | with `domain =` subpopulation estimation |
| `svyby` | estimates across levels of a grouping variable |
| `svyglm` | Binomial (logit), Poisson (log), Gaussian (identity) |
| `waldtest` | multi-df joint tests (`regTermTest` analogue) |
| `svychisq` | Rao-Scott `:F` and `:Chisq`, plus `:Wald` |
| `svyttest` | design-based two-group mean comparison |
| `deff`, `degf` | design effect, design degrees of freedom |

Coefficient names follow R's convention (`sexFemale`, `race_ethNon-Hispanic Black`)
so output can be diffed against `survey` line by line.

## Not implemented

Two-phase and multiphase designs, calibration / raking / post-stratification,
PPS sampling without replacement, replicate-weight designs, survey-weighted Cox
and Kaplan-Meier, ordinal regression, quantiles, small-area estimation,
dual-frame designs. Use R's `survey` (or call it through `RCall.jl`) for any of
these.

Multistage designs are out of scope by construction: NHANES public-use files are
single-stage, and the second stage contributes nothing to the variance under
with-replacement sampling.

## Three conventions worth knowing

These are the things that silently produce wrong numbers if you get them wrong,
and all three are exercised by the test suite.

**Domain estimation zeroes, it does not subset.** Influence contributions outside
the domain are set to zero while the full stratum/PSU structure is retained. All
PSUs in a stratum count toward `n_h`, including ones contributing nothing.
Dropping rows instead gives plausible-looking standard errors that are too small.

**Model residual df is `degf(design) + 1 - ncoef`**, not `n - p` and not the
design df ([`survey/R/survey.R:1176`](https://github.com/cran/survey/blob/master/R/survey.R)).
An 11-coefficient model on a 30-df design has **20** residual df. With 10,000
observations, using `n - p` gives essentially z-based intervals and turns every
borderline result significant.

**`svychisq(statistic = :Chisq)` reports the uncorrected Pearson X².** R applies
the Rao-Scott correction only inside the p-value, not to the reported statistic
(`surveychisq.R:122`). Reproduced deliberately so output matches.

## Validation

`] test` runs 233 assertions against R `survey` 4.5 reference values:

- design structure, weighted prevalence, design effect, effective sample size
- weighted means and SEs for four continuous variables
- all four sequential logistic models — every OR, CI bound, and p-value
- 15 `svychisq` reference values across five tables and three statistic variants
- four `svyttest` comparisons with confidence bounds

The R fixtures come from a full NHANES analysis pipeline (design → Table 1 → DAG
→ regression → subgroup → trends).

## License

MIT.
