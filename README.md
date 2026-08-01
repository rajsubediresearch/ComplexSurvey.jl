# ComplexSurvey.jl

[![CI](https://github.com/rajsubediresearch/ComplexSurvey.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rajsubediresearch/ComplexSurvey.jl/actions/workflows/CI.yml)

Design-based inference for complex survey samples in Julia, using **Taylor-series
linearization** (influence functions) rather than replicate weights.

Built for the NHANES / BRFSS / NHIS class of design: stratified, single-stage,
with-replacement, few PSUs per stratum, no finite population correction.

Every estimator is validated coefficient-by-coefficient against R's
[`survey`](https://cran.r-project.org/package=survey) package on pooled
NHANES 2015–2018 (30 strata, 60 PSUs, 30 design df, n = 10,739).

Tested on Julia 1.9, LTS, and current, across Linux, Windows, and macOS.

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

# subpopulations: influence contributions are zeroed outside the domain and
# rows are never dropped, so every PSU still enters the variance sum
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

# effect modification: main effects are listed explicitly, the interaction
# is a tuple. `[a, b, (a, b)]` is R's `a * b`.
mi = svyglm(des, :htn, [:sodium_1000, :sex, (:sodium_1000, :sex), :age];
            refs = Dict(:sex => "Male"))
waldtest(mi, (:sodium_1000, :sex))       # joint test across all levels

# a model within one subgroup -- the design is not rebuilt
svyglm(des, :htn, [:sodium_1000, :age]; subset = df.sex .== "Female")
```

## What's implemented

| | |
|---|---|
| `SurveyDesign` | stratified, single-stage, auto-nested PSUs |
| `svymean`, `svytotal`, `svyprop` | with `domain =` subpopulation estimation |
| `svyby` | estimates across levels of a grouping variable |
| `svyglm` | Binomial (logit), Poisson (log), Gaussian (identity), interaction terms, `subset =` for stratified models |
| `waldtest` | multi-df joint tests (`regTermTest` analogue), including joint tests of interactions |
| `svychisq` | Rao-Scott `:F` and `:Chisq`, plus `:Wald` |
| `svyttest` | design-based two-group mean comparison |
| `deff`, `degf` | design effect, design df; `degf(des, mask)` for a subpopulation |

Coefficient names follow R's convention (`sexFemale`, `race_ethNon-Hispanic Black`)
so output can be diffed against `survey` line by line.

## Not implemented

Two-phase and multiphase designs, calibration / raking / post-stratification,
PPS sampling without replacement, replicate-weight designs, survey-weighted Cox
and Kaplan-Meier, ordinal regression, small-area estimation, dual-frame designs.
Use R's `survey` (or call it through `RCall.jl`) for any of these.

Multistage designs are out of scope by construction: NHANES public-use files are
single-stage, and the second stage contributes nothing to the variance under
with-replacement sampling.

## Four conventions worth knowing

These are the things that silently produce wrong numbers if you get them wrong,
and all four are exercised by the test suite.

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

**Degrees of freedom are subset-aware, but not missingness-aware.** An explicit
`subset =` (or `domain =`) can leave a stratum with only one contributing PSU,
which lowers the df and widens intervals -- in the NHANES 80+ subgroup, 58 PSUs
instead of 60, so 28 df rather than 30. Rows dropped for *missingness* do not
lower it, because they never leave the design. This asymmetry is R's
(`degf.survey.design2` counts units with nonzero weight), and reproducing it is
what makes stratified output match. Note this affects only the reference
distribution: every PSU still enters the variance sum.

## Validation

`] test` runs 307 assertions against R `survey` 4.5 reference values:

- design structure, weighted prevalence, design effect, effective sample size
- weighted means and SEs for four continuous variables
- all four sequential logistic models — every OR, CI bound, and p-value
- 15 `svychisq` reference values across five tables and three statistic variants
- four `svyttest` comparisons with confidence bounds
- five interaction coefficients and six stratified subgroup models, including
  the reduced-df case

Beyond the unit tests, a complete NHANES analysis was ported script by script
and checked against its R output: weighted Table 1, four sequential regression
models, subgroup and interaction analysis, and cross-cycle trends. Every cell
matched. That exercise is also what surfaced the subset-aware df bug above —
the unit tests alone had not.

## Known gaps

Two things a user is likely to reach for and not find, listed here rather than
discovered the hard way:

- **`svymean` does not take a categorical variable.** R's `svymean(~factor(x))`
  returns one row per level; here you need a 0/1 column per level and a
  `domain =` call. Workable, but verbose for building a Table 1.
- **No `svyquantile`.** Weighted medians and IQRs are not available. Woodruff
  intervals are the missing piece.

## License

MIT.
