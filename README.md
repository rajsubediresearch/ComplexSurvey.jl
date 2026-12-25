# ComplexSurvey.jl

[![CI](https://github.com/rajsubediresearch/ComplexSurvey.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rajsubediresearch/ComplexSurvey.jl/actions/workflows/CI.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21792820-blue)](https://doi.org/10.5281/zenodo.21792820)
[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajsubediresearch/ComplexSurvey.jl/blob/main/examples/ComplexSurvey_Colab.ipynb)

Design-based inference for complex survey samples in Julia, by **Taylor-series
linearization** (influence functions) or with **replicate weights**.

Built first for the NHANES / DHS / BRFSS / NHIS class of design — stratified,
clustered, with replacement — and extended to finite population corrections,
multistage sampling, files that ship replicate weights (ACS, MEPS), and
two-phase studies such as case-cohort designs.

Results are validated against R's
[`survey`](https://cran.r-project.org/package=survey) package, coefficient by
coefficient. The core estimators were checked on two surveys with deliberately
different design structures — pooled NHANES 2015–2018 (30 strata, 60 PSUs,
exactly 2 per stratum, 30 design df, n = 10,739) and the Nepal DHS 2022
individual recode (14 strata, 476 PSUs, 30–43 per stratum, 462 design df,
n = 14,845). Later features were checked on NHANES and on data suited to each;
[Validation](#validation) says which.

[Documentation](https://rajsubediresearch.github.io/ComplexSurvey.jl/dev/)

Tested on Julia 1.10 (LTS) and current, across Linux, Windows, and macOS.

## Why this and not Survey.jl

[Survey.jl](https://github.com/xKDR/Survey.jl) computes standard errors from
bootstrap or jackknife replicate weights. That is a legitimate approach, but it
does not reproduce the linearized standard errors that CDC's analytic guidelines
assume and that published NHANES estimates use. If you need numbers that match
R's `survey` — for a manuscript, or to check an existing analysis — you need
linearization, which is this package's default.

Replicate weights are supported too, for files that ship them and for
statistics with no closed-form influence function: `withreplicates` gives a
design-based standard error for any function of the weights and data.

## Install

```julia
] add ComplexSurvey
```

For analysis work, activate a project directory rather than installing
globally, and commit the resulting `Manifest.toml`:

```julia
] activate .
] add ComplexSurvey
```

The Manifest pins exact versions of every transitive dependency, so the same
analysis resolves to the same code years later. Julia has no global library in
the R sense — this is how reproducibility is done here.

## Try it without installing anything

The [Colab notebook](https://colab.research.google.com/github/rajsubediresearch/ComplexSurvey.jl/blob/main/examples/ComplexSurvey_Colab.ipynb)
(`examples/ComplexSurvey_Colab.ipynb`) runs the whole API on real NHANES data
in a browser — design, prevalence with the design effect, domain estimation,
regression, joint tests, chi-square and t-tests — and ends by checking its own
output against R `survey` reference values.

Switch the runtime to Julia first: `Runtime` → `Change runtime type` → **Julia**.

## Reading the data in

This package takes a `DataFrame` and knows nothing about file formats. NHANES
ships SAS transport files; [ReadStatTables.jl](https://github.com/junyuan-chen/ReadStatTables.jl)
reads them, including the XPORT V8 files CDC currently serves:

```julia
using ReadStatTables, DataFrames
demo = DataFrame(readstat("DEMO_J.xpt"))
```

Download them straight from CDC rather than through a helper that translates
coded values — a round trip through a translation layer can renumber every
categorical and silently destroy the codebook mapping:

```
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt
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

# a categorical: one row per level, with the full covariance matrix, so a
# later contrast between two levels has the off-diagonal terms it needs
svymean(des, :race_eth)
DataFrame(svymean(des, :education))

# design effects. `:replace` drops the finite-population correction, which is
# what you need when weights are normalized rather than population-scaled —
# DHS's v005/1e6 sums to n, so the default is undefined there.
deff(svymean(des, :htn))
deff(svymean(des, :htn); method = :replace)

# quantiles with Woodruff intervals
svyquantile(des, :age, [0.25, 0.5, 0.75])
svymedian(des, :bmi; domain = df.sex .== "Female")

# Cox proportional hazards, with design-based standard errors
mc = svycoxph(des, :time, :event, [:age, :sex, :race_eth];
              refs = Dict(:sex => "Male", :race_eth => "Mexican American"))
coeftable(mc)                            # coef, HR, CI, z, p
waldtest(mc, :race_eth)                  # joint test across all levels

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

# prevalence ratios instead of odds ratios, and predictions from any model
svyglm(des, :htn, [:sex, :education]; family = Binomial(:log))
mp = svyglm(des, :htn, [:age, :sex])
predict(mp, DataFrame(age = [40, 60], sex = ["Male", "Male"]))

# a confidence interval for a proportion that behaves near 0 and 1
svyciprop(des, :htn; method = :beta, domain = df.age .>= 80)

# the standard error of anything: build replicate weights, write the statistic
rep = as_replicate(des)
withreplicates((w, d) -> sum(w .* d.htn) / sum(w), rep)
```

## What's implemented

| | |
|---|---|
| `SurveyDesign` | strata and PSUs, both optional and auto-nested; `fpc =` for finite population corrections; several sampling stages; `lonely_psu =` for single-PSU strata (all five of R's options) |
| `ReplicateDesign` | replicate weights: BRR, Fay, JK1, JKn, bootstrap, ACS / successive difference, JK2, other — R's `svrepdesign`. Every estimator below works on it |
| `as_replicate` | replicate weights from a `SurveyDesign`: JK1, JKn, BRR, Fay, and two bootstraps |
| `withreplicates` | a design-based standard error for any statistic you write yourself |
| `postStratify`, `rake`, `calibrate` | weights adjusted to population totals — post-stratification, raking, and linear / raking / bounded-logit calibration — with the variance adjusted as R adjusts it; on replicate designs every replicate is re-weighted. `calibrate(...; stage = 1)` calibrates within sampled clusters |
| `svykm` | survey-weighted survival curves; with `se = true`, R's design-based standard errors (also on replicate designs, where R has none), `confint` and survival-time `quantile`s |
| `svyolr` | cumulative-link ordinal regression, R's parameterisation: logistic (proportional odds), probit, cloglog, loglog, cauchit |
| `TwoPhaseDesign` | two-phase designs — a cohort with a stratified random phase-2 subsample (case-cohort studies, validation substudies) — R's `twophase(method = "full")`; every estimator works on it, and `calibrate` adjusts phase 2 to phase-1 totals. Phase 1 can be a clustered, stratified, weighted survey |
| `svyciprop` | confidence intervals for proportions: logit, Korn–Graubard (`:beta`), Wilson, arcsine |
| `svymean`, `svytotal`, `svyprop` | with `domain =` subpopulation estimation |
| `svymean` on a categorical | one row per level plus their joint covariance |
| `svyquantile`, `svymedian` | Woodruff intervals, R's default quantile rule |
| `svyratio` | ratio of two totals (sodium per BMI unit, cases per person-year), with `domain =` |
| `svyby` | any estimator across groups of one or several variables, in R's row order; `covmat = true` gives the joint covariance between groups, which R's `svyby` leaves at zero for linearization designs |
| `svycontrast` | linear contrasts of any set of estimates with a covariance matrix: categorical means, `svyby`, model coefficients, predictive margins |
| `svypredmeans` | predictive margins (adjusted means/prevalences) by group after `svyglm`, Korn–Graubard as in R and SUDAAN |
| `svyglm` | Binomial (logit, log, identity, probit, cloglog), Poisson (log, identity), Gaussian (identity, log); interaction terms, `offset =`, `subset =` for stratified models |
| `predict` | fitted values from `svyglm` for new data, with standard errors and intervals |
| link functions | clamped exactly as R clamps them, so perfect separation degrades the way it does in R rather than crashing |
| `svycoxph` | Cox proportional hazards, Efron (default) and Breslow ties; `strata =` for stratified baseline hazards, `entry =` for delayed entry |
| `waldtest` | multi-df joint tests (`regTermTest` analogue), including joint tests of interactions and Cox terms |
| `svychisq` | Rao-Scott `:F` and `:Chisq`, plus `:Wald` |
| `svyttest` | design-based two-group mean comparison |
| `deff` | design effect, `:default` (R's) or `:replace` for normalized weights |
| `degf` | design df; `degf(des, mask)` for a subpopulation |

Coefficient names follow R's convention (`sexFemale`, `race_ethNon-Hispanic Black`)
so output can be diffed against `survey` line by line.

## Not implemented

PPS sampling without replacement; more than one sampling stage within phase 1
of a two-phase design, and R's `twophase` methods `"approx"` and `"simple"`;
trimmed or aggregated calibration, and bounded or raking calibration within
clusters; the multistage (`"mrbbootstrap"`) bootstrap; the likelihood interval
in `svyciprop`; small-area estimation; dual-frame designs. Use R's `survey`
(or call it through `RCall.jl`) for any of these.

## Eight conventions worth knowing

These are the things that silently produce wrong numbers if you get them wrong.
Most were a bug here before they were a paragraph. All eight are pinned by tests.

**Domain estimation zeroes, it does not subset.** Influence contributions outside
the domain are set to zero while the full stratum/PSU structure is retained. All
PSUs in a stratum count toward `n_h`, including ones contributing nothing.
Dropping rows instead gives plausible-looking standard errors that are too small.

**Model residual df is `degf(design) + 1 - ncoef`**, not `n - p` and not the
design df ([`survey/R/survey.R:1176`](https://github.com/cran/survey/blob/master/R/survey.R)).
A 12-coefficient model on a 30-df design has **19** residual df. With 10,000
observations, using `n - p` gives essentially z-based intervals and turns every
borderline result significant.

**`svychisq(statistic = :Chisq)` reports the uncorrected Pearson X².** R applies
the Rao-Scott correction only inside the p-value, not to the reported statistic
(`surveychisq.R:122`). Reproduced deliberately so output matches.

**The design effect carries a finite-population correction — on the SRS
reference, not on the design variance.** R builds the denominator as
`svyvar(x, design) * (N - n)/(N * n)`, which multiplies out to
`vbar/(n - 1) * (1 - n/N)` with `N` the sum of weights. On NHANES that last
factor is 0.99995 and moves `deff` from 3.46472 to 3.46488 — small enough that
it survived an entire test suite at three-decimal tolerances, and large enough
to matter whenever the sample is a real fraction of the population.

It also requires the weights to carry a population scale at all. Normalized
weights sum to the sample size — DHS's `v005/1e6` does — which collapses
`1 - n/N` to zero and leaves the default undefined. `deff(e)` returns `NaN` and
warns there; `deff(e; method = :replace)` drops the correction and is the right
choice, matching R's `deff = "replace"`. The guard uses a tolerance rather than
`N > n`, because a normalized sum lands fractionally above `n` about one run in
six purely from summation rounding, and on those runs the uncorrected `deff`
comes back near 1e16.

**Level order decides the reference category — declare it.** For a
`CategoricalArray` the declared level order is used, as R uses
`factor(x, levels = ...)`: the first level is the reference in `svyglm`, and
`svymean`, `svyby` and `svychisq` report levels in that order. A plain string
column has no declared order, so its levels are sorted, as R sorts a character
vector. That is harmless for sex or race and wrong for anything ordinal: a DHS
wealth quintile read from a CSV sorts to `middle, poorer, poorest, richer,
richest`, and `middle` silently becomes the reference. The model still fits
correctly — it is a reparameterisation — but every coefficient answers a
different question. Either make the column categorical,

```julia
using CategoricalArrays
df.wealth = categorical(df.wealth;
    levels = ["poorest", "poorer", "middle", "richer", "richest"], ordered = true)
```

or pass `refs = Dict(:wealth => "poorest")`, which overrides either order.
Declared levels with no observations are dropped rather than becoming an
all-zero column. Before 0.4 categorical columns were sorted like strings.

**Weights alone do not give correct Cox standard errors.** `svycoxph` fits the
weighted partial likelihood, then computes the variance from the weighted dfbeta
residuals through the design. Fitting `coxph` with survey weights and stopping
there gives the right point estimate and the wrong standard error — and how
wrong varies per coefficient. On NHANES linked mortality the model-based SE for
`age` is 0.0054 against a design-based 0.0083, while for `sex` the two agree to
two digits. `naive_vcov(m)` exposes the model-based version for exactly that
comparison; it is not for reporting.

**Degrees of freedom are subset-aware, but not missingness-aware.** An explicit
`subset =` (or `domain =`) can leave a stratum with only one contributing PSU,
which lowers the df and widens intervals -- in the NHANES 80+ subgroup, 59 PSUs
instead of 60, so 29 df rather than 30. Rows dropped for *missingness* do not
lower it, because they never leave the design. This asymmetry is R's
(`degf.survey.design2` counts units with nonzero weight), and reproducing it is
what makes stratified output match. Note this affects only the reference
distribution: every PSU still enters the variance sum.

**Single-PSU strata are an error until you say what to do with them.** A
stratum with one PSU has no within-stratum variance to estimate, and every
answer is an assumption. Following R, whose default is `survey.lonely.psu =
"fail"`, `SurveyDesign` refuses such a design and names the strata; pass
`lonely_psu =` to choose. `:adjust` centres the lonely PSU on the grand mean
and is the conservative usual choice; `:average` gives the stratum the mean
variance of the others; `:certainty` and `:remove` let it contribute nothing,
which understates the variance unless it really was a certainty selection.
Each is validated against R on an NHANES fixture with three strata cut to one
PSU — on `bmi` the SE moves from 0.182 (`:certainty`) to 0.192 (`:adjust`).
Versions before 0.4 silently did `:certainty`. Designs where every stratum has
two or more PSUs, NHANES and most DHS surveys among them, are unaffected.

```julia
des = SurveyDesign(df; strata = :stratum, psu = :psu, weights = :wt,
                   lonely_psu = :adjust)
```

## Validation

`] test` compares results with R `survey` 4.5 reference values. The core of the
suite comes from a complete NHANES analysis, at full printed precision:

- design structure, weighted prevalence, design effect, effective sample size
- weighted means and standard errors for four continuous variables
- five logistic models — every OR, CI bound, and p-value — including a
  listwise-deletion sensitivity fit
- six multi-df Wald tests
- 15 `svychisq` reference values across five tables and three statistic variants
- four `svyttest` comparisons with confidence bounds
- nine interaction coefficients with their joint tests, and six stratified
  subgroup models including the reduced-df and perfect-separation cases
- every level of nine categorical variables, checked against R's covariance
  matrix off-diagonals as well as its standard errors
- 23 quantile estimates with their Woodruff intervals, including the
  degenerate cases where top-coding collapses the interval to zero width
- four Cox models under both tie methods, against R's coefficients, its
  design-based standard errors, and its model-based ones — the last of these
  isolates the survival fit from the design variance layered on top

- both design-effect conventions, including the algebraic identity between
  them and the normalized-weight case where the default is undefined

CI covers Julia 1.10 (LTS) and current, on Linux, Windows, and macOS.

### A second design family

The unit tests all run on NHANES, which has exactly two PSUs in every stratum.
That is the easy case for a variance kernel and says nothing about whether it
generalises. So the whole comparison was repeated against the Nepal DHS 2022
individual recode — 476 PSUs across 14 strata, 30 to 43 per stratum, 462 design
df, and PPS cluster selection handled by the ultimate-cluster approximation DHS
itself recommends.

All 127 quantities agreed to 1e-6: design structure, means, per-level
categorical estimates with their covariance off-diagonals, quantiles, domain
estimates, logistic regression with a joint Wald test, Rao-Scott chi-square, and
the t-test. The scripts that do it are in `sandbox/`; the DHS file itself cannot
be redistributed, so you need your own from dhsprogram.com.

### Replicate weights

`ReplicateDesign` was checked against R's `svrepdesign` three ways. NHANES was
converted with `as.svrepdesign` to JKn (with and without MSE centring), JK1,
BRR, Fay (ρ = 0.3) and bootstrap weights, and every estimator compared on
each: means, totals, categorical means, ratios, domains, two-way `svyby` with
its covariance, medians, logistic and linear regression, the three chi-square
statistics, the t-test, predictive margins, and Cox models on the linked
mortality data. Then on two files that ship replicate weights: ACS PUMS 2023
(Wyoming, 80 successive-difference replicates, MSE centring) and MEPS 2023
merged with the HC-036BRR half-sample file (128 BRR replicates). Fixed random
3,000-person samples keep the test data small; the references are computed on
the same samples.

```julia
acs  = ReplicateDesign(pums; weights = :PWGTP, repweights = r"^PWGTP\d+$", type = :ACS)
meps = ReplicateDesign(fyc; weights = :PERWT23F,
                       repweights = 2 .* Matrix(fyc[:, r"^BRR\d+$"]),   # BRRk x 2 x weight
                       type = :BRR, combined_weights = false)
```

Two things matching R required: replicate regressions are refitted from the
full-sample estimate and stopped by `glm.fit`'s own deviance rule, which often
ends after one step — stopping later moves standard errors in the fourth digit
— and the variance is centred on the mean of the replicates unless `mse = true`,
R's default, except for ACS weights, where the Census formula centres on the
full-sample estimate.

### Survival curves, ordinal models, calibration

`svykm`, `svyolr`, `postStratify`, `rake` and `calibrate` were checked against R
on the NHANES fixtures, on both the Taylor design and its JKn replicate
version: every point of the survival curves and of their variances, the
pointwise intervals and survival quantiles, two ordinal models (education;
BMI category) and, after each of the five weighting methods, a mean, a
total, a subgroup mean, the race/ethnicity proportions and a logistic
regression. Two places needed care. R's `svyolr` fits by BFGS with a
finite-difference Hessian, accurate to four or five digits by default, so the
reference was computed with its optimiser tightened; this package uses
Newton's method with exact derivatives. And each of R's three weighting
methods corrects the variance differently — post-stratification removes
post-stratum means weighted by the old weights, raking applies ten rounds of
*unweighted* centring using each margin's weights from the final pass, and
calibration takes residuals from the calibration regression — so each is
reproduced separately rather than through one general formula.

### Two-phase designs and ordinal links

`TwoPhaseDesign` was checked on the survival package's National Wilms Tumor
Study cohort (`nwtco`, 4,028 children): R's own case-cohort example (all
relapses plus a random subcohort), a validation subsample with four strata
and sampling fractions from 15% to 100%, and the case-cohort sample after
linear and after raking calibration of phase 2 to phase-1 totals. Means,
totals, ratios, category proportions, logistic regression and the Cox model
all match R. R computes the two-phase variance from n × n joint-inclusion
matrices; with an independent phase 1 they reduce to a phase-1 term
Σ pᵢxᵢxᵢ′ and an ordinary stratified without-replacement phase-2 term, which
is what is computed here.

The `svyolr` links were checked on NHANES, Taylor and JKn. Two R quirks
surfaced. R's Taylor `svyolr(method = "cloglog")` uses `pgumbel` and so fits
the log-*log* link, while its replicate version passes `"cloglog"` to
`MASS::polr` and gets the complementary log-log; here the names mean what
`polr` means. And `polr` sets the outer cut-points to ±100 rather than ±∞,
which only the heavy-tailed cauchit notices — R's cauchit estimates are off
the true maximum by 1–3% (the log-likelihood at this package's estimates is
higher, and its gradient is zero there while R's is not). This package fits
the true model; `bound = 100` reproduces R's exactly.

### Designs, proportions, links and time scales (0.5)

The finite population corrections and multistage variances were checked on the
California school data that ship with `survey` (`apistrat`, `apiclus1`,
`apiclus2`) and on the two-stage `mu284` sample from Särndal, Swensson and
Wretman: designs with and without strata, clusters and corrections, three
treatments of a lonely stratum, and calibration both to population totals and
within sampled districts. `svyciprop`, the new link functions, offsets,
predictions and `withreplicates` were checked on NHANES; stratified and
left-truncated Cox models, with age as the time scale, on NHANES linked
mortality. Two-phase designs were checked with a clustered phase 1 (schools
within districts) and with NHANES's own strata and PSUs at phase 1, each
before and after calibration.

BRR and bootstrap weights cannot be compared with R's one by one. For BRR and
Fay the test is that the variance of a total equals the Taylor variance, which
holds exactly for balanced replicates when every stratum has two PSUs; for the
bootstraps, that the scale factors are R's, that every replicate keeps each
stratum's number of PSUs, and that the variance approaches the Taylor one.

### What validating against real data actually caught

Unit tests on synthetic data would have missed all of this. Each bug below
passed a full green suite before the fixtures were regenerated from corrected
source data at six decimal places instead of three:

- **`degf` ignored subsets.** Only wrong when a subgroup leaves a stratum with
  one contributing PSU — one stratified model in six.
- **`deff` omitted the finite-population correction.** Off by a factor of
  0.99995 on NHANES. Invisible at three decimals.
- **The logit inverse link was unclamped.** Needs a factor level small enough
  to be outcome-homogeneous before `mu` saturates and the information matrix
  goes singular. The NHANES 80+ stratum has two such levels, at n = 2 apiece.
- **The design-effect guard was decided by rounding.** It tested `N > n`
  literally, but normalized weights sum to `n` only up to floating point and
  land fractionally above it about one run in six — returning a design effect
  near 1e16 instead of `NaN`. Reachable by anyone with normalized weights, and
  invisible to every NHANES test.

The R pipeline the fixtures came from had its own bug, found the same way: a
download step round-tripped the raw files through a translation layer and
renumbered every categorical, which silently sent 1,408 non-Hispanic Asian
adults to `NA` and relabelled another group under their name. Reimplementation
is a decent bug-finding technique in both directions.

## Known gaps

Things a user may reach for and not find, listed here rather than discovered
the hard way:

- **`svyquantile` implements one quantile rule and one interval type.** R offers
  twelve rules (`qrule`) and five interval types; this matches its defaults,
  `qrule = "math"` and `interval.type = "mean"`, and nothing else. Matching one
  pair exactly seemed worth more than approximating twelve. Note also that R
  rewrote `svyquantile` in `survey` 4.1 — estimates published before 2021 used
  what is now `oldsvyquantile` and will not match.
- **Negative replicate weights are used as given, including in regressions.**
  The Census Bureau's ACS method can produce them. R's `svymean` and
  `svytotal` use them as given too, but its replicate `svyglm` refits through
  `glm.fit`, which only fits on rows with weight > 0 — so R silently drops those
  rows from the affected replicate fits. On the ACS test extract one person
  has negative weights in 15 of 80 replicates, and the logistic-regression SEs
  differ from R's by up to 0.06%; zeroing the negative weights reproduces R's
  exactly.
- **BRR, Fay and bootstrap weights from `as_replicate` are not R's.** They are
  valid, but BRR depends on the choice of Hadamard matrix and the bootstrap on
  random numbers. To reproduce a particular R analysis exactly, export its
  weights and pass them to `ReplicateDesign`. If they are bootstrap weights,
  pass R's `scale` too: `as.svrepdesign(type = "bootstrap")` uses
  `m/((m - 1)(R - 1))`, with `m` the harmonic mean of the strata's PSU counts,
  not `svrepdesign`'s default `1/(R - 1)`. (Versions before 0.5 gave a slightly
  different formula here; the two agree when all strata have the same number of
  PSUs.)
- **Two-phase designs with a clustered phase 1 and no `phase1_fpc` differ from
  R.** R's `"full"` method, given clusters or strata but neither `probs` nor
  `fpc` for phase 1, takes the phase-1 sampling probabilities to be one and
  leaves out the phase-1 variance. Here the clusters are treated as sampled with
  replacement. With `phase1_fpc` the two agree.
- **Calibration within clusters assumes nothing about second-stage weights.**
  The residuals are taken from the weighted regression that defines the
  calibration. R's `calibrate(stage = 1)` scales them differently, which gives
  the same answer when the weights are constant within each cluster — simple
  random sampling at the second stage — and not otherwise.
- **`predict` includes the offset.** R's `predict.svyglm` leaves it out.
- **Log-binomial and identity-link models can fail to converge** when the best
  fit has a predicted probability at 1, as in any software. `Poisson()` gives
  prevalence ratios with valid design-based standard errors in those cases.
- **R's `svypredmeans` fails on replicate designs** in `survey` 4.5 ("invalid
  subscript type 'list'"). `svypredmeans` here works on both; its replicate
  results were checked against R's algorithm run step by step.
- **R's `svyolr` fails on replicate designs** ("initial value in 'vmmin' is
  not finite"): it hands `MASS::polr` the raw weights, and with population-
  scale weights `polr`'s starting values break down. `svyolr` here works on
  both; its replicate results were checked against `polr` refits on rescaled
  weights.
- **R's replicate `svycoxph` misaligns weights when covariates are missing.** In
  `survey` 4.5, `coxph` drops the incomplete rows but the replicate weights keep
  them, so every replicate refit gives weights to the wrong people. The
  coefficients are right; the standard errors are not, and there is no warning.
  On the NHANES mortality data, 10 missing values in 10,690 rows moved two
  standard errors by 5% and 11%. In R, drop the incomplete rows first with
  `subset(design, !is.na(x))`; that gives the values this package gives.
- **After calibrating a replicate design, R's degrees of freedom depend on the
  method.** R recomputes the rank-based df after post-stratification, raking
  and unbounded linear calibration, but keeps the previous value after raking-
  or logit-type `calibrate`. This package does the same, so results match R;
  the inconsistency is R's.
- **R's cauchit `svyolr` is not the true maximum likelihood** (outer
  cut-points at ±100); this package's is, and `bound = 100` gives R's.
- **R's Taylor `svyolr(method = "cloglog")` is the log-log link.** Use
  `method = :loglog` to compare with it.
- **Perfect separation is not handled specially.** Coefficients for an
  outcome-homogeneous level diverge and the fit reports `converged = false`,
  exactly as in R. Estimates for the other terms remain usable, but if you want
  finite estimates for the separated ones you need penalized likelihood
  (Firth), which is not implemented here or in R's `survey`.

## Citing

Archived on Zenodo. The badge DOI above is the *concept* DOI — it always
resolves to the latest release, which is what you want for a general
reference.

To cite the exact code behind a specific analysis, use that release's own DOI
instead — Zenodo mints one per release and shows it on that release's record.

## License

MIT.
