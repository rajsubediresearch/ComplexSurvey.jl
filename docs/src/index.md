# ComplexSurvey.jl

Design-based inference for complex survey samples in Julia, by Taylor-series
linearization or with replicate weights, validated against R's
[`survey`](https://cran.r-project.org/package=survey) package.

```julia
] add ComplexSurvey
```

A first analysis, with NHANES variable names:

```julia
using ComplexSurvey, DataFrames

des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)

svymean(des, :htn)                          # prevalence, SE, 95% CI, design effect
svyciprop(des, :htn; method = :beta)        # Korn-Graubard interval
svyby(des, :htn, :race_eth)                 # by group
svyglm(des, :htn, [:age, :sex, :race_eth])  # odds ratios
```

To try it without installing anything, open the
[Colab notebook](https://colab.research.google.com/github/rajsubediresearch/ComplexSurvey.jl/blob/main/examples/ComplexSurvey_Colab.ipynb).

- [Survey designs](designs.md): describing how the data were sampled
- [Estimates](estimates.md): means, proportions, ratios, quantiles, subgroups
- [Models](models.md): regression, survival and predictions
- [Adjusting weights](weights.md): post-stratification, raking, calibration
- [Coming from R](from_r.md): which function replaces which
- [Reference](reference.md): every function in full

What was checked against R, on which data, and where the two differ on purpose
is described in the
[README](https://github.com/rajsubediresearch/ComplexSurvey.jl#validation).
