# Coming from R

| R `survey` | ComplexSurvey.jl |
|:--|:--|
| `svydesign(id=, strata=, weights=, fpc=, nest=TRUE)` | `SurveyDesign(df; psu, strata, weights, fpc)` |
| `options(survey.lonely.psu = "adjust")` | `lonely_psu = :adjust` |
| `svrepdesign` | `ReplicateDesign` |
| `as.svrepdesign` | `as_replicate` |
| `withReplicates` | `withreplicates` |
| `twophase(method = "full")` | `TwoPhaseDesign` |
| `svymean`, `svytotal`, `svyratio`, `svyquantile`, `svyby` | the same names |
| `svyciprop(method = "beta")` | `svyciprop(...; method = :beta)` |
| `svyglm(y ~ a + b, family = quasibinomial())` | `svyglm(des, :y, [:a, :b])` |
| `svyglm(..., family = quasibinomial(link = "log"))` | `family = Binomial(:log)` |
| `offset(log(t))` | `offset = :log_t` |
| `predict(m, newdata, type = "response")` | `predict(m, newdata)` |
| `svycoxph(Surv(t1, t2, d) ~ x + strata(s))` | `svycoxph(des, :t2, :d, [:x]; entry = :t1, strata = :s)` |
| `regTermTest` | `waldtest` |
| `subset(des, sex == "F")` | `domain =` or `subset =` in the estimator |
| `na.rm = TRUE` | always on |

Differences worth knowing:

- The default family is logistic, not Gaussian.
- `confint` uses the design's degrees of freedom; R's `confint` for a mean uses
  the normal distribution unless you pass `df`.
- `predict` includes the offset, and its intervals are computed on the link
  scale.

The README's
[Known gaps](https://github.com/rajsubediresearch/ComplexSurvey.jl#known-gaps)
lists the finer ones.
