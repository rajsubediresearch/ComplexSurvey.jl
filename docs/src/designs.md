# Survey designs

Every analysis starts from a design object. Never filter the data and rebuild
the design to analyse a subgroup: use `domain =` or `subset =` in the
estimator, which keeps the sampling structure intact.

## Strata, clusters and weights

```julia
SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
SurveyDesign(df; strata = :region, weights = :wt)     # individuals sampled directly
SurveyDesign(df; psu = :village, weights = :wt)       # clusters, no strata
SurveyDesign(df; weights = :wt)                       # weights only
```

PSU codes that repeat across strata are nested automatically.

## Finite population corrections and several stages

When a sizeable fraction of the population was sampled, give the population
sizes (or sampling fractions) as `fpc`. The weights can then be left out.

```julia
SurveyDesign(schools; strata = :stype, weights = :pw, fpc = :fpc)

# districts, then schools within districts
SurveyDesign(schools; psu = [:dnum, :snum], fpc = [:n_districts, :n_schools])
```

Without a first-stage correction, later stages add nothing to the variance.
That is the usual treatment of large national surveys.

## Strata with a single PSU

These have no variance of their own, so the constructor stops until you choose
a rule with `lonely_psu =`. `:adjust` is the usual, conservative choice.

## Replicate weights

```julia
ReplicateDesign(pums; weights = :PWGTP, repweights = r"^PWGTP\d+$", type = :ACS)

as_replicate(des)                                     # jackknife
as_replicate(des; type = :BRR)
as_replicate(des; type = :bootstrap, replicates = 500)
```

## Two-phase designs

```julia
# case-cohort: every case and a random subcohort of a cohort study
cc = TwoPhaseDesign(cohort; subset = :sampled, strata = :case)

# a laboratory substudy of a clustered survey
TwoPhaseDesign(df; subset = :assayed, strata = [:sex, :agegrp],
               phase1_strata = :SDMVSTRA, phase1_psu = :SDMVPSU,
               phase1_weights = :WTMEC2YR)
```
