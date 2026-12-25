# Adjusting weights

Each function returns a new design whose weights match known population totals
and whose variances account for the adjustment.

```julia
postStratify(des, :agesex, population)                # one table of totals
rake(des, [:age_grp, :race_eth], [pop_age, pop_race]) # several margins
calibrate(des, [:age, :sex], totals)                  # any model-matrix totals
```

[`calibrate`](@ref) also works on two-phase designs, where by default it uses
the phase-1 totals, and with `stage = 1` it calibrates within the sampled
clusters of a multistage design.

Build replicate weights first and adjust them afterwards. Converting an
adjusted design with [`as_replicate`](@ref) is an error.
