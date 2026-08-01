using ComplexSurvey
using DataFrames
using CSV
using Test

# Ground truth: R survey svyglm with interaction terms and stratified models,
# regenerated after the raw-data fix.
#
# TWO structural changes from the previous fixture:
#   1. race_eth has six levels, so the race interaction is 5 df (was 4)
#   2. the stratified models now ADJUST FOR SEX. R's f3_formula omitted it,
#      which was correct for sex-stratified models but left the age-stratified
#      models unadjusted for the strongest covariate in Model 3.
#
# Source: output/10_julia/ground_truth.txt

# R's write_csv emits a literal "NA" for missing; CSV.jl does not treat that
# as missing by default, which silently turns bmi/pir/sodium_mg into String
# columns and makes svymean fail on a type error rather than a wrong number.
df = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"), DataFrame;
              missingstring = ["NA", ""])
df.WTMEC4YR = df.WTMEC2YR ./ 2
df.sodium_1000 = df.sodium_mg ./ 1000
des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)

REFS = Dict{Symbol,Any}(
    :sex           => "Male",
    :race_eth      => "Mexican American",
    :education     => "< High school",
    :smoking       => "Never",
    :alcohol_heavy => "Non-heavy",
    :phys_active   => "Inactive",
)

const M3COV = [:sodium_1000, :age, :sex, :race_eth, :education, :pir,
               :smoking, :alcohol_heavy, :phys_active]

# complete cases on the Model 3 variable set — R's des_cc
cc = trues(nrow(df))
for v in [:htn; M3COV]
    cc .&= .!ismissing.(df[!, v])
end

@testset "interaction terms" begin

    @testset "complete-case subset" begin
        @test count(cc) == 5702
        @test degf(des, cc) == 30
    end

    @testset "sodium x sex" begin
        m = svyglm(des, :htn,
                   vcat([:sodium_1000, :sex, (:sodium_1000, :sex)],
                        setdiff(M3COV, [:sodium_1000, :sex]));
                   refs = REFS)
        @test m.converged
        @test nobs(m) == 5702
        @test dof_residual(m) == 14

        r = row(m, "sodium_1000:sexFemale")
        @test r.OR ≈ 1.021625 rtol = 1e-5
        @test r.p  ≈ 0.64334231 atol = 1e-6

        w = waldtest(m, (:sodium_1000, :sex))
        @test w.df1 == 1
        @test w.df2 == 14
        @test w.F ≈ 0.223948 rtol = 1e-4 atol = 1e-5
        @test w.p ≈ r.p atol = 1e-10       # 1 df: joint == t test
    end

    @testset "sodium x race_eth" begin
        m = svyglm(des, :htn,
                   vcat([:sodium_1000, :race_eth, (:sodium_1000, :race_eth)],
                        setdiff(M3COV, [:sodium_1000, :race_eth]));
                   refs = REFS)
        @test nobs(m) == 5702
        @test dof_residual(m) == 10

        expected = Dict(
            "sodium_1000:race_ethOther Hispanic"     => (1.011266, 0.87621857),
            "sodium_1000:race_ethNon-Hispanic White" => (1.069428, 0.20112225),
            "sodium_1000:race_ethNon-Hispanic Black" => (0.957564, 0.49228066),
            "sodium_1000:race_ethNon-Hispanic Asian" => (1.011576, 0.85066434),
            "sodium_1000:race_ethOther/Multiracial"  => (0.985188, 0.87866362),
        )
        for (term, (or, p)) in expected
            r = row(m, term)
            @test r.OR ≈ or rtol = 1e-5
            @test r.p  ≈ p  atol = 1e-6
        end

        # 5 df now, not 4 — six race levels
        w = waldtest(m, (:sodium_1000, :race_eth))
        @test w.df1 == 5
        @test w.df2 == 10
        @test w.F ≈ 1.684000 rtol = 1e-4 atol = 1e-5
        @test w.p ≈ 0.22575924 atol = 1e-6
    end

    @testset "sodium x age_grp" begin
        # age_grp replaces age, so age leaves the covariate set
        m = svyglm(des, :htn,
                   vcat([:sodium_1000, :age_grp, (:sodium_1000, :age_grp)],
                        setdiff(M3COV, [:sodium_1000, :age]));
                   refs = REFS)
        @test nobs(m) == 5702
        @test dof_residual(m) == 10

        for (term, or, p) in [("sodium_1000:age_grp40-59", 1.071814, 0.13990371),
                              ("sodium_1000:age_grp60-79", 0.967259, 0.63448297),
                              ("sodium_1000:age_grp80+",   0.818437, 0.33137665)]
            r = row(m, term)
            @test r.OR ≈ or rtol = 1e-5
            @test r.p  ≈ p  rtol = 1e-5 atol = 1e-6
        end

        w = waldtest(m, (:sodium_1000, :age_grp))
        @test w.df1 == 3
        @test w.F ≈ 1.400105 rtol = 1e-4 atol = 1e-5
        @test w.p ≈ 0.29936274 rtol = 1e-5 atol = 1e-6
    end

    @testset "term construction" begin
        X, nms, termof = designmatrix(df, [:sodium_1000, :sex, (:sodium_1000, :sex)];
                                      refs = REFS)
        @test nms == ["(Intercept)", "sodium_1000", "sexFemale", "sodium_1000:sexFemale"]
        @test termof[4] == Symbol("sodium_1000:sex")

        # the interaction column is literally the product of its parts
        @test X[:, 4] ≈ X[:, 2] .* X[:, 3]

        # categorical x categorical expands over both level sets
        _, nms2, _ = designmatrix(df, [(:sex, :education)]; refs = REFS)
        @test length(nms2) == 1 + 1 * 2
        @test "sexFemale:educationSome college+" in nms2

        # main effects are not implied by an interaction
        _, nms3, _ = designmatrix(df, [(:sodium_1000, :sex)]; refs = REFS)
        @test !("sodium_1000" in nms3)

        @test_throws ErrorException designmatrix(df, ["sex"]; refs = REFS)
    end

    @testset "completecases spans interaction variables" begin
        # bmi appears only inside an interaction; its missingness must still count
        m1 = svyglm(des, :htn, [:sodium_1000]; refs = REFS)
        m2 = svyglm(des, :htn, [:sodium_1000, (:sodium_1000, :bmi)]; refs = REFS)
        @test nobs(m2) < nobs(m1)
        @test nobs(m2) == count(.!ismissing.(df.sodium_mg) .& .!ismissing.(df.bmi))
    end

    @testset "multi-term joint tests" begin
        m = svyglm(des, :htn, M3COV; refs = REFS)
        w = waldtest(m, [:education, :smoking])
        @test w.df1 == 4                              # 2 + 2
        @test w.df2 == dof_residual(m)
        @test waldtest(m, [:race_eth]).F ≈ waldtest(m, :race_eth).F rtol = 1e-12
        @test_throws ErrorException waldtest(m, :not_a_term)
    end

    @testset "subset: stratified models" begin
        # R built des_cc = subset(des, complete.cases(...)) first, then subset by
        # stratum, so the mask R's design carries is (complete cases AND stratum)
        # and its degf reflects both. Pass the same combined mask.
        #
        # Both branches now adjust for sex except where it is the stratifier.
        # :sodium_1000 is removed here because the call below prepends it.
        # Leaving it in produces a DUPLICATE column, rank deficiency, and a
        # SingularException at IRLS iteration 1 -- R never hits this because
        # its formula machinery collapses `y ~ x + x` automatically.
        sexcov = setdiff(M3COV, [:sodium_1000, :sex])   # sex constant within stratum
        agecov = setdiff(M3COV, [:sodium_1000, :age])   # age collinear within group

        for (v, covs, lv, n, dfd, dfr, or, lo, hi, p) in [
            (:sex,     sexcov, "Male",   2953, 30, 16, 1.008529, 0.961460, 1.057902, 0.71135299),
            (:sex,     sexcov, "Female", 2749, 30, 16, 1.068458, 0.986148, 1.157639, 0.09908567),
            (:age_grp, agecov, "20-39",  2108, 30, 16, 0.958826, 0.904433, 1.016490, 0.14648021),
            (:age_grp, agecov, "40-59",  1942, 30, 16, 1.100403, 1.020715, 1.186312, 0.01583308),
            (:age_grp, agecov, "60-79",  1441, 30, 16, 1.041838, 0.901753, 1.203684, 0.55580175),
            # 80+ leaves one stratum with a single contributing PSU: degf 29, not 30.
            # It also has PERFECT SEPARATION: NH Asian (n=2) is all cases and
            # Other/Multiracial (n=2) all non-cases, so those two coefficients
            # diverge and IRLS never converges. R behaves the same way. The
            # sodium estimate is unaffected -- verified stable to 8 digits at
            # 25, 50 and 100 iterations -- which is why this row is testable
            # at all. It only works because the logit inverse link is clamped;
            # see linkinv(::Binomial, eta) in src/glm.jl.
            (:age_grp, agecov, "80+",     211, 29, 15, 0.972868, 0.623633, 1.517675, 0.89685890),
        ]
            m = svyglm(des, :htn, [:sodium_1000; covs];
                       refs = REFS, subset = cc .& (df[!, v] .== lv))
            r = row(m, "sodium_1000")
            @test nobs(m)          == n
            @test m.df_design      == dfd
            @test dof_residual(m)  == dfr
            @test r.OR      ≈ or rtol = 1e-5
            @test r.ci_low  ≈ lo rtol = 1e-4
            @test r.ci_high ≈ hi rtol = 1e-4
            @test r.p       ≈ p  atol = 1e-6
        end

        # subsets partition the sample
        nm = nobs(svyglm(des, :htn, [:sodium_1000; sexcov]; refs = REFS,
                         subset = cc .& (df.sex .== "Male")))
        nf = nobs(svyglm(des, :htn, [:sodium_1000; sexcov]; refs = REFS,
                         subset = cc .& (df.sex .== "Female")))
        @test nm + nf == 5702

        @test_throws DimensionMismatch svyglm(des, :htn, [:sodium_1000];
                                              subset = trues(10))
    end

    @testset "perfect separation does not break the fit" begin
        # NH Asian (n = 2) is all cases and Other/Multiracial (n = 2) all
        # non-cases in this stratum, so those coefficients diverge and IRLS
        # never converges -- R behaves identically. At maxiter = 25 this
        # survives even without the clamped link (max |eta| reaches ~25);
        # push maxiter higher and the unclamped mu would saturate to exactly
        # 1.0, the weight mu*(1-mu) would underflow, and the information
        # matrix would go singular. The clamp is what makes that impossible.
        m80 = svyglm(des, :htn,
                     [:sodium_1000; setdiff(M3COV, [:sodium_1000, :age])];
                     refs = REFS, subset = cc .& (df.age_grp .== "80+"))
        @test !m80.converged                      # R does not converge here either
        @test isfinite(row(m80, "sodium_1000").OR)
        @test row(m80, "sodium_1000").OR ≈ 0.972868 rtol = 1e-5

        # the separated coefficients are the ones that ran away
        @test row(m80, "race_ethNon-Hispanic Asian").OR > 1e6
        @test row(m80, "race_ethOther/Multiracial").OR < 1e-6

        # clamp behaviour at the boundary R uses (THRESH = 30)
        @test ComplexSurvey.linkinv(Binomial(),  40.0) < 1.0
        @test ComplexSurvey.linkinv(Binomial(), -40.0) > 0.0
        @test ComplexSurvey.linkinv(Binomial(),   0.0) ≈ 0.5
    end

    @testset "degf is subset-aware but not missingness-aware" begin
        # missingness alone must NOT change the design df
        m = svyglm(des, :htn, [:sodium_1000, :alcohol_heavy]; refs = REFS)
        @test m.df_design == 30
        @test nobs(m) < 7000

        # an explicit subset does, once a stratum runs out of PSUs
        @test degf(des, cc .& (df.age_grp .== "80+")) == 29
        @test degf(des, trues(nrow(df))) == 30

        # domain estimates carry the same rule
        e = svymean(des, :htn; domain = df.sex .== "Female")
        @test dof(e) == degf(des, df.sex .== "Female")

        @test_throws DimensionMismatch degf(des, trues(10))
    end

    @testset "duplicate terms are rejected" begin
        # A duplicated term silently produces a rank-deficient design matrix.
        # R collapses `y ~ x + x` in its formula machinery; we have no formula
        # layer, so catch it explicitly rather than surfacing a SingularException
        # from deep inside IRLS.
        @test_throws ErrorException designmatrix(df, [:age, :age]; refs = REFS)
        @test_throws ErrorException svyglm(des, :htn, [:sodium_1000, :sodium_1000];
                                           refs = REFS)
        # an interaction is a different term from its main effects
        _, nms, _ = designmatrix(df, [:sodium_1000, :sex, (:sodium_1000, :sex)];
                                 refs = REFS)
        @test length(nms) == 4
    end
end
