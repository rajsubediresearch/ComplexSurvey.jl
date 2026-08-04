using ComplexSurvey
using DataFrames
using CSV
using StatsAPI
using Test

# Ground truth: R survey 4.5 on NHANES 2015-2018, outcome = hypertension,
# MEC weights halved for 4-year pooling.
#
# REGENERATED after the raw-data fix. The original XPT files had been round
# -tripped through nhanesA + haven::write_xpt, which renumbered every coded
# categorical: RIDRETH3 lost CDC's 1,2,3,4,6,7 coding, so 1,408 non-Hispanic
# Asian adults went to NA and Other/Multiracial was mislabelled as NH Asian.
# race_eth now has SIX levels, not five — several df assertions changed with it.
#
# Source: output/10_julia/ground_truth.txt

# R's write_csv emits a literal "NA" for missing; CSV.jl does not treat that
# as missing by default, which silently turns bmi/pir/sodium_mg into String
# columns and makes svymean fail on a type error rather than a wrong number.
df = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"), DataFrame;
              missingstring = ["NA", ""])
df.WTMEC4YR = df.WTMEC2YR ./ 2

des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)

# Shared helper: pull one row of a coefficient table by term name.
# Defined once here rather than in each test file -- every test file is
# included into Main, so a second definition silently overwrites the first
# and Julia warns about it.
row(m, term) = coeftable(m)[findfirst(==(term), coefnames(m)), :]

@testset "ComplexSurvey" begin

    @testset "design structure" begin
        @test nobs(des) == 10_739
        @test des.nstrata == 30
        @test des.npsu == 60
        @test degf(des) == 30
        # every NHANES stratum has exactly 2 PSUs
        @test all(count(==(h), des.psu_stratum) == 2 for h in 1:des.nstrata)
        @test sum(des.weights) ≈ 236_622_462.438372 rtol = 1e-9
    end

    @testset "raw-data integrity" begin
        # The bug this fixture was regenerated for. If race_eth ever has five
        # levels or any missing again, the raw files have been translated.
        @test length(unique(skipmissing(df.race_eth))) == 6
        @test count(ismissing, df.race_eth) == 0
        @test "Other/Multiracial" in unique(df.race_eth)
        @test count(==("Non-Hispanic Asian"), df.race_eth) == 1408
    end

    @testset "svymean / prevalence" begin
        e = svymean(des, :htn)
        @test e.n == 10_739
        # R printed these to 10 dp; 1e-8 leaves room for accumulation in the
        # influence sum without being loose enough to hide a real change.
        @test estimate(e) ≈ 0.5077548005 atol = 1e-8
        @test stderror(e) ≈ 0.0089802893 atol = 1e-8
        # deff carries a finite-population correction on the SRS reference
        # variance: R uses vbar/(n-1) * (1 - n/N) with N = sum of weights.
        # Dropping the (1 - n/N) term gives 3.4647231 here — invisible at
        # three decimals, which is how it survived an entire test suite.
        @test deff(e)     ≈ 3.4648804   atol = 1e-6
        @test nobs(e) / deff(e) ≈ 3099.39 atol = 0.05  # effective sample size

        # R's confint.svystat defaults to df = Inf, so compare on :z
        lo, hi = confint(e; method = :z)
        @test lo ≈ 0.49015376 atol = 1e-6
        @test hi ≈ 0.52535584 atol = 1e-6

        # t intervals on 30 df are wider, as they should be
        tlo, thi = confint(e; method = :t)
        @test tlo < lo && thi > hi

        # logit intervals stay inside the unit interval
        llo, lhi = confint(e; method = :logit)
        @test 0 < llo < estimate(e) < lhi < 1
    end

    @testset "continuous weighted means" begin
        # R: svymean(~v, des, na.rm = TRUE)
        for (v, m, se, n) in [(:age,       48.126744,   0.389395,  10739),
                              (:bmi,       29.613393,   0.183282,  10581),
                              (:sodium_mg, 3572.165394, 29.275340,  9759),
                              (:pir,        3.033197,    0.059764,  9477)]
            e = svymean(des, v)
            @test estimate(e) ≈ m  rtol = 1e-6
            @test stderror(e) ≈ se rtol = 1e-4
            @test nobs(e) == n
            @test dof(e) == 30
        end
    end

    @testset "domain estimation" begin
        male   = svymean(des, :htn; domain = df.sex .== "Male")
        female = svymean(des, :htn; domain = df.sex .== "Female")

        @test nobs(male) == 5165 && nobs(female) == 5574
        @test nobs(male) + nobs(female) == 10_739

        @test estimate(male)   ≈ 0.54770891 atol = 1e-7
        @test stderror(male)   ≈ 0.01114709 atol = 1e-7
        @test estimate(female) ≈ 0.47072202 atol = 1e-7
        @test stderror(female) ≈ 0.01056395 atol = 1e-7

        # df must NOT shrink: both sexes are present in all 60 PSUs
        @test dof(male) == 30 && dof(female) == 30

        by = svyby(des, :htn, :sex)
        @test nrow(by) == 2
        @test sum(by.n) == 10_739
        @test :sex in propertynames(by)

        # six race levels now, not five
        @test nrow(svyby(des, :htn, :race_eth)) == 6
    end

    @testset "missing data handled as a domain" begin
        # sodium has missing values; n drops but df must not
        e = svymean(des, :sodium_mg)
        @test nobs(e) == 9759
        @test dof(e) == 30
    end

    @testset "svytotal" begin
        t = svytotal(des, :htn)
        m = svymean(des, :htn)
        # total of a 0/1 variable = prevalence x population size
        @test estimate(t) ≈ estimate(m) * sum(des.weights) rtol = 1e-10
    end

    @testset "influence-matrix contract" begin
        # variance of a constant is zero
        df2 = copy(df); df2.one = ones(nrow(df2))
        d2 = SurveyDesign(df2; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
        @test stderror(svymean(d2, :one)) ≈ 0 atol = 1e-12
    end

    @testset "StatsAPI generics, not shadowed copies" begin
        # The whole point of extending StatsAPI: these must be the SAME
        # functions StatsBase/GLM use, so a downstream `using StatsBase`
        # doesn't make every call site ambiguous.
        for f in (:confint, :nobs, :stderror, :vcov, :coef, :coefnames,
                  :coeftable, :dof, :dof_residual, :modelmatrix, :response)
            @test getfield(ComplexSurvey, f) === getfield(StatsAPI, f)
        end

        e = svymean(des, :htn)
        @test nobs(e) == 10_739
        @test dof(e) == 30
        @test dof(des) == degf(des)
    end

end

include("test_glm.jl")
include("test_tests.jl")
include("test_interactions.jl")
include("test_categorical_quantile.jl")
include("test_cox.jl")
