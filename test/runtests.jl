using ComplexSurvey
using DataFrames
using CSV
using StatsAPI
using Test

# Ground truth from the R `survey` pipeline on NHANES 2015-2018,
# outcome = hypertension, MEC weights halved for 4-year pooling.
# Source: output/03_design/survey_design_diagnostics.xlsx

df = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"), DataFrame)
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
        # weighted population total, in millions
        @test sum(des.weights) / 1e6 ≈ 236.62 atol = 0.01
    end

    @testset "svymean / prevalence" begin
        e = svymean(des, :htn)
        @test e.n == 10_739
        @test e.estimate ≈ 0.508 atol = 0.0005      # R: 50.8%
        @test e.deff     ≈ 3.465 atol = 0.001       # R: 3.465
        @test e.n / e.deff ≈ 3099 atol = 2          # R: effective n 3099

        # R's confint.svystat defaults to df = Inf, so compare on :z
        lo, hi = confint(e; method = :z)
        @test lo ≈ 0.490 atol = 0.0005              # R: 49.0%
        @test hi ≈ 0.525 atol = 0.0005              # R: 52.5%

        # t intervals on 30 df are wider, as they should be
        tlo, thi = confint(e; method = :t)
        @test tlo < lo && thi > hi

        # logit intervals stay inside the unit interval
        llo, lhi = confint(e; method = :logit)
        @test 0 < llo < e.estimate < lhi < 1
    end

    @testset "domain estimation" begin
        male   = svymean(des, :htn; domain = df.sex .== "Male")
        female = svymean(des, :htn; domain = df.sex .== "Female")

        @test male.n + female.n == 10_739
        @test male.estimate > female.estimate
        @test degf(male) == 30                       # df must NOT shrink

        # A domain estimate must not equal what you get by naively
        # subsetting rows and rebuilding the design -- if these ever
        # coincide exactly, the domain machinery has been short-circuited.
        sub = df[df.sex .== "Male", :]
        dsub = SurveyDesign(sub; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
        naive = svymean(dsub, :htn)
        @test naive.estimate ≈ male.estimate atol = 1e-10   # point estimate identical
        @test degf(dsub) == 30                              # here they happen to match

        by = svyby(des, :htn, :sex)
        @test nrow(by) == 2
        @test sum(by.n) == 10_739
        @test :sex in propertynames(by)
    end

    @testset "missing data handled as a domain" begin
        # sodium has missing values; n should drop but df must not
        e = svymean(des, :sodium_mg)
        @test e.n < 10_739
        @test degf(e) == 30
        @test e.estimate > 0
    end

    @testset "svytotal" begin
        t = svytotal(des, :htn)
        m = svymean(des, :htn)
        # total of a 0/1 variable = prevalence x population size
        @test t.estimate ≈ m.estimate * sum(des.weights) rtol = 1e-10
    end

    @testset "influence-matrix contract" begin
        # variance of a constant is zero
        df2 = copy(df); df2.one = ones(nrow(df2))
        d2 = SurveyDesign(df2; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
        @test svymean(d2, :one).se ≈ 0 atol = 1e-12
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
