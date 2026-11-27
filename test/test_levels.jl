using ComplexSurvey
using DataFrames
using CSV
using CategoricalArrays
using LinearAlgebra
using StatsAPI
using Test

# Level order (v0.4.0). A CategoricalArray keeps its declared level order, so
# its first level is the reference category and output follows that order --
# what R does with factor(x, levels = ...). Plain string columns still sort.
#
# R ground truth for bmi_cat in its natural order: survey 4.5,
# output/10_julia/ground_truth_v040.txt, svymean(~bmi_cat, des, na.rm = TRUE),
# where bmi_cat is a factor with levels Underweight, Normal, Overweight, Obese.

let
    d = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"), DataFrame;
                 missingstring = ["NA", ""])
    d.WTMEC4YR = d.WTMEC2YR ./ 2
    nat = ["Underweight", "Normal", "Overweight", "Obese"]
    d.bmi_cat_c  = categorical(d.bmi_cat; levels = nat, ordered = true)
    # an extra declared level nobody falls in
    d.bmi_cat_u  = categorical(d.bmi_cat; levels = [nat; "Severe"])
    d.sex_c      = categorical(d.sex; levels = ["Male", "Female"])
    d.sex_rev    = categorical(d.sex; levels = ["Female", "Male"])
    global LV_DF = d
    global LV_DES = SurveyDesign(d; strata = :SDMVSTRA, psu = :SDMVPSU,
                                 weights = :WTMEC4YR)
end

@testset "level order" begin

    @testset "strings still sort" begin
        e = svymean(LV_DES, :bmi_cat)
        @test coefnames(e) == ["bmi_catNormal", "bmi_catObese",
                               "bmi_catOverweight", "bmi_catUnderweight"]
    end

    @testset "categorical keeps declared order, matching R" begin
        e = svymean(LV_DES, :bmi_cat_c)
        @test coefnames(e) == ["bmi_cat_cUnderweight", "bmi_cat_cNormal",
                               "bmi_cat_cOverweight", "bmi_cat_cObese"]
        R = [(0.0148089997, 0.0014708499), (0.2577205273, 0.0093057082),
             (0.3149600171, 0.0065938915), (0.4125104559, 0.0116807355)]
        for (k, (est, se)) in enumerate(R)
            @test estimate(e)[k] ≈ est atol = 1e-9
            @test stderror(e)[k] ≈ se atol = 1e-9
        end
        @test nobs(e) == 10_581

        # same numbers as the string column, permuted
        s = svymean(LV_DES, :bmi_cat)
        perm = [4, 1, 3, 2]
        @test estimate(e) ≈ estimate(s)[perm] rtol = 1e-12
        @test vcov(e) ≈ vcov(s)[perm, perm] rtol = 1e-10
    end

    @testset "unused declared levels are dropped" begin
        e = svymean(LV_DES, :bmi_cat_u)
        @test length(estimate(e)) == 4
        @test !any(occursin("Severe", n) for n in coefnames(e))
        m = svyglm(LV_DES, :htn, [:age, :bmi_cat_u])
        @test !any(occursin("Severe", n) for n in coefnames(m))
        @test all(isfinite, stderror(m))
    end

    @testset "svyglm: first declared level is the reference" begin
        mc = svyglm(LV_DES, :htn, [:age, :bmi_cat_c])
        @test coefnames(mc) == ["(Intercept)", "age", "bmi_cat_cNormal",
                                "bmi_cat_cOverweight", "bmi_cat_cObese"]

        # identical fit to the string column with the reference set by hand
        ms = svyglm(LV_DES, :htn, [:age, :bmi_cat];
                    refs = Dict(:bmi_cat => "Underweight"))
        idx = [findfirst(==(n), coefnames(ms)) for n in
               ["(Intercept)", "age", "bmi_catNormal", "bmi_catOverweight", "bmi_catObese"]]
        @test coef(mc) ≈ coef(ms)[idx] rtol = 1e-10
        @test stderror(mc) ≈ stderror(ms)[idx] rtol = 1e-8

        # refs still overrides the declared order
        mr = svyglm(LV_DES, :htn, [:age, :bmi_cat_c];
                    refs = Dict(:bmi_cat_c => "Normal"))
        @test "bmi_cat_cUnderweight" in coefnames(mr)
        @test !("bmi_cat_cNormal" in coefnames(mr))

        # interactions follow the declared order too
        mi = svyglm(LV_DES, :htn, [:age, :sex_c, (:age, :sex_c)])
        @test coefnames(mi) == ["(Intercept)", "age", "sex_cFemale", "age:sex_cFemale"]
    end

    @testset "svyby, svychisq, svyttest" begin
        by = svyby(LV_DES, :htn, :bmi_cat_c)
        @test string.(by.bmi_cat_c) == ["Underweight", "Normal", "Overweight", "Obese"]

        # the Rao-Scott test does not depend on level order
        a = svychisq(LV_DES, :htn, :bmi_cat)
        b = svychisq(LV_DES, :htn, :bmi_cat_c)
        @test a.stat ≈ b.stat rtol = 1e-10
        @test a.p ≈ b.p rtol = 1e-8

        # svyttest compares the second level to the first
        t1 = svyttest(LV_DES, :bmi, :sex_c)
        t2 = svyttest(LV_DES, :bmi, :sex_rev)
        @test t1.difference ≈ -t2.difference rtol = 1e-12
        @test t1.se ≈ t2.se rtol = 1e-12
        @test t2.difference ≈ svyttest(LV_DES, :bmi, :sex).difference rtol = 1e-12   # strings sort: Female, Male
    end
end
