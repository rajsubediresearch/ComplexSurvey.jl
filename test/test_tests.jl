using ComplexSurvey
using DataFrames
using CSV
using StatsAPI
using Test

# Ground truth: R survey 4.5, regenerated after the raw-data fix.
#   svychisq(~htn + <var>, des, statistic = <stat>)
#   svyttest(<var> ~ htn, des)
#
# Only the race_eth row changed: it is now a 2x6 table rather than 2x5, so the
# Rao-Scott numerator df rises from 2.57 to 3.10. Everything else is identical,
# which is the expected signature of a fix that touched one variable.

# R's write_csv emits a literal "NA" for missing; CSV.jl does not treat that
# as missing by default, which silently turns bmi/pir/sodium_mg into String
# columns and makes svymean fail on a type error rather than a wrong number.
df = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"), DataFrame;
              missingstring = ["NA", ""])
df.WTMEC4YR = df.WTMEC2YR ./ 2
des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)

@testset "svychisq" begin

    # (var, statistic) => (stat, ndf, ddf, p, n)
    truth = [
        (:sex,       :F,      40.821706, 1.000000,  30.000000, 0.0000004723, 10739),
        (:sex,       :Chisq,  63.573502, 1.0,       NaN,       0.0000000002, 10739),
        (:sex,       :Wald,   40.841392, 1.0,       30.0,      0.0000004703, 10739),
        (:race_eth,  :F,      13.853732, 3.104302,  93.129051, 0.0000001078, 10739),
        (:race_eth,  :Chisq,  82.390001, 5.0,       NaN,       0.0,          10739),
        (:race_eth,  :Wald,   17.162011, 5.0,       30.0,      0.0000000515, 10739),
        (:education, :F,       7.230954, 1.526288,  45.788631, 0.0039827067, 10724),
        (:education, :Chisq,  31.717770, 2.0,       NaN,       0.0007238303, 10724),
        (:education, :Wald,    5.117486, 2.0,       30.0,      0.0122394841, 10724),
        (:bmi_cat,   :F,      93.773626, 2.649419,  79.482556, 0.0,          10581),
        (:bmi_cat,   :Chisq, 577.805884, 3.0,       NaN,       0.0,          10581),
        (:bmi_cat,   :Wald,   45.682004, 3.0,       30.0,      0.0,          10581),
        (:smoking,   :F,      27.446299, 1.978664,  59.359921, 0.0000000041, 10729),
        (:smoking,   :Chisq, 148.551023, 2.0,       NaN,       0.0,          10729),
        (:smoking,   :Wald,   25.015046, 2.0,       30.0,      0.0000004055, 10729),
    ]

    @testset "$v / $st" for (v, st, stat, ndf, ddf, p, n) in truth
        r = svychisq(des, :htn, v; statistic = st)
        # Tolerances sized to the printed reference (%.6f / %.10f) plus the
        # eigenvalue solve, not to float precision.
        @test r.stat ≈ stat rtol = 1e-5 atol = 1e-6
        @test r.ndf  ≈ ndf  atol = 1e-5
        isnan(ddf) ? (@test isnan(r.ddf)) : (@test r.ddf ≈ ddf atol = 1e-4)
        @test pvalue(r) ≈ p atol = 1e-8
        @test nobs(r) == n
    end

    @testset "properties" begin
        r = svychisq(des, :htn, :education)
        @test r.statistic === :F                    # default
        @test nobs(r) == 10_739 - 15                # education has 15 missing
        @test size(r.table) == (2, 3)
        @test sum(r.table) ≈ 10_739 rtol = 1e-8     # rescaled to the design N

        # race is now a 2x6 table
        @test size(svychisq(des, :htn, :race_eth).table) == (2, 6)

        # a 2x2 table has exactly 1 numerator df under Rao-Scott
        @test svychisq(des, :htn, :sex).ndf ≈ 1.0 atol = 1e-8

        @test_throws ErrorException svychisq(des, :htn, :education; statistic = :bogus)
    end

    @testset "symmetry in the arguments" begin
        a = svychisq(des, :htn, :race_eth)
        b = svychisq(des, :race_eth, :htn)
        @test a.stat ≈ b.stat rtol = 1e-8
        @test pvalue(a) ≈ pvalue(b) rtol = 1e-6
    end
end

@testset "svyttest" begin

    # var => (difference, t, df, ci_low, ci_high)
    truth = [
        (:age,       14.688404,  29.958262, 29, 13.685637,  15.691171),
        (:bmi,        3.336196,  14.794325, 29,  2.874986,   3.797406),
        (:sodium_mg, -26.390818, -0.526245, 29, -128.957693, 76.176058),
        (:pir,       -0.021563,  -0.383497, 29, -0.136563,   0.093437),
    ]

    @testset "$v" for (v, dif, t, dfv, lo, hi) in truth
        r = svyttest(des, v, :htn)
        @test r.difference ≈ dif rtol = 1e-5 atol = 1e-6
        @test r.t          ≈ t   rtol = 1e-5 atol = 1e-6
        @test dof(r)       == dfv            # R: degf(design) - 1
        c = confint(r)
        @test c[1] ≈ lo rtol = 1e-4
        @test c[2] ≈ hi rtol = 1e-4
    end

    @testset "p-values agree with R" begin
        @test pvalue(svyttest(des, :sodium_mg, :htn)) ≈ 0.6027199841 atol = 1e-7
        @test pvalue(svyttest(des, :pir, :htn))       ≈ 0.7041485497 atol = 1e-7
        @test pvalue(svyttest(des, :age, :htn))        < 1e-12
    end

    @testset "properties" begin
        r = svyttest(des, :bmi, :htn)
        @test stderror(r) > 0
        @test r.t ≈ r.difference / stderror(r) rtol = 1e-10
        @test nobs(r) == count(.!ismissing.(df.bmi))
        @test_throws ErrorException svyttest(des, :age, :race_eth)  # not binary
    end
end

@testset "HypothesisTest interface" begin
    for f in (:pvalue,)
        @test getfield(ComplexSurvey, f) === getfield(StatsAPI, f)
    end
    @test svychisq(des, :htn, :sex) isa StatsAPI.HypothesisTest
    @test svyttest(des, :age, :htn) isa StatsAPI.HypothesisTest
end
