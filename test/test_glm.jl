using ComplexSurvey
using DataFrames
using CSV
using LinearAlgebra
using StatsAPI
using Test

# Ground truth from the R `survey` pipeline, Script 06.
# Source: output/06_regression/regression_results.xlsx

df = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"), DataFrame)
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

# convenience: pull one row of the coefficient table by term name
row(m, term) = coeftable(m)[findfirst(==(term), coefnames(m)), :]

@testset "svyglm" begin

    @testset "Model 1: unadjusted" begin
        m = svyglm(des, :htn, [:sodium_1000]; refs = REFS)
        @test m.converged
        @test nobs(m) == 9759                 # R: n_obs 9759
        @test degf(m) == 30 + 1 - 2           # design df 30, 2 coefs -> 29

        r = row(m, "sodium_1000")
        @test r.OR      ≈ 0.992 atol = 0.001  # R: 0.992
        @test r.ci_low  ≈ 0.963 atol = 0.001  # R: 0.963
        @test r.ci_high ≈ 1.023 atol = 0.001  # R: 1.023
        @test r.p       ≈ 0.6030 atol = 0.001 # R: 0.6030
    end

    @testset "Model 2: minimal DAG adjustment set" begin
        m = svyglm(des, :htn,
                   [:sodium_1000, :age, :sex, :race_eth, :education, :pir];
                   refs = REFS)
        @test m.converged
        @test nobs(m) == 7705                 # R: n_obs 7705
        @test degf(m) == 30 + 1 - 11          # 11 coefficients -> 20

        # every R coefficient, to the precision R reported
        expected = Dict(
            "sodium_1000"                => (1.045, 1.007, 1.084, 0.0219),
            "age"                        => (1.061, 1.057, 1.066, 0.0000),
            "sexFemale"                  => (0.651, 0.572, 0.740, 0.0000),
            "race_ethOther Hispanic"     => (1.126, 0.910, 1.393, 0.2588),
            "race_ethNon-Hispanic White" => (1.130, 0.945, 1.351, 0.1685),
            "race_ethNon-Hispanic Black" => (2.078, 1.730, 2.496, 0.0000),
            "race_ethNon-Hispanic Asian" => (1.455, 0.987, 2.145, 0.0573),
            "educationHigh school/GED"   => (1.087, 0.893, 1.324, 0.3840),
            "educationSome college+"     => (0.947, 0.778, 1.153, 0.5700),
            "pir"                        => (0.925, 0.885, 0.967, 0.0015),
        )
        for (term, (or, lo, hi, p)) in expected
            r = row(m, term)
            @test r.OR      ≈ or atol = 0.001
            @test r.ci_low  ≈ lo atol = 0.002
            @test r.ci_high ≈ hi atol = 0.002
            @test r.p       ≈ p  atol = 0.001
        end
    end

    @testset "Model 3: fully adjusted" begin
        m = svyglm(des, :htn,
                   [:sodium_1000, :age, :sex, :race_eth, :education, :pir,
                    :smoking, :alcohol_heavy, :phys_active];
                   refs = REFS)
        @test m.converged
        @test nobs(m) == 5151                 # R: n_obs 5151

        r = row(m, "sodium_1000")
        @test r.OR ≈ 1.029 atol = 0.001       # R: 1.029, p 0.1512
        @test r.p  ≈ 0.1512 atol = 0.002

        r = row(m, "alcohol_heavyHeavy")
        @test r.OR ≈ 1.406 atol = 0.001       # R: 1.406 (1.132-1.746)
    end

    @testset "Model 4: BMI as mediator" begin
        m = svyglm(des, :htn,
                   [:sodium_1000, :age, :sex, :race_eth, :education, :pir,
                    :smoking, :alcohol_heavy, :phys_active, :bmi];
                   refs = REFS)
        @test nobs(m) == 5113                 # R: n_obs 5113
        @test row(m, "sodium_1000").OR ≈ 0.999 atol = 0.001   # attenuated
        @test row(m, "bmi").OR         ≈ 1.088 atol = 0.001
    end

    @testset "multi-df Wald tests" begin
        m = svyglm(des, :htn,
                   [:sodium_1000, :age, :sex, :race_eth, :education, :pir];
                   refs = REFS)

        w = waldtest(m, :race_eth)
        @test w.df1 == 4                      # 5 levels, 4 dummies
        @test w.df2 == degf(m)
        @test w.p < 0.001                     # race_eth is strongly jointly significant

        w = waldtest(m, :education)
        @test w.df1 == 2
        @test w.p > 0.05                      # no individual dummy was significant either

        # a single-df Wald test must agree with the t test on that coefficient
        w = waldtest(m, :sodium_1000)
        @test w.df1 == 1
        @test w.p ≈ row(m, "sodium_1000").p atol = 1e-8
    end

    @testset "design df is preserved under missingness" begin
        # Model 3 drops over half the sample, but df comes from the design,
        # not the complete cases
        m = svyglm(des, :htn, [:sodium_1000, :alcohol_heavy]; refs = REFS)
        @test m.df_design == 30
        @test degf(m) == 30 + 1 - 3
        @test nobs(m) < 7000
    end

    @testset "design matrix construction" begin
        X, nms, termof = designmatrix(df, [:age, :sex]; refs = REFS)
        @test nms == ["(Intercept)", "age", "sexFemale"]
        @test all(X[:, 1] .== 1)
        @test termof == [Symbol("(Intercept)"), :age, :sex]
        # reference level must not get a column
        @test !any(occursin("sexMale", n) for n in nms)
    end

    @testset "Gaussian family reduces to weighted least squares" begin
        m = svyglm(des, :age, [:sodium_1000]; family = Gaussian(), refs = REFS)
        @test m.converged
        ct = coeftable(m)
        @test "Coef" in names(ct)             # not exponentiated
    end

    @testset "SurveyGLM implements the StatsAPI interface" begin
        m = svyglm(des, :htn, [:sodium_1000, :age]; refs = REFS)
        @test length(coef(m)) == 3
        @test size(vcov(m)) == (3, 3)
        @test stderror(m) ≈ sqrt.(diag(vcov(m)))
        @test dof(m) == 3                     # number of coefficients
        @test dof_residual(m) == 30 + 1 - 3   # R survey convention
        @test response(m) == :htn
        @test size(modelmatrix(m), 2) == 3
        @test coefnames(m)[1] == "(Intercept)"
    end

end
