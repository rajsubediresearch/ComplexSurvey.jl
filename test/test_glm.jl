using ComplexSurvey
using DataFrames
using CSV
using LinearAlgebra
using StatsAPI
using Test

# Ground truth: R survey svyglm, regenerated after the raw-data fix.
# race_eth now has SIX levels, so Model 2 has 12 coefficients (was 11) and
# residual df is 19 (was 20). Source: output/10_julia/ground_truth.txt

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

const M2 = [:sodium_1000, :age, :sex, :race_eth, :education, :pir]
const M3 = [M2; [:smoking, :alcohol_heavy, :phys_active]]

@testset "svyglm" begin

    @testset "Model 1: unadjusted" begin
        m = svyglm(des, :htn, [:sodium_1000]; refs = REFS)
        @test m.converged
        @test nobs(m) == 9759
        @test dof(m) == 2
        @test dof_residual(m) == 29                    # 30 + 1 - 2

        r = row(m, "sodium_1000")
        @test r.OR      ≈ 0.992253 rtol = 1e-5
        @test r.ci_low  ≈ 0.962685 rtol = 1e-4
        @test r.ci_high ≈ 1.022730 rtol = 1e-4
        @test r.p       ≈ 0.60304529 atol = 1e-6
    end

    @testset "Model 2: minimal DAG adjustment set" begin
        m = svyglm(des, :htn, M2; refs = REFS)
        @test m.converged
        @test nobs(m) == 8716                          # was 7705 before the fix
        @test dof(m) == 12                             # 6 race levels -> 5 dummies
        @test dof_residual(m) == 19                    # 30 + 1 - 12

        # every R coefficient, at the precision R printed
        expected = Dict(
            "sodium_1000"                => (1.045579, 1.008493, 1.084029, 0.01822701),
            "age"                        => (1.061767, 1.057433, 1.066118, 0.0),
            "sexFemale"                  => (0.652572, 0.575169, 0.740391, 0.00000099),
            "race_ethOther Hispanic"     => (1.119554, 0.904616, 1.385562, 0.28135853),
            "race_ethNon-Hispanic White" => (1.110463, 0.929215, 1.327066, 0.23345443),
            "race_ethNon-Hispanic Black" => (2.060548, 1.713776, 2.477487, 0.00000011),
            "race_ethNon-Hispanic Asian" => (1.244541, 0.979087, 1.581966, 0.07153277),
            "race_ethOther/Multiracial"  => (1.440041, 0.976332, 2.123989, 0.06432844),
            "educationHigh school/GED"   => (1.117957, 0.919960, 1.358568, 0.24593378),
            "educationSome college+"     => (0.973561, 0.803484, 1.179640, 0.77338755),
            "pir"                        => (0.929674, 0.891904, 0.969043, 0.00159079),
        )
        for (term, (or, lo, hi, p)) in expected
            r = row(m, term)
            @test r.OR      ≈ or rtol = 1e-5
            @test r.ci_low  ≈ lo rtol = 1e-4
            @test r.ci_high ≈ hi rtol = 1e-4
            @test r.p       ≈ p  atol = 1e-6
        end
    end

    @testset "Model 3: fully adjusted" begin
        m = svyglm(des, :htn, M3; refs = REFS)
        @test m.converged
        @test nobs(m) == 5702
        @test dof(m) == 16
        @test dof_residual(m) == 15

        r = row(m, "sodium_1000")
        @test r.OR ≈ 1.029240 rtol = 1e-5
        @test r.p  ≈ 0.14189310 atol = 1e-6

        @test row(m, "alcohol_heavyHeavy").OR ≈ 1.401235 rtol = 1e-5
        # NH Asian is now a real estimate on ~1,400 people, and significant
        @test row(m, "race_ethNon-Hispanic Asian").OR ≈ 1.499472 rtol = 1e-5
        @test row(m, "race_ethNon-Hispanic Asian").p  ≈ 0.00505429 atol = 1e-6
    end

    @testset "Model 4: BMI as mediator" begin
        m = svyglm(des, :htn, [M3; :bmi]; refs = REFS)
        @test nobs(m) == 5664
        @test dof_residual(m) == 14
        @test row(m, "sodium_1000").OR ≈ 1.000990 rtol = 1e-5   # attenuated
        @test row(m, "bmi").OR         ≈ 1.088229 rtol = 1e-5
    end

    @testset "Model 3 without alcohol_heavy (sensitivity)" begin
        # alcohol_heavy is only asked of past-year drinkers and costs ~47% of
        # the sample. Dropping it nearly triples n and the sodium OR returns to
        # the Model 2 value — the sample restriction, not the adjustment, is
        # what nulls Model 3.
        m = svyglm(des, :htn, setdiff(M3, [:alcohol_heavy]); refs = REFS)
        @test nobs(m) == 8706
        @test dof_residual(m) == 16
        r = row(m, "sodium_1000")
        @test r.OR ≈ 1.045778 rtol = 1e-5
        @test r.p  ≈ 0.01913218 atol = 1e-6
    end

    @testset "multi-df Wald tests (Model 3)" begin
        m = svyglm(des, :htn, M3; refs = REFS)

        # R: regTermTest(f3, ~term, method = "Wald")
        for (term, F, df1, p) in [
            (:race_eth,      16.643559, 5, 0.00001186),
            (:education,      1.074209, 2, 0.36644087),
            (:smoking,        1.732173, 2, 0.21046500),
            (:sex,           32.337506, 1, 0.00004314),
            (:alcohol_heavy, 11.614753, 1, 0.00389301),
            (:phys_active,    0.001133, 1, 0.97359588),
        ]
            w = waldtest(m, term)
            @test w.df1 == df1
            @test w.df2 == 15                 # residual df, not design df
            # BOTH tolerances. isapprox passes within max(atol, rtol*|x|):
            #   * rtol handles the large F values (race 16.64, sex 32.34),
            #     where IRLS convergence noise propagated through b'V^-1 b
            #     leaves ~3e-6 relative disagreement with R. Not a bug — the
            #     coefficients themselves match to 1e-5.
            #   * atol handles phys_active's F of 0.001133, where any
            #     relative tolerance would demand more precision than the
            #     %.6f-printed reference actually carries.
            @test w.F ≈ F rtol = 1e-4 atol = 1e-5
            @test w.p ≈ p atol = 1e-6
        end

        # a single-df Wald test must equal the t test on that coefficient
        @test waldtest(m, :sex).p ≈ row(m, "sexFemale").p atol = 1e-10
    end

    @testset "design df is preserved under missingness" begin
        m = svyglm(des, :htn, [:sodium_1000, :alcohol_heavy]; refs = REFS)
        @test m.df_design == 30
        @test dof_residual(m) == 30 + 1 - 3
        @test nobs(m) < 7000
    end

    @testset "design matrix construction" begin
        X, nms, termof = designmatrix(df, [:age, :sex]; refs = REFS)
        @test nms == ["(Intercept)", "age", "sexFemale"]
        @test all(X[:, 1] .== 1)
        @test termof == [Symbol("(Intercept)"), :age, :sex]
        @test !any(occursin("sexMale", n) for n in nms)

        # six race levels -> five dummies, reference excluded
        _, rnms, _ = designmatrix(df, [:race_eth]; refs = REFS)
        @test length(rnms) == 6                       # intercept + 5
        @test !any(occursin("Mexican American", n) for n in rnms)
        @test "race_ethOther/Multiracial" in rnms
    end

    @testset "Gaussian family reduces to weighted least squares" begin
        m = svyglm(des, :age, [:sodium_1000]; family = Gaussian(), refs = REFS)
        @test m.converged
        @test "Coef" in names(coeftable(m))            # not exponentiated
    end

    @testset "SurveyGLM implements the StatsAPI interface" begin
        m = svyglm(des, :htn, [:sodium_1000, :age]; refs = REFS)
        @test length(coef(m)) == 3
        @test size(vcov(m)) == (3, 3)
        @test stderror(m) ≈ sqrt.(diag(vcov(m)))
        @test dof(m) == 3
        @test dof_residual(m) == 30 + 1 - 3
        @test response(m) == :htn
        @test size(modelmatrix(m), 2) == 3
        @test coefnames(m)[1] == "(Intercept)"
    end

end
