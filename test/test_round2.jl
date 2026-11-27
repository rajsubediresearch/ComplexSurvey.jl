using ComplexSurvey
using DataFrames
using CSV
using LinearAlgebra
using StatsAPI
using Test

# Ground truth: R survey 4.5, sandbox/15_round2_ground_truth.R, on the
# package's NHANES fixture.

let
    d = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"), DataFrame;
                 missingstring = ["NA", ""])
    d.WTMEC4YR = d.WTMEC2YR ./ 2
    global R2_DF = d
    global R2_DES = SurveyDesign(d; strata = :SDMVSTRA, psu = :SDMVPSU,
                                 weights = :WTMEC4YR)
end

const R2_REF = CSV.read(joinpath(@__DIR__, "data", "round2_reference.csv"),
                        DataFrame; missingstring = ["NA", ""])

r2(qty) = R2_REF[R2_REF.quantity .== qty, :]
r2(qty, term) = only(R2_REF[(R2_REF.quantity .== qty) .&
                            (string.(R2_REF.term) .== term), :])

@testset "round 2" begin
    des = R2_DES; df = R2_DF

    @testset "svyratio" begin
        e = svyratio(des, :sodium_mg, :bmi); r = r2("svyratio", "sodium_mg/bmi")
        @test estimate(e) ≈ r.estimate rtol = 1e-10
        @test stderror(e) ≈ r.se rtol = 1e-8
        @test nobs(e) == count(.!ismissing.(df.sodium_mg) .& .!ismissing.(df.bmi))

        e = svyratio(des, :htn => :age); r = r2("svyratio", "htn/age")
        @test estimate(e) ≈ r.estimate rtol = 1e-10
        @test stderror(e) ≈ r.se rtol = 1e-8

        e = svyratio(des, :sodium_mg, :bmi; domain = df.sex .== "Female")
        r = r2("svyratio_female", "sodium_mg/bmi")
        @test estimate(e) ≈ r.estimate rtol = 1e-10
        @test stderror(e) ≈ r.se rtol = 1e-8

        # the ratio of a 0/1 variable to a constant 1 is the mean
        d2 = copy(df); d2.one = ones(nrow(d2))
        des2 = SurveyDesign(d2; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
        @test estimate(svyratio(des2, :htn, :one)) ≈ estimate(svymean(des2, :htn)) rtol = 1e-12
        @test stderror(svyratio(des2, :htn, :one)) ≈ stderror(svymean(des2, :htn)) rtol = 1e-10
    end

    @testset "svycontrast" begin
        m = svymean(des, :race_eth)
        k = svycontrast(m, ["race_ethNon-Hispanic White" => 1,
                            "race_ethNon-Hispanic Black" => -1])
        r = r2("contrast_race", "White-Black")
        @test estimate(k) ≈ r.estimate rtol = 1e-10
        @test stderror(k) ≈ r.se rtol = 1e-8
        # by position, same thing (Julia's string levels sort as R's do)
        k2 = svycontrast(m, [0, 0, -1, 1, 0, 0])
        @test estimate(k2) ≈ estimate(k) && stderror(k2) ≈ stderror(k)

        km = svycontrast(m, ["white_black" => [0, 0, -1, 1, 0, 0],
                             "hisp_total"  => [1, 0, 0, 0, 1, 0]])
        @test km isa SurveyEstimates
        for (j, nm) in enumerate(["white_black", "hisp_total"])
            r = r2("contrast_race_multi", nm)
            @test estimate(km)[j] ≈ r.estimate rtol = 1e-10
            @test stderror(km)[j] ≈ r.se rtol = 1e-8
        end
        @test vcov(km)[1, 2] ≈ r2("contrast_race_multi_cov", "12").estimate rtol = 1e-7

        g = svyglm(des, :htn, [:age, :bmi, :sex])
        k = svycontrast(g, ["age" => 10, "bmi" => 5])
        r = r2("contrast_glm", "10age+5bmi")
        @test estimate(k) ≈ r.estimate rtol = 1e-7
        @test stderror(k) ≈ r.se rtol = 1e-6

        @test_throws ErrorException svycontrast(g, ["agee" => 1])
        @test_throws DimensionMismatch svycontrast(g, [1, 2])
    end

    @testset "svyby: two grouping variables" begin
        for (qty, f) in (("svyby_mean_2way", svymean), ("svyby_total_2way", svytotal))
            by = svyby(des, :htn, [:sex, :age_grp]; f = f)
            ref = r2(qty)
            labels = string.(by.sex, ".", by.age_grp)
            @test labels == string.(ref.term)          # R's row order
            @test by.estimate ≈ ref.estimate rtol = 1e-10
            @test by.se ≈ ref.se rtol = 1e-8
        end
        @test sum(svyby(des, :htn, [:sex, :age_grp]).n) == nobs(des)
    end

    @testset "svyby: quantiles and ratios" begin
        by = svyby(des, :bmi, :sex; f = svymedian)
        @test :p in propertynames(by) && !(:deff in propertynames(by))
        for row in eachrow(by)
            r = r2("svyby_median", string(row.sex))
            @test row.estimate ≈ r.estimate rtol = 1e-12
            @test row.se ≈ r.se rtol = 1e-8
        end
        q = svyby(des, :bmi, :sex;
                  f = (d, v; domain) -> svyquantile(d, v, [0.25, 0.75]; domain = domain))
        @test nrow(q) == 4 && q.p == [0.25, 0.75, 0.25, 0.75]

        by = svyby(des, :sodium_mg => :bmi, :sex; f = svyratio)
        for row in eachrow(by)
            r = r2("svyby_ratio", string(row.sex))
            @test row.estimate ≈ r.estimate rtol = 1e-10
            @test row.se ≈ r.se rtol = 1e-8
        end
    end

    @testset "svyby: joint covariance" begin
        j = svyby(des, :htn, :sex; covmat = true)
        @test j isa SurveyEstimates
        @test coefnames(j) == ["Female", "Male"]
        @test estimate(j) ≈ r2("joint_sex").estimate rtol = 1e-10
        @test stderror(j) ≈ r2("joint_sex").se rtol = 1e-8
        @test vcov(j)[1, 2] ≈ r2("joint_sex_cov", "12").estimate rtol = 1e-7
        @test vcov(j)[1, 2] != 0                    # what R's svyby leaves out

        k = svycontrast(j, ["Male" => 1, "Female" => -1])
        r = r2("joint_sex_diff", "Male-Female")
        @test estimate(k) ≈ r.estimate rtol = 1e-10
        @test stderror(k) ≈ r.se rtol = 1e-8
        # same as svyttest, which gets there through a regression
        @test stderror(k) ≈ svyttest(des, :htn, :sex).se rtol = 1e-8

        ja = svyby(des, :htn, :age_grp; covmat = true)
        k = svycontrast(ja, ["80+" => 1, "20-39" => -1])
        r = r2("joint_age_diff", "80+ - 20-39")
        @test estimate(k) ≈ r.estimate rtol = 1e-10
        @test stderror(k) ≈ r.se rtol = 1e-8

        # diagonal agrees with the ordinary table
        t = svyby(des, :htn, :age_grp)
        @test stderror(ja) ≈ t.se rtol = 1e-10

        jr = svyby(des, :sodium_mg => :bmi, :sex; f = svyratio, covmat = true)
        @test stderror(jr) ≈ r2("svyby_ratio").se rtol = 1e-8
        @test_throws ErrorException svyby(des, :bmi, :sex; f = svymedian, covmat = true)
    end

    @testset "svypredmeans" begin
        cases = (
            ("predmeans_logit", svypredmeans(des, :htn, [:age, :sex], :race_eth)),
            ("predmeans_gauss", svypredmeans(des, :bmi, [:age, :sex], :race_eth;
                                             family = Gaussian())),
            ("predmeans_pois",  svypredmeans(des, :htn, [:age, :race_eth], :sex;
                                             family = Poisson())),
        )
        for (qty, pm) in cases
            @testset "$qty" begin
                for (lv, est, se) in zip(coefnames(pm), estimate(pm), stderror(pm))
                    r = r2(qty, lv)
                    # R's IRLS stops at a deviance change of 1e-8, ours at
                    # 1e-10 on the coefficients, so model-based quantities
                    # agree to about six digits rather than ten
                    @test est ≈ r.estimate rtol = 1e-6
                    @test se ≈ r.se rtol = 1e-5
                end
            end
        end

        pm = svypredmeans(des, :htn, [:age, :sex], :race_eth)
        @test nobs(pm) == nobs(des)
        # bmi is missing for some rows: average over the fitted rows only
        pg = svypredmeans(des, :bmi, [:age, :sex], :race_eth; family = Gaussian())
        @test nobs(pg) == count(.!ismissing.(df.bmi))
        k = svycontrast(pm, ["Non-Hispanic Black" => 1, "Non-Hispanic White" => -1])
        @test estimate(k) > 0

        @test_throws ErrorException svypredmeans(des, :htn, [:age, :race_eth], :race_eth)
        @test_throws ErrorException svypredmeans(des, :htn, [:sex], :age)
    end
end
