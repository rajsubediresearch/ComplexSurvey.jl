using ComplexSurvey
using DataFrames
using CSV
using LinearAlgebra
using Test

# Ground truth: R survey 4.5, output/10_julia/ground_truth_v040.txt
#   svymean(~v, des, na.rm = TRUE)
#   svyquantile(~v, des, quantiles = p, qrule = "math",
#               interval.type = "mean", na.rm = TRUE, ci = TRUE)

df = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"), DataFrame;
              missingstring = ["NA", ""])
df.WTMEC4YR = df.WTMEC2YR ./ 2
des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)

"Look up one level of a SurveyEstimates by its R-style label."
lvl(e, name) = findfirst(==(name), coefnames(e))

@testset "svymean on a categorical" begin

    @testset "race_eth" begin
        e = svymean(des, :race_eth)
        @test nobs(e) == 10_739
        @test dof(e) == 30
        @test length(estimate(e)) == 6
        @test size(vcov(e)) == (6, 6)

        expected = Dict(
            "race_ethMexican American"   => (0.0882660150, 0.0133523448),
            "race_ethOther Hispanic"     => (0.0669788471, 0.0074291838),
            "race_ethNon-Hispanic White" => (0.6304001905, 0.0232468828),
            "race_ethNon-Hispanic Black" => (0.1140207475, 0.0135073721),
            "race_ethNon-Hispanic Asian" => (0.0585297854, 0.0079267893),
            "race_ethOther/Multiracial"  => (0.0418044144, 0.0034549052),
        )
        for (name, (m, se)) in expected
            i = lvl(e, name)
            @test i !== nothing
            @test estimate(e)[i] ≈ m  atol = 1e-9
            @test stderror(e)[i] ≈ se atol = 1e-9
        end

        # proportions sum to one, exactly
        @test sum(estimate(e)) ≈ 1.0 atol = 1e-12

        # OFF-DIAGONALS. Levels of one variable are negatively correlated, and
        # a contrast between two of them needs these. Matching only the
        # diagonal would look fine and be wrong for any later comparison.
        V = vcov(e)
        i = lvl(e, "race_ethMexican American")
        j = lvl(e, "race_ethNon-Hispanic White")
        @test V[i, j] ≈ -1.475772299860e-04 rtol = 1e-6
        @test V[i, j] == V[j, i]
        # every row of the covariance sums to zero, since the proportions do
        @test all(abs.(sum(V, dims = 2)) .< 1e-15)
    end

    @testset "binary variables: variance is shared" begin
        # For a two-level factor both levels have the SAME SE and the
        # covariance is its exact negative.
        for (v, name1, m1, se1) in [
            (:sex,           "sexMale",                 0.4810270749, 0.0051632134),
            (:alcohol_heavy, "alcohol_heavyNon-heavy",  0.6638373173, 0.0124481959),
            (:phys_active,   "phys_activeInactive",     0.4940301765, 0.0100786331),
            (:insured,       "insuredInsured",          0.8651342076, 0.0115115961),
        ]
            e = svymean(des, v)
            i = lvl(e, name1)
            @test estimate(e)[i] ≈ m1  atol = 1e-9
            @test stderror(e)[i] ≈ se1 atol = 1e-9
            @test stderror(e)[1] ≈ stderror(e)[2] atol = 1e-12
            V = vcov(e)
            @test V[1, 2] ≈ -V[1, 1] atol = 1e-15
        end
    end

    @testset "other variables" begin
        for (v, n, name, m, se) in [
            (:education, 10724, "education< High school",   0.1292997945, 0.0092347227),
            (:bmi_cat,   10581, "bmi_catObese",             0.4125104559, 0.0116807355),
            (:smoking,   10729, "smokingNever",             0.5710668669, 0.0095500882),
            (:age_grp,   10739, "age_grp80+",               0.0463359479, 0.0035947677),
        ]
            e = svymean(des, v)
            @test nobs(e) == n
            i = lvl(e, name)
            @test estimate(e)[i] ≈ m  atol = 1e-9
            @test stderror(e)[i] ≈ se atol = 1e-9
            @test sum(estimate(e)) ≈ 1.0 atol = 1e-12
        end
    end

    @testset "interface" begin
        e = svymean(des, :education)
        tbl = DataFrame(e)
        @test nrow(tbl) == 3
        @test Set(names(tbl)) == Set(["level", "mean", "se", "ci_low", "ci_high", "deff"])

        lo, hi = confint(e)
        @test all(lo .< estimate(e) .< hi)
        llo, lhi = confint(e; method = :logit)
        @test all(0 .< llo .< lhi .< 1)

        @test stderror(e) ≈ sqrt.(diag(vcov(e)))

        # domain works, and the numeric method is untouched
        ed = svymean(des, :education; domain = df.sex .== "Female")
        @test nobs(ed) < nobs(e)
        @test svymean(des, :htn) isa SurveyEstimate      # still scalar
        @test svymean(des, :education) isa SurveyEstimates
    end
end

@testset "svyquantile" begin

    # (var, p, quantile, ci_low, ci_high, se)
    truth = [
        (:age, 0.10,   25.0,        25.0,        26.0,        0.24482532),
        (:age, 0.25,   33.0,        33.0,        34.0,        0.24482532),
        (:age, 0.50,   48.0,        47.0,        50.0,        0.73447595),
        (:age, 0.75,   61.0,        61.0,        63.0,        0.48965063),
        (:age, 0.90,   73.0,        72.0,        75.0,        0.73447595),
        (:bmi, 0.10,   21.8,        21.6,        22.1,        0.12241266),
        (:bmi, 0.25,   24.6,        24.3,        25.0,        0.17137772),
        (:bmi, 0.50,   28.5,        28.1,        29.0,        0.22034278),
        (:bmi, 0.75,   33.4,        32.9,        33.9,        0.24482532),
        (:bmi, 0.90,   38.9,        38.2,        39.6,        0.34275544),
        (:sodium_mg, 0.10, 1624.0,  1561.0,      1683.0,     29.86868858),
        (:sodium_mg, 0.25, 2311.0,  2250.0,      2369.0,     29.13421263),
        (:sodium_mg, 0.50, 3250.0,  3192.0,      3318.0,     30.84798985),
        (:sodium_mg, 0.75, 4400.0,  4318.0,      4503.0,     45.29268351),
        (:sodium_mg, 0.90, 5923.0,  5790.0,      6040.0,     61.20632906),
        (:pir, 0.10,    0.82,        0.76,        0.89,       0.03182729),
        (:pir, 0.25,    1.54,        1.44,        1.67,       0.05630982),
        (:pir, 0.50,    2.99,        2.79,        3.30,       0.12486091),
        (:mean_sbp, 0.25, 111.33333333, 110.66666667, 112.66666667, 0.48965063),
        (:mean_sbp, 0.50, 121.33333333, 120.66666667, 122.66666667, 0.48965063),
        (:mean_sbp, 0.90, 146.66666667, 145.33333333, 148.66666667, 0.81608439),
        (:mean_dbp, 0.50,  71.33333333,  70.66666667,  72.66666667, 0.48965063),
        (:mean_dbp, 0.75,  78.66666667,  78.00000000,  80.00000000, 0.48965063),
    ]

    @testset "$v @ p=$p" for (v, p, q, lo, hi, se) in truth
        r = svyquantile(des, v, p)
        @test estimate(r)[1] ≈ q  atol = 1e-7
        c = confint(r)
        @test c[1][1] ≈ lo atol = 1e-7
        @test c[2][1] ≈ hi atol = 1e-7
        @test stderror(r)[1] ≈ se atol = 1e-7
    end

    @testset "sample sizes and df" begin
        for (v, n) in [(:age, 10739), (:bmi, 10581), (:sodium_mg, 9759), (:pir, 9477)]
            r = svyquantile(des, v, 0.5)
            @test nobs(r) == n
            @test dof(r) == 30
        end
    end

    @testset "vectorised" begin
        r = svyquantile(des, :age, [0.25, 0.5, 0.75])
        @test length(estimate(r)) == 3
        @test estimate(r) ≈ [33.0, 48.0, 61.0]
        @test issorted(estimate(r))          # quantiles must be monotone in p
        @test nrow(DataFrame(r)) == 3
        @test svymedian(des, :age).quantile[1] == 48.0
    end

    @testset "domain: median age by sex" begin
        # R: subset(des, sex == lv) then svyquantile
        for (lv, q, lo, hi, se) in [("Male",   47.0, 46.0, 49.0, 0.73447595),
                                    ("Female", 48.0, 47.0, 50.0, 0.73447595)]
            r = svyquantile(des, :age, 0.5; domain = df.sex .== lv)
            @test estimate(r)[1] ≈ q atol = 1e-7
            @test confint(r)[1][1] ≈ lo atol = 1e-7
            @test confint(r)[2][1] ≈ hi atol = 1e-7
            @test stderror(r)[1] ≈ se atol = 1e-7
            @test dof(r) == 30
        end
    end

    @testset "degenerate intervals are correct, not broken" begin
        # CDC top-codes INDFMPIR at 5.00. Over a quarter of adults sit at the
        # cap, so the 75th and 90th percentiles ARE the cap and the Woodruff
        # interval has zero width. Pinned because it looks like a failure.
        r = svyquantile(des, :pir, [0.75, 0.90])
        @test all(estimate(r) .== 5.0)
        @test all(confint(r)[1] .== 5.0)
        @test all(confint(r)[2] .== 5.0)
        @test all(stderror(r) .== 0.0)

        # median of a 0/1 variable: prevalence is 50.8%, so the median is 1
        r = svyquantile(des, :htn, 0.5)
        @test estimate(r)[1] == 1.0
        @test confint(r)[1][1] == 1.0 && confint(r)[2][1] == 1.0

        # age is top-coded at 80; p = 0.99 lands on the cap
        r = svyquantile(des, :age, [0.01, 0.99])
        @test estimate(r) ≈ [20.0, 80.0]
        @test confint(r)[1] ≈ [20.0, 80.0]
        @test confint(r)[2] ≈ [21.0, 80.0]
    end

    @testset "errors" begin
        @test_throws ErrorException svyquantile(des, :age, 0.0)
        @test_throws ErrorException svyquantile(des, :age, 1.0)
        @test_throws ErrorException svyquantile(des, :age, -0.1)
        @test_throws ErrorException svyquantile(des, :race_eth, 0.5)   # not numeric
    end
end
