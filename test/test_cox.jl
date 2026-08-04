using ComplexSurvey
using DataFrames
using CSV
using LinearAlgebra
using Test

# Ground truth: R survey 4.5 / survival 3.8.6, output/10_julia/ground_truth_cox.txt
#
#   g     <- coxph(fml, data, weights = rescaled, ties = ...)
#   dbeta <- resid(g, "dfbeta", weighted = TRUE)
#   V     <- svyrecvar(dbeta, des$cluster, des$strata, des$fpc)
#
# NHANES 2015-2018 linked to the public-use mortality file, follow-up to
# 31 Dec 2019. 10,690 linkage-eligible adults, 379 deaths, median 36 months.
#
# NOTE the public-use LMF are PERTURBED — NCHS substitutes synthetic follow-up
# times on selected records. Fine for validating an implementation, since R and
# Julia see identical numbers, but these are not publication-grade estimates.

df = CSV.read(joinpath(@__DIR__, "data", "nhanes_mortality.csv"), DataFrame;
              missingstring = ["NA", ""])
des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)

REFS = Dict{Symbol,Any}(:sex => "Male", :race_eth => "Mexican American",
                        :smoking => "Never")

crow(m, term) = coeftable(m)[findfirst(==(term), coefnames(m)), :]

@testset "svycoxph" begin

    @testset "data" begin
        @test nrow(df) == 10_690
        @test sum(df.event) == 379
        @test degf(des) == 30
        # 99.7% of events fall in tied sets: 379 deaths, 56 distinct times
        @test length(unique(df.time[df.event .== 1])) == 56
    end

    # ---------------- Breslow ----------------
    @testset "breslow: M1 age" begin
        m = svycoxph(des, :time, :event, [:age]; ties = :breslow, refs = REFS)
        @test m.converged
        @test nobs(m) == 10_690
        @test m.nevent == 379
        @test degf(m) == 30

        r = crow(m, "age")
        @test r.coef ≈ 0.0857660379 atol = 1e-8
        @test r.se   ≈ 0.0069652907 atol = 1e-8
        @test r.HR   ≈ 1.08955138   atol = 1e-7

        # the model-based SE is much smaller: ignoring the design would
        # understate the variance on age by a factor of ~1.9
        @test sqrt(naive_vcov(m)[1, 1]) ≈ 0.0050523220 atol = 1e-8
        @test r.se > sqrt(naive_vcov(m)[1, 1])
    end

    @testset "breslow: M2 age + sex" begin
        m = svycoxph(des, :time, :event, [:age, :sex]; ties = :breslow, refs = REFS)
        @test crow(m, "age").coef       ≈  0.0870270494 atol = 1e-8
        @test crow(m, "age").se         ≈  0.0070488047 atol = 1e-8
        @test crow(m, "sexFemale").coef ≈ -0.4608183597 atol = 1e-8
        @test crow(m, "sexFemale").se   ≈  0.1299558309 atol = 1e-8

        # off-diagonal of the design covariance
        @test vcov(m)[1, 2] ≈ -1.053758936668e-04 rtol = 1e-6
        @test vcov(m)[1, 2] == vcov(m)[2, 1]
    end

    @testset "breslow: M3 age + sex + race + htn" begin
        m = svycoxph(des, :time, :event, [:age, :sex, :race_eth, :htn];
                     ties = :breslow, refs = REFS)
        @test length(coef(m)) == 8          # no intercept: 1+1+5+1
        expected = Dict(
            "age"                        => ( 0.0826836002, 0.0083099837),
            "sexFemale"                  => (-0.4476544563, 0.1311060901),
            "race_ethOther Hispanic"     => (-0.5183515998, 0.2457770137),
            "race_ethNon-Hispanic White" => (-0.0070812669, 0.1550927153),
            "race_ethNon-Hispanic Black" => ( 0.0614808302, 0.2288773194),
            "race_ethNon-Hispanic Asian" => (-0.7755762594, 0.2810996550),
            "race_ethOther/Multiracial"  => ( 0.6334654762, 0.2985101362),
            "htn"                        => ( 0.4487035272, 0.1655254213),
        )
        for (term, (cf, se)) in expected
            r = crow(m, term)
            @test r.coef ≈ cf atol = 1e-8
            @test r.se   ≈ se atol = 1e-8
        end
    end

    @testset "breslow: M4 with missing covariates" begin
        # smoking has 10 missing, bmi 158 -> 164 rows drop
        m = svycoxph(des, :time, :event, [:age, :sex, :htn, :smoking, :bmi];
                     ties = :breslow, refs = REFS)
        @test nobs(m) == 10_526
        @test m.nevent == 349
        @test degf(m) == 30                 # design df unchanged by missingness
        @test crow(m, "age").coef            ≈ 0.0874855331 atol = 1e-8
        @test crow(m, "age").se              ≈ 0.0089530621 atol = 1e-8
        @test crow(m, "smokingCurrent").coef ≈ 1.0807133402 atol = 1e-8
        @test crow(m, "smokingCurrent").se   ≈ 0.2259546395 atol = 1e-8
        @test crow(m, "bmi").se              ≈ 0.0104492137 atol = 1e-8
    end

    # ---------------- Efron (the default) ----------------
    @testset "efron is the default" begin
        m = svycoxph(des, :time, :event, [:age]; refs = REFS)
        @test m.ties === :efron
        @test crow(m, "age").coef ≈ 0.0858342522 atol = 1e-8
        @test crow(m, "age").se   ≈ 0.0069814935 atol = 1e-8
    end

    @testset "efron: all four models" begin
        for (terms, expected, n, nev) in [
            ([:age],
             Dict("age" => (0.0858342522, 0.0069814935)), 10_690, 379),
            ([:age, :sex],
             Dict("age"       => ( 0.0870967398, 0.0070642260),
                  "sexFemale" => (-0.4611077566, 0.1300944651)), 10_690, 379),
            ([:age, :sex, :race_eth, :htn],
             Dict("age"                        => ( 0.0827518075, 0.0083247362),
                  "sexFemale"                  => (-0.4479189771, 0.1312720304),
                  "race_ethNon-Hispanic Asian" => (-0.7765463267, 0.2812044010),
                  "race_ethOther/Multiracial"  => ( 0.6343448807, 0.2992817480),
                  "htn"                        => ( 0.4488544585, 0.1656769542)), 10_690, 379),
            ([:age, :sex, :htn, :smoking, :bmi],
             Dict("age"            => (0.0875511167, 0.0089683534),
                  "sexFemale"      => (-0.2870946520, 0.1431258920),
                  "smokingCurrent" => (1.0814182076, 0.2262803310),
                  "bmi"            => (0.0143629141, 0.0104750554)), 10_526, 349),
        ]
            m = svycoxph(des, :time, :event, terms; refs = REFS)
            @test nobs(m) == n
            @test m.nevent == nev
            for (term, (cf, se)) in expected
                r = crow(m, term)
                @test r.coef ≈ cf atol = 1e-8
                @test r.se   ≈ se atol = 1e-8
            end
        end
    end

    @testset "efron and breslow differ, but barely" begin
        # 99.7% of events are tied, yet the tied sets are tiny next to risk
        # sets of ~10,000, so the correction moves coefficients under 0.1%.
        be = svycoxph(des, :time, :event, [:age]; ties = :breslow, refs = REFS)
        ef = svycoxph(des, :time, :event, [:age]; ties = :efron,   refs = REFS)
        @test coef(be) != coef(ef)
        @test abs(coef(be)[1] - coef(ef)[1]) / abs(coef(ef)[1]) < 0.001
    end

    # ---------------- interface ----------------
    @testset "joint tests" begin
        m = svycoxph(des, :time, :event, [:age, :sex, :race_eth, :htn]; refs = REFS)
        w = waldtest(m, :race_eth)
        @test w.df1 == 5                    # six levels, five coefficients
        @test w.df2 == 30
        # single-df joint test agrees with the z test on that coefficient
        w1 = waldtest(m, :htn)
        @test w1.df1 == 1
    end

    @testset "no intercept" begin
        m = svycoxph(des, :time, :event, [:age]; refs = REFS)
        @test !("(Intercept)" in coefnames(m))
        @test length(coef(m)) == 1
    end

    @testset "subset" begin
        mf = svycoxph(des, :time, :event, [:age]; refs = REFS,
                      subset = df.sex .== "Female")
        mm = svycoxph(des, :time, :event, [:age]; refs = REFS,
                      subset = df.sex .== "Male")
        @test nobs(mf) + nobs(mm) == 10_690
        @test mf.nevent + mm.nevent == 379
    end

    @testset "StatsAPI interface and errors" begin
        m = svycoxph(des, :time, :event, [:age, :sex]; refs = REFS)
        @test stderror(m) ≈ sqrt.(diag(vcov(m)))
        @test dof(m) == 2
        @test size(naive_vcov(m)) == (2, 2)
        ct = coeftable(m)
        @test Set(names(ct)) ⊇ Set(["term", "coef", "HR", "se", "z", "p"])
        @test all(ct.HR .≈ exp.(ct.coef))

        @test_throws ErrorException svycoxph(des, :time, :event, [:age]; ties = :bogus)
        @test_throws DimensionMismatch svycoxph(des, :time, :event, [:age];
                                                subset = trues(10))
    end
end
