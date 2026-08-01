using ComplexSurvey
using DataFrames
using CSV
using Test

# Ground truth: R survey svyglm with interaction terms, fit on the
# complete-case subset (identical variable set, so n matches at 5,151).
# Source: output/07_subgroup/subgroup_results.xlsx, sheet "interaction_test"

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

@testset "interaction terms" begin

    @testset "sodium x sex" begin
        m = svyglm(des, :htn,
                   [:sodium_1000, :sex, (:sodium_1000, :sex),
                    :age, :race_eth, :education, :pir,
                    :smoking, :alcohol_heavy, :phys_active]; refs = REFS)
        @test m.converged
        @test nobs(m) == 5151
        @test dof_residual(m) == 30 + 1 - 16

        r = row(m, "sodium_1000:sexFemale")
        @test r.p ≈ 0.6517 atol = 1e-4       # R: 0.6517
        @test r.OR ≈ 1.0222 atol = 1e-3

        # single-df joint test must equal the t test on that coefficient
        w = waldtest(m, (:sodium_1000, :sex))
        @test w.df1 == 1
        @test w.p ≈ r.p atol = 1e-8
    end

    @testset "sodium x race_eth" begin
        m = svyglm(des, :htn,
                   [:sodium_1000, :race_eth, (:sodium_1000, :race_eth),
                    :age, :sex, :education, :pir,
                    :smoking, :alcohol_heavy, :phys_active]; refs = REFS)
        @test nobs(m) == 5151

        expected = Dict(
            "sodium_1000:race_ethOther Hispanic"     => 0.8788,
            "sodium_1000:race_ethNon-Hispanic White" => 0.2010,
            "sodium_1000:race_ethNon-Hispanic Black" => 0.4867,
            "sodium_1000:race_ethNon-Hispanic Asian" => 0.8733,
        )
        for (term, p) in expected
            @test row(m, term).p ≈ p atol = 1e-4
        end

        # the joint test -- 4 df, one question: does the association differ
        # by race at all? No individual p-value answers this.
        w = waldtest(m, (:sodium_1000, :race_eth))
        @test w.df1 == 4
        @test w.df2 == dof_residual(m)
        @test w.p > 0.05                      # no evidence of effect modification
    end

    @testset "term construction" begin
        X, nms, termof = designmatrix(df, [:sodium_1000, :sex, (:sodium_1000, :sex)];
                                      refs = REFS)
        @test nms == ["(Intercept)", "sodium_1000", "sexFemale", "sodium_1000:sexFemale"]
        @test termof[4] == Symbol("sodium_1000:sex")

        # the interaction column is literally the product of its parts
        @test X[:, 4] ≈ X[:, 2] .* X[:, 3]

        # a categorical x categorical interaction expands over both level sets
        _, nms2, _ = designmatrix(df, [(:sex, :education)]; refs = REFS)
        @test length(nms2) == 1 + 1 * 2       # intercept + 1 sex dummy x 2 edu dummies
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
        m = svyglm(des, :htn,
                   [:sodium_1000, :age, :sex, :race_eth, :education, :pir,
                    :smoking, :alcohol_heavy, :phys_active]; refs = REFS)

        # education and smoking together: 2 + 2 = 4 df
        w = waldtest(m, [:education, :smoking])
        @test w.df1 == 4
        @test w.df2 == dof_residual(m)

        # a joint test over one term equals the single-term call
        @test waldtest(m, [:race_eth]).F ≈ waldtest(m, :race_eth).F rtol = 1e-12

        @test_throws ErrorException waldtest(m, :not_a_term)
    end

    @testset "subset: stratified models" begin
        # R ground truth: output/07_subgroup/subgroup_results.xlsx, "stratified_ORs".
        # R built des_cc = subset(des, complete.cases(...)) FIRST, then subset by
        # stratum -- so the mask R's design carries is (complete cases AND stratum),
        # and its degf reflects both. Pass the same combined mask here.
        # Sex strata adjust for age (R's f3_formula); age strata drop age.
        # NOTE: R's f3_formula omits sex, so the age-stratified models are not
        # adjusted for sex. Reproduced as-is so the numbers compare.
        M3COV  = [:age, :sex, :race_eth, :education, :pir,
                  :smoking, :alcohol_heavy, :phys_active]
        sexcov = [:age, :race_eth, :education, :pir, :smoking, :alcohol_heavy, :phys_active]
        agecov = [:race_eth, :education, :pir, :smoking, :alcohol_heavy, :phys_active]

        cc = trues(nrow(df))
        for v in [:htn; :sodium_1000; M3COV]
            cc .&= .!ismissing.(df[!, v])
        end
        @test count(cc) == 5151
        @test degf(des, cc) == 30

        for (v, covs, lv, n, or, lo, hi, p, dfd) in [
            (:sex,     sexcov, "Male",   2624, 1.008, 0.959, 1.060, 0.7395, 30),
            (:sex,     sexcov, "Female", 2527, 1.070, 0.984, 1.164, 0.1075, 30),
            (:age_grp, agecov, "20-39",  1870, 1.023, 0.967, 1.082, 0.4022, 30),
            (:age_grp, agecov, "40-59",  1724, 1.127, 1.047, 1.213, 0.0031, 30),
            (:age_grp, agecov, "60-79",  1348, 1.031, 0.901, 1.180, 0.6405, 30),
            # 80+ leaves two strata with a single contributing PSU: degf 28, not 30.
            # Getting this wrong makes the interval ~1% too narrow.
            (:age_grp, agecov, "80+",     209, 0.897, 0.572, 1.406, 0.6157, 28),
        ]
            m = svyglm(des, :htn, [:sodium_1000; covs];
                       refs = REFS, subset = cc .& (df[!, v] .== lv))
            r = row(m, "sodium_1000")
            @test nobs(m)      == n
            @test m.df_design  == dfd
            @test r.OR      ≈ or atol = 1e-3
            @test r.ci_low  ≈ lo atol = 2e-3
            @test r.ci_high ≈ hi atol = 2e-3
            @test r.p       ≈ p  atol = 1e-3
        end

        # subsets partition the sample
        nm = nobs(svyglm(des, :htn, [:sodium_1000; sexcov]; refs = REFS,
                         subset = cc .& (df.sex .== "Male")))
        nf = nobs(svyglm(des, :htn, [:sodium_1000; sexcov]; refs = REFS,
                         subset = cc .& (df.sex .== "Female")))
        @test nm + nf == 5151

        @test_throws DimensionMismatch svyglm(des, :htn, [:sodium_1000];
                                              subset = trues(10))
    end

    @testset "degf is subset-aware but not missingness-aware" begin
        # missingness alone must NOT change the design df -- the rows never
        # leave the design, matching R
        m = svyglm(des, :htn, [:sodium_1000, :alcohol_heavy]; refs = REFS)
        @test m.df_design == 30
        @test nobs(m) < 7000

        # an explicit subset does change it, once a stratum runs out of PSUs
        tiny = df.age .>= 80
        @test degf(des, tiny) <= 30
        @test degf(des, trues(nrow(df))) == 30

        # domain estimates carry the same rule
        e = svymean(des, :htn; domain = df.sex .== "Female")
        @test dof(e) == degf(des, df.sex .== "Female")

        @test_throws DimensionMismatch degf(des, trues(10))
    end
end
