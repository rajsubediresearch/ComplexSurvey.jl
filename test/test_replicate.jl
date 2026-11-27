using ComplexSurvey
using DataFrames
using CSV
using LinearAlgebra
using StatsAPI
using Test

# Ground truth: R survey 4.5, sandbox/16_replicate_ground_truth.R. The NHANES
# fixture converted with as.svrepdesign() to JKn, JKn (mse = TRUE), JK1, BRR,
# Fay (rho = 0.3) and bootstrap weights. Replicate weights are rebuilt here
# from R's per-PSU multipliers, so the comparison is of the estimators, not of
# how the weights were generated.

const RW_DATA = joinpath(@__DIR__, "data")
const RW_MULT = CSV.read(joinpath(RW_DATA, "replicate_multipliers.csv"), DataFrame)
const RW_META = CSV.read(joinpath(RW_DATA, "replicate_meta.csv"), DataFrame)
const RW_REF  = CSV.read(joinpath(RW_DATA, "replicate_reference.csv"), DataFrame;
                         missingstring = ["NA", ""])

let
    d = CSV.read(joinpath(RW_DATA, "nhanes_analytic.csv"), DataFrame;
                 missingstring = ["NA", ""])
    d.WTMEC4YR = d.WTMEC2YR ./ 2
    global RW_DF = d
    m = CSV.read(joinpath(RW_DATA, "nhanes_mortality.csv"), DataFrame;
                 missingstring = ["NA", ""])
    global RW_MORT = m
end

function rw_design(name, data)
    mm = RW_MULT[RW_MULT.design .== name, :]
    meta = RW_META[RW_META.design .== name, :]
    R = nrow(meta)
    lookup = Dict((r.stratum, r.psu, r.replicate) => r.multiplier for r in eachrow(mm))
    w = Float64.(data.WTMEC4YR)
    A = [w[i] * lookup[(data.SDMVSTRA[i], data.SDMVPSU[i], r)]
         for i in 1:nrow(data), r in 1:R]
    type = Symbol(meta.type[1])
    kw = (; mse = meta.mse[1])
    type === :JKn && (kw = (; kw..., rscales = meta.rscale))
    type === :Fay && (kw = (; kw..., rho = 0.3))
    # R's as.svrepdesign bootstrap is Rao-Wu with n_h - 1 PSUs resampled per
    # stratum, so its scale is not svrepdesign's 1/(R-1) default; files that
    # ship bootstrap weights document theirs, and it is passed the same way
    type === :bootstrap && (kw = (; kw..., scale = meta.scale[1]))
    ReplicateDesign(data; weights = :WTMEC4YR, repweights = A, type = type, kw...)
end

rw_ref(dn, qty) = RW_REF[(RW_REF.design .== dn) .& (RW_REF.quantity .== qty), :]
rw_ref(dn, qty, term) = only(RW_REF[(RW_REF.design .== dn) .& (RW_REF.quantity .== qty) .&
                                    (string.(coalesce.(RW_REF.term, "")) .== term), :])

@testset "replicate weights" begin
    df = RW_DF
    for dn in ("JKn", "JKn_mse", "JK1", "BRR", "Fay", "boot")
        @testset "$dn" begin
            rd = rw_design(dn, df)
            meta = RW_META[RW_META.design .== dn, :]

            # the type-specific constants are derived, not passed (except JKn)
            @test rd.scale ≈ meta.scale[1] rtol = 1e-12
            @test rd.rscales ≈ meta.rscale rtol = 1e-12
            @test rd.mse == meta.mse[1]
            @test degf(rd) == meta.degf[1]

            m = svymean(rd, :bmi); r = rw_ref(dn, "svymean", "bmi")
            @test estimate(m) ≈ r.estimate rtol = 1e-10
            @test stderror(m) ≈ r.se rtol = 1e-8

            t = svytotal(rd, :htn); r = rw_ref(dn, "svytotal", "htn")
            @test estimate(t) ≈ r.estimate rtol = 1e-10
            @test stderror(t) ≈ r.se rtol = 1e-8

            c = svymean(rd, :race_eth)
            for (lv, est, se) in zip(c.levels, estimate(c), stderror(c))
                r = rw_ref(dn, "svymean_cat", string(lv))
                @test est ≈ r.estimate rtol = 1e-10
                @test se ≈ r.se rtol = 1e-8
            end

            k = svyratio(rd, :sodium_mg, :bmi); r = rw_ref(dn, "svyratio", "sodium_mg/bmi")
            @test estimate(k) ≈ r.estimate rtol = 1e-10
            @test stderror(k) ≈ r.se rtol = 1e-8

            fem = df.sex .== "Female"
            f = svymean(rd, :bmi; domain = fem); r = rw_ref(dn, "domain_female", "bmi")
            @test estimate(f) ≈ r.estimate rtol = 1e-10
            @test stderror(f) ≈ r.se rtol = 1e-8
            @test degf(rd, fem) == rw_ref(dn, "degf_female", "").estimate

            by = svyby(rd, :htn, [:sex, :age_grp]); ref = rw_ref(dn, "svyby_2way")
            @test string.(by.sex, ".", by.age_grp) == string.(ref.term)
            @test by.estimate ≈ ref.estimate rtol = 1e-10
            @test by.se ≈ ref.se rtol = 1e-8

            # replicates give R's svyby a real covariance between groups
            j = svyby(rd, :htn, :sex; covmat = true)
            @test vcov(j)[1, 2] ≈ rw_ref(dn, "svyby_cov", "Female-Male").estimate rtol = 1e-7
            kc = svycontrast(j, ["Male" => 1, "Female" => -1])
            r = rw_ref(dn, "svyby_diff", "Male-Female")
            @test estimate(kc) ≈ r.estimate rtol = 1e-10
            @test stderror(kc) ≈ r.se rtol = 1e-8

            q = svymedian(rd, :bmi); r = rw_ref(dn, "median", "bmi")
            @test estimate(q)[1] ≈ r.estimate rtol = 1e-12
            @test stderror(q)[1] ≈ r.se rtol = 1e-8
            r = rw_ref(dn, "median_ci", "bmi")
            @test q.ci_low[1] ≈ r.estimate rtol = 1e-12
            @test q.ci_high[1] ≈ r.se rtol = 1e-12

            g = svyglm(rd, :htn, [:age, :bmi, :sex])
            for (nm, b, se) in zip(coefnames(g), coef(g), stderror(g))
                r = rw_ref(dn, "glm_logit", nm)
                @test b ≈ r.estimate rtol = 1e-6
                # replicate refits stop by R's glm.fit rule, so SEs agree closely
                @test se ≈ r.se rtol = 1e-6
            end
            @test dof_residual(g) == rw_ref(dn, "glm_logit_df", "").estimate

            g2 = svyglm(rd, :bmi, [:age, :sex]; family = Gaussian())
            for (nm, b, se) in zip(coefnames(g2), coef(g2), stderror(g2))
                r = rw_ref(dn, "glm_gauss", nm)
                @test b ≈ r.estimate rtol = 1e-8
                @test se ≈ r.se rtol = 1e-6
            end

            for st in (:F, :Chisq, :Wald)
                cs = svychisq(rd, :htn, :education; statistic = st)
                r = rw_ref(dn, "chisq_$st", "stat")
                @test cs.stat ≈ r.estimate rtol = 1e-6
                @test cs.p ≈ r.se rtol = 1e-5
            end

            tt = svyttest(rd, :bmi, :sex); r = rw_ref(dn, "ttest", "Male-Female")
            @test tt.difference ≈ r.estimate rtol = 1e-10
            @test tt.se ≈ r.se rtol = 1e-8
            @test tt.df == rw_ref(dn, "ttest_df", "").estimate

            pm = svypredmeans(rd, :htn, [:age, :sex], :race_eth)
            for (lv, est, se) in zip(coefnames(pm), estimate(pm), stderror(pm))
                r = rw_ref(dn, "predmeans", lv)
                @test est ≈ r.estimate rtol = 1e-6
                @test se ≈ r.se rtol = 1e-4
            end
        end
    end

    @testset "as_replicate builds R's JKn" begin
        des = SurveyDesign(df; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
        jk = as_replicate(des)
        @test nreplicates(jk) == 60 && degf(jk) == 30
        @test stderror(svymean(jk, :bmi)) ≈ rw_ref("JKn", "svymean", "bmi").se rtol = 1e-8
        @test stderror(svytotal(jk, :htn)) ≈ rw_ref("JKn", "svytotal", "htn").se rtol = 1e-8
        # for a linear statistic the JKn variance is the Taylor variance
        @test stderror(svytotal(jk, :htn)) ≈ stderror(svytotal(des, :htn)) rtol = 1e-8
        @test_throws ErrorException as_replicate(des; type = :BRR)
    end

    @testset "Cox ($dn)" for dn in ("mort_JKn", "mort_BRR")
        rd = rw_design(dn, RW_MORT)
        for ties in (:efron, :breslow)
            cx = svycoxph(rd, :time, :event, [:age, :sex]; ties = ties)
            for (nm, b, se) in zip(coefnames(cx), coef(cx), stderror(cx))
                r = rw_ref(dn, "cox_$ties", nm)
                @test b ≈ r.estimate rtol = 1e-6
                @test se ≈ r.se rtol = 1e-4
            end
        end
    end

    @testset "constructor" begin
        rd = rw_design("BRR", df)
        @test_throws ArgumentError ReplicateDesign(df; weights = :WTMEC4YR,
            repweights = rd.repweights, type = :nonsense)
        @test_throws ErrorException ReplicateDesign(df; weights = :WTMEC4YR,
            repweights = rd.repweights, type = :Fay)               # needs rho
        @test_throws ErrorException ReplicateDesign(df; weights = :WTMEC4YR,
            repweights = rd.repweights, type = :JKn)               # needs rscales
        acs = ReplicateDesign(df; weights = :WTMEC4YR, repweights = rd.repweights,
                              type = :ACS)
        @test acs.mse && acs.scale ≈ 4 / nreplicates(rd)
        # columns by name and by Regex give the same design as the matrix
        d2 = copy(df)
        for r in 1:nreplicates(rd)
            d2[!, "RW$r"] = rd.repweights[:, r]
        end
        byname = ReplicateDesign(d2; weights = :WTMEC4YR, repweights = r"^RW\d+$", type = :BRR)
        @test byname.repweights == rd.repweights
        @test occursin("ReplicateDesign (BRR)", sprint(show, rd))
    end
end
