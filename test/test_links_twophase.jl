using ComplexSurvey
using DataFrames
using CSV
using LinearAlgebra
using StatsAPI
using Test

# Ground truth: R survey 4.5, sandbox/19_links_twophase_ground_truth.R --
# svyolr link functions on NHANES (Taylor and JKn), and two-phase designs on
# the survival package's nwtco data: the classic case-cohort sample, a
# stratified validation subsample, and phase-2 calibration to phase-1 totals.

const LT_DIR = joinpath(@__DIR__, "data")
const LT_REF = CSV.read(joinpath(LT_DIR, "links_twophase_reference.csv"), DataFrame;
                        missingstring = ["NA", ""])
lt(dn, qty) = LT_REF[(LT_REF.design .== dn) .& (LT_REF.quantity .== qty), :]
lt(dn, qty, term) = only(LT_REF[(LT_REF.design .== dn) .& (LT_REF.quantity .== qty) .&
                                (string.(coalesce.(LT_REF.term, "")) .== term), :])

let
    d = CSV.read(joinpath(LT_DIR, "nhanes_analytic.csv"), DataFrame; missingstring = ["NA", ""])
    d.WTMEC4YR = d.WTMEC2YR ./ 2
    global LT_DES = SurveyDesign(d; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
    nw = CSV.read(joinpath(LT_DIR, "nwtco_twophase.csv"), DataFrame)
    for c in (:stage_c, :histol_c, :instit_c)
        nw[!, c] = string.(nw[!, c])
    end
    global LT_NW = nw
end

@testset "svyolr links and two-phase designs" begin
    @testset "svyolr links" begin
        des = LT_DES
        # R's Taylor "cloglog" is the log-log link (pgumbel) -- polr's :loglog
        # MASS::polr puts the outer cut-points at +-100; only the heavy-tailed
        # cauchit notices, so R's cauchit is reproduced with bound = 100
        for (rname, jmethod, bnd) in (("olr_probit", :probit, Inf),
                                      ("olr_cauchit", :cauchit, 100.0),
                                      ("olr_cloglog", :loglog, Inf))
            m = svyolr(des, :education, [:age, :sex]; method = jmethod, bound = bnd)
            @test m.method == jmethod
            for (nm, b, se) in zip(coefnames(m), coef(m), stderror(m))
                r = lt("taylor", rname, nm)
                @test b ≈ r.estimate rtol = 1e-5
                @test se ≈ r.se rtol = 1e-5
            end
        end
        jk = as_replicate(des)
        for jmethod in (:cloglog, :probit)
            m = svyolr(jk, :education, [:age, :sex]; method = jmethod)
            for (nm, b, se) in zip(coefnames(m), coef(m), stderror(m))
                r = lt("JKn", "olr_$jmethod", nm)
                @test b ≈ r.estimate rtol = 1e-6
                @test se ≈ r.se rtol = 1e-5
            end
        end
        # the bound is the whole cauchit difference: by default the fit moves
        # by more than half a percent, while for probit it changes nothing
        c_true = coef(svyolr(des, :education, [:age, :sex]; method = :cauchit))
        c_r    = coef(svyolr(des, :education, [:age, :sex]; method = :cauchit, bound = 100.0))
        @test maximum(abs.(c_true ./ c_r .- 1)) > 5e-3
        @test coef(svyolr(des, :education, [:age, :sex]; method = :probit, bound = 100.0)) ≈
              coef(svyolr(des, :education, [:age, :sex]; method = :probit)) rtol = 1e-10

        # the true cloglog on the Taylor design has the polr estimates too
        mt = svyolr(des, :education, [:age, :sex]; method = :cloglog)
        @test coef(mt) ≈ lt("JKn", "olr_cloglog").estimate rtol = 1e-6

        # exact derivatives: the analytic Hessian matches a finite difference
        # of the analytic gradient, for every link
        X = Float64.(hcat(LT_DES.data.age, LT_DES.data.sex .== "Male"))
        ok = .!ismissing.(LT_DES.data.education)
        lev = ["< High school", "High school/GED", "Some college+"]
        yi = [ok[i] ? findfirst(==(LT_DES.data.education[i]), lev) : 1 for i in eachindex(ok)]
        w = LT_DES.weights .* ok ./ 1e4
        theta = [-0.004, -0.2, -2.2, -0.85]
        for m in ComplexSurvey.OLR_METHODS
            _, g, H, _ = ComplexSurvey._olr_derivs(X, yi, w, theta, 2, 2; method = m)
            Hfd = similar(H)
            for j in 1:4
                h = 1e-6 * max(1, abs(theta[j]))
                tp = copy(theta); tp[j] += h; tm = copy(theta); tm[j] -= h
                gp = ComplexSurvey._olr_derivs(X, yi, w, tp, 2, 2; method = m)[2]
                gm = ComplexSurvey._olr_derivs(X, yi, w, tm, 2, 2; method = m)[2]
                Hfd[:, j] = (gp .- gm) ./ (2h)
            end
            @test H ≈ Hfd rtol = 1e-5
        end
        @test_throws ArgumentError svyolr(des, :education, [:age]; method = :logit)
    end

    @testset "two-phase" begin
        nw = LT_NW
        dcc  = TwoPhaseDesign(nw; subset = :cc, strata = :rel)
        dval = TwoPhaseDesign(nw; subset = :val, strata = :strat)
        calterms = [:stage_c, :histol_c, :instit_c]
        designs = ("cc" => dcc, "val" => dval,
                   "cc_cal_linear" => calibrate(dcc, calterms),
                   "cc_cal_raking" => calibrate(dcc, calterms; calfun = :raking))
        terms = [:stage_c, :histol_c, :age_yr]
        for (dn, D) in designs
            @testset "$dn" begin
                @test degf(D) == lt(dn, "degf", "").estimate
                @test sum(D.weights) ≈ lt(dn, "weights_sum", "").estimate rtol = 1e-10

                for (qty, e) in (("mean_age", svymean(D, :age_yr)),
                                 ("total_rel", svytotal(D, :rel)),
                                 ("ratio", svyratio(D, :edrel, :age_yr)))
                    r = only(lt(dn, qty))
                    @test estimate(e) ≈ r.estimate rtol = 1e-9
                    @test stderror(e) ≈ r.se rtol = 1e-7
                end
                s = svymean(D, :stage_c)
                for (lv, est, se) in zip(s.levels, estimate(s), stderror(s))
                    r = lt(dn, "mean_stage", string(lv))
                    @test est ≈ r.estimate rtol = 1e-9
                    @test se ≈ r.se rtol = 1e-7
                end
                g = svyglm(D, :rel, terms)
                for (nm, b, se) in zip(coefnames(g), coef(g), stderror(g))
                    r = lt(dn, "glm", nm)
                    @test b ≈ r.estimate rtol = 1e-6
                    @test se ≈ r.se rtol = 1e-6
                end
                @test dof_residual(g) == lt(dn, "glm_df", "").estimate
                cx = svycoxph(D, :edrel, :rel, terms)
                for (nm, b, se) in zip(coefnames(cx), coef(cx), stderror(cx))
                    r = lt(dn, "cox", nm)
                    @test b ≈ r.estimate rtol = 1e-6
                    @test se ≈ r.se rtol = 1e-6
                end
            end
        end

        @test occursin("TwoPhaseDesign", sprint(show, dcc))
        @test occursin("calibrated", sprint(show, last(designs[3])))
        @test_throws ErrorException postStratify(dcc, :stage_c, DataFrame())
        bad = copy(nw); bad.none = falses(nrow(bad)); bad.none[1] = true
        @test_throws ErrorException TwoPhaseDesign(bad; subset = :none, strata = :rel)
    end
end
