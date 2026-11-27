using ComplexSurvey
using DataFrames
using CSV
using CategoricalArrays
using LinearAlgebra
using StatsAPI
using Statistics
using Test

# Ground truth: R survey 4.5, sandbox/18_km_olr_cal_ground_truth.R -- svykm,
# svyolr, postStratify, rake and calibrate on the NHANES fixtures, Taylor and
# JKn. The JKn designs here come from as_replicate, which reproduces R's
# as.svrepdesign(type = "JKn") exactly (tested in test_replicate.jl).

const KC_DIR = joinpath(@__DIR__, "data")
const KC_REF = CSV.read(joinpath(KC_DIR, "km_olr_cal_reference.csv"), DataFrame;
                        missingstring = ["NA", ""])
kc(dn, qty) = KC_REF[(KC_REF.design .== dn) .& (KC_REF.quantity .== qty), :]
kc(dn, qty, term) = only(KC_REF[(KC_REF.design .== dn) .& (KC_REF.quantity .== qty) .&
                                (string.(coalesce.(KC_REF.term, "")) .== term), :])

let
    d = CSV.read(joinpath(KC_DIR, "nhanes_analytic.csv"), DataFrame; missingstring = ["NA", ""])
    d.WTMEC4YR = d.WTMEC2YR ./ 2
    d.bmi_cat = categorical(d.bmi_cat; levels = ["Underweight", "Normal", "Overweight", "Obese"],
                            ordered = true)
    global KC_DF = d
    global KC_DES = SurveyDesign(d; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
    m = CSV.read(joinpath(KC_DIR, "nhanes_mortality.csv"), DataFrame; missingstring = ["NA", ""])
    global KC_MORT = m
    global KC_DESM = SurveyDesign(m; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
end

@testset "svykm, svyolr, calibration" begin
    des = KC_DES; df = KC_DF; desm = KC_DESM

    @testset "svykm" begin
        k0 = svykm(desm, :time, :event)
        @test k0.time ≈ kc("taylor", "km_plain_time").estimate
        @test k0.surv ≈ kc("taylor", "km_plain_surv").estimate rtol = 1e-12
        @test k0.varlog === nothing

        for (dn, qty, curve) in (
                ("taylor", "km_se", svykm(desm, :time, :event; se = true)),
                ("taylor", "km_se_female",
                 svykm(desm, :time, :event; se = true, domain = KC_MORT.sex .== "Female")),
                ("JKn", "km_se", svykm(as_replicate(desm), :time, :event; se = true)))
            @test curve.time == kc(dn, "$(qty)_time").estimate
            @test curve.surv ≈ kc(dn, "$(qty)_surv").estimate rtol = 1e-12
            @test curve.varlog ≈ kc(dn, "$(qty)_varlog").estimate rtol = 1e-8
        end

        k1 = svykm(desm, :time, :event; se = true)
        ci = confint(k1, [24, 48]); r = kc("taylor", "km_confint")
        @test ci[:, 1] ≈ r.estimate rtol = 1e-10
        @test ci[:, 2] ≈ r.se rtol = 1e-10
        q, qci = quantile(k1, [0.99, 0.98]; ci = true)
        @test q == kc("taylor", "km_quantile").estimate
        r = kc("taylor", "km_quantile_ci")
        @test qci[:, 1] == r.estimate && qci[:, 2] == r.se

        byk = svykm(desm, :time, :event; se = true, by = :sex)
        @test first.(byk) == ["Female", "Male"]
        @test last(byk[1]).varlog ≈ kc("taylor", "km_se_female_varlog").estimate rtol = 1e-8
    end

    @testset "svyolr" begin
        for (qty, y, terms) in (("olr_educ", :education, [:age, :sex]),
                                ("olr_bmi", :bmi_cat, [:age, :sex, :htn]))
            m = svyolr(des, y, terms)
            for (nm, b, se) in zip(coefnames(m), coef(m), stderror(m))
                # R with its optimiser tightened. Even so, svyolr's BFGS on the
                # raw (unnormalised) weights stops ~1e-6 short on the small age
                # slope; polr on normalised weights (the JKn reference below)
                # agrees with this fit to 5e-8, so the slack is R's
                r = kc("taylor", qty, nm)
                @test b ≈ r.estimate rtol = 1e-5
                @test se ≈ r.se rtol = 1e-5
                r0 = kc("taylor", "$(qty)_default", nm)   # R's default output
                @test b ≈ r0.estimate rtol = 1e-3
                @test se ≈ r0.se rtol = 1e-3
            end
            @test dof_residual(m) == kc("taylor", "$(qty)_df", "").estimate
        end
        mr = svyolr(as_replicate(des), :education, [:age, :sex])
        for (nm, b, se) in zip(coefnames(mr), coef(mr), stderror(mr))
            r = kc("JKn", "olr_educ", nm)
            @test b ≈ r.estimate rtol = 1e-6
            @test se ≈ r.se rtol = 1e-5
            # R's own replicate svyolr, if it ran (it refits with polr's
            # default optimiser, so only roughly)
            d0 = kc("JKn", "olr_educ_default")
            nrow(d0) > 0 && @test se ≈ only(d0[string.(d0.term) .== nm, :]).se rtol = 1e-2
        end
        @test_throws ErrorException svyolr(des, :sex, [:age])     # two levels
    end

    @testset "calibration" begin
        pop = CSV.read(joinpath(KC_DIR, "cal_population.csv"), DataFrame)
        tab(t, col) = (p = pop[pop.table .== t, :]; DataFrame(col => p.level, :Freq => p.total))
        pop_age = tab("age", :age_grp); pop_sex = tab("sex", :sex); pop_race = tab("race", :race_eth)
        cp = pop[pop.table .== "cal", :]
        caltot = Dict(cp.level .=> cp.total)

        for (base, D) in (("taylor", des), ("JKn", as_replicate(des)))
            designs = (
                "poststrat"  => postStratify(D, :age_grp, pop_age),
                "rake"       => rake(D, [:sex, :race_eth], [pop_sex, pop_race]),
                "cal_linear" => calibrate(D, [:age_grp, :sex], caltot),
                "cal_raking" => calibrate(D, [:age_grp, :sex], caltot; calfun = :raking),
                "cal_logit"  => calibrate(D, [:age_grp, :sex], caltot; calfun = :logit,
                                          bounds = (0.4, 2.5)),
            )
            for (kind, cd) in designs
                dn = "$base:$kind"
                @testset "$dn" begin
                    w = cd.weights
                    @test sum(w) ≈ kc(dn, "weights_sum", "").estimate rtol = 1e-10
                    @test sum(abs2, w) ≈ kc(dn, "weights_ss", "").estimate rtol = 1e-8
                    @test w[1:5] ≈ kc(dn, "weights_head").estimate rtol = 1e-8
                    @test degf(cd) == kc(dn, "degf", "").estimate

                    for (qty, e) in (("mean_htn", svymean(cd, :htn)),
                                     ("total_htn", svytotal(cd, :htn)),
                                     ("mean_bmi", svymean(cd, :bmi)),
                                     ("mean_bmi_female",
                                      svymean(cd, :bmi; domain = df.sex .== "Female")))
                        r = only(kc(dn, qty))
                        @test estimate(e) ≈ r.estimate rtol = 1e-9
                        @test stderror(e) ≈ r.se rtol = 1e-7
                    end
                    c = svymean(cd, :race_eth)
                    for (lv, est, se) in zip(c.levels, estimate(c), stderror(c))
                        r = kc(dn, "mean_race", string(lv))
                        @test est ≈ r.estimate rtol = 1e-9
                        if r.se < 1e-10
                            # race is a raking margin: fixed at the population
                            # proportions, so R's SE is rounding noise
                            @test se < 1e-8
                        else
                            @test se ≈ r.se rtol = 1e-7
                        end
                    end
                    g = svyglm(cd, :htn, [:age, :sex])
                    for (nm, b, se) in zip(coefnames(g), coef(g), stderror(g))
                        r = kc(dn, "glm", nm)
                        @test b ≈ r.estimate rtol = 1e-6
                        @test se ≈ r.se rtol = 1e-6
                    end
                end
            end
        end

        # calibrated totals hit the population totals
        cd = calibrate(des, [:age_grp, :sex], caltot; calfun = :raking)
        @test estimate(svytotal(cd, :htn)) > 0
        @test sum(cd.weights) ≈ caltot["(Intercept)"] rtol = 1e-8
        @test occursin("calibrate", sprint(show, cd))
        @test_throws ErrorException calibrate(des, [:age_grp], Dict("(Intercept)" => 1.0))
        @test_throws ErrorException calibrate(des, [:sex], caltot; calfun = :logit)
    end
end
