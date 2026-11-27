using ComplexSurvey
using DataFrames
using CSV
using StatsAPI
using Test

# Ground truth: R survey 4.5, sandbox/14_lonely_psu_ground_truth.R.
# The NHANES fixture with PSU 2 dropped from strata 120, 130 and 140, leaving
# three single-PSU strata (57 PSUs, 30 strata, degf 27). Every estimator is
# compared under each of R's survey.lonely.psu settings.

let
    d0 = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"), DataFrame;
                  missingstring = ["NA", ""])
    d0.WTMEC4YR = d0.WTMEC2YR ./ 2
    global LP_DF = d0[.!(in.(d0.SDMVSTRA, Ref((120, 130, 140))) .& (d0.SDMVPSU .== 2)), :]
end

const LP_REF = CSV.read(joinpath(@__DIR__, "data", "lonely_psu_reference.csv"),
                        DataFrame; missingstring = ["NA", ""])

lp_ref(opt, qty, term) = only(LP_REF[(LP_REF.option .== opt) .&
                                     (LP_REF.quantity .== qty) .&
                                     (coalesce.(LP_REF.term, "") .== term), :])

lp_design(opt) = SurveyDesign(LP_DF; strata = :SDMVSTRA, psu = :SDMVPSU,
                              weights = :WTMEC4YR, lonely_psu = opt)

@testset "lonely PSU" begin

    @testset "construction" begin
        # R's default: refuse. The message must name the way out.
        @test lp_ref("fail", "errors", "").estimate == 1
        err = try lp_design(:fail); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("lonely_psu", err.msg) && occursin("120", err.msg)
        @test_throws ArgumentError SurveyDesign(LP_DF; strata = :SDMVSTRA,
            psu = :SDMVPSU, weights = :WTMEC4YR)            # default is :fail
        @test_throws ArgumentError lp_design(:bogus)

        des = lp_design(:adjust)
        @test des.npsu == 57 && des.nstrata == 30
        @test degf(des) == 27
        @test nsingleton(des) == 3
        @test occursin("single-PSU strata: 3", sprint(show, des))

        # a design with no lonely strata does not care about the setting
        full = CSV.read(joinpath(@__DIR__, "data", "nhanes_analytic.csv"),
                        DataFrame; missingstring = ["NA", ""])
        full.WTMEC4YR = full.WTMEC2YR ./ 2
        ses = [stderror(svymean(SurveyDesign(full; strata = :SDMVSTRA,
                   psu = :SDMVPSU, weights = :WTMEC4YR, lonely_psu = o), :bmi))
               for o in (:fail, :certainty, :adjust, :average)]
        @test all(≈(ses[1]; rtol = 1e-14), ses)
    end

    for opt in ("certainty", "remove", "adjust", "average")
        @testset "$opt" begin
            des = lp_design(Symbol(opt))

            m = svymean(des, :bmi); r = lp_ref(opt, "svymean", "bmi")
            @test estimate(m) ≈ r.estimate rtol = 1e-10
            @test stderror(m) ≈ r.se rtol = 1e-8

            t = svytotal(des, :htn); r = lp_ref(opt, "svytotal", "htn")
            @test estimate(t) ≈ r.estimate rtol = 1e-10
            @test stderror(t) ≈ r.se rtol = 1e-8

            c = svymean(des, :race_eth)
            for (lv, est, se) in zip(c.levels, estimate(c), stderror(c))
                r = lp_ref(opt, "svymean_cat", string(lv))
                @test est ≈ r.estimate rtol = 1e-10
                @test se ≈ r.se rtol = 1e-8
            end

            f = svymean(des, :bmi; domain = LP_DF.sex .== "Female")
            r = lp_ref(opt, "domain_female", "bmi")
            @test estimate(f) ≈ r.estimate rtol = 1e-10
            @test stderror(f) ≈ r.se rtol = 1e-8

            by = svyby(des, :bmi, :sex)
            for row in eachrow(by)
                r = lp_ref(opt, "svyby_sex", string(row.sex))
                @test row.estimate ≈ r.estimate rtol = 1e-10
                @test row.se ≈ r.se rtol = 1e-8
            end

            g = svyglm(des, :htn, [:age, :bmi])
            for (nm, b, se) in zip(coefnames(g), coef(g), stderror(g))
                r = lp_ref(opt, "svyglm", nm)
                @test b ≈ r.estimate rtol = 1e-7
                @test se ≈ r.se rtol = 1e-6
            end
        end
    end

    @testset "certainty and remove agree, adjust/average are larger" begin
        se(o) = stderror(svymean(lp_design(o), :bmi))
        @test se(:certainty) == se(:remove)
        @test se(:adjust) > se(:certainty)
        @test se(:average) > se(:certainty)
    end
end
