using ComplexSurvey
using DataFrames
using CSV
using LinearAlgebra
using Random
using StatsAPI
using Test

# Ground truth: R survey 4.5, sandbox/20_v05_ground_truth.R.

const V5_DIR = joinpath(@__DIR__, "data")
v5read(f) = CSV.read(joinpath(V5_DIR, f), DataFrame; missingstring = ["NA", ""])
const V5_REF = v5read("v05_reference.csv")
v5(dn, qty) = V5_REF[(V5_REF.design .== dn) .& (V5_REF.quantity .== qty), :]
v5(dn, qty, term) = only(filter(r -> string(coalesce(r.term, "")) == term, v5(dn, qty)))

# coefficients and standard errors of a fit against R's
function v5fit(m, dn, qty; b = 1e-6, se = 1e-6)
    @test length(coef(m)) == nrow(v5(dn, qty))
    for (nm, bj, sj) in zip(coefnames(m), coef(m), stderror(m))
        r = v5(dn, qty, nm)
        @test bj ≈ r.estimate rtol = b
        @test sj ≈ r.se rtol = se
    end
end
function v5est(e, r; b = 1e-9, se = 1e-7)
    @test estimate(e) ≈ r.estimate rtol = b
    @test stderror(e) ≈ r.se rtol = se
end

let
    d = v5read("nhanes_analytic.csv")
    d.WTMEC4YR = d.WTMEC2YR ./ 2
    global V5_NH = d
    global V5_DES = SurveyDesign(d; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
    m = v5read("nhanes_mortality.csv")
    m.logt = log.(m.time); m.age_in = m.age .* 12; m.age_out = m.age_in .+ m.time
    global V5_MORT = m
    global V5_DESM = SurveyDesign(m; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
end

@testset "0.5: designs, proportions, links, Cox, two-phase" begin
    st, c1, c2 = v5read("api_strat.csv"), v5read("api_clus1.csv"), v5read("api_clus2.csv")
    lone = v5read("api_lonely.csv")
    dstrat = SurveyDesign(st; strata = :stype, weights = :pw, fpc = :fpc)
    dclus1 = SurveyDesign(c1; psu = :dnum, weights = :pw, fpc = :fpc)
    dclus2 = SurveyDesign(c2; psu = [:dnum, :snum], fpc = [:fpc1, :fpc2])

    @testset "fpc, multistage, optional strata and PSUs" begin
        full = ("strat_fpc" => dstrat,
                "strat_nofpc" => SurveyDesign(st; strata = :stype, weights = :pw),
                "srs" => SurveyDesign(st; weights = :pw),
                "clus1_fpc" => dclus1,
                "clus1_frac" => SurveyDesign(c1; psu = :dnum, weights = :pw, fpc = :frac),
                "clus1_nofpc" => SurveyDesign(c1; psu = :dnum, weights = :pw),
                "clus2" => dclus2,
                "clus2_nofpc" => SurveyDesign(c2; psu = [:dnum, :snum], weights = :pw))
        lonely = Tuple("lonely_$o" => SurveyDesign(lone; strata = :stype, weights = :pw,
                                                   fpc = :fpc, lonely_psu = o)
                       for o in (:adjust, :average, :certainty))
        pop = Dict("(Intercept)" => 6194, "stypeH" => 755, "stypeM" => 1018)
        cal = "clus1_cal" => calibrate(dclus1, [:stype], pop)
        for (dn, D) in (full..., lonely..., cal)
            @testset "$dn" begin
                @test degf(D) == v5(dn, "degf", "").estimate
                @test sum(D.weights) ≈ v5(dn, "weights_sum", "").estimate rtol = 1e-10
                v5est(svymean(D, :api00), v5(dn, "mean", "api00"))
                v5est(svytotal(D, :api_stu), v5(dn, "total", "api_stu"))
                v5est(svyratio(D, :api_stu, :api00), v5(dn, "ratio", ""))
                # under :average R rescales by the strata left after subsetting,
                # so its domain variance changes with the rows dropped
                if dn != "lonely_average"
                    v5est(svymean(D, :api00; domain = D.data.stype .== "E"), v5(dn, "domain", "E"))
                end
                s = svymean(D, :stype)
                for (lv, est, se) in zip(s.levels, estimate(s), stderror(s))
                    r = v5(dn, "stype", string(lv))
                    @test est ≈ r.estimate rtol = 1e-9
                    @test se ≈ r.se rtol = 1e-7 atol = 1e-12
                end
                if nrow(v5(dn, "glm")) > 0
                    v5fit(svyglm(D, :api00, [:ell, :meals]; family = Gaussian()), dn, "glm")
                    v5fit(svyglm(D, :wide, [:ell, :meals]), dn, "logistic")
                end
            end
        end

        mu = SurveyDesign(v5read("mu284.csv"); psu = [:id1, :id2], fpc = [:n1, :n2])
        v5est(svytotal(mu, :y1), v5("mu284", "total", "y1"))
        v5est(svymean(mu, :y1), v5("mu284", "mean", "y1"))

        @test occursin("2 stages", sprint(show, dclus2))
        # weights by stage multiply to the same thing
        c2w = copy(c2)
        ns = Dict(k => length(unique(g.snum)) for (k, g) in
                  ((first(g.dnum), g) for g in groupby(c2, :dnum)))
        c2w.w1 = c2.fpc1 ./ length(ns)
        c2w.w2 = [c2.fpc2[i] / ns[c2.dnum[i]] for i in 1:nrow(c2)]
        bystage = SurveyDesign(c2w; psu = [:dnum, :snum], weights = [:w1, :w2], fpc = [:fpc1, :fpc2])
        @test bystage.weights ≈ dclus2.weights
        @test stderror(svymean(bystage, :api00)) ≈ stderror(svymean(dclus2, :api00))

        # a complete census has no sampling variance
        cen = copy(st); cen.N = [count(==(s), st.stype) for s in st.stype]
        @test stderror(svymean(SurveyDesign(cen; strata = :stype, fpc = :N), :api00)) == 0

        @test_throws ArgumentError SurveyDesign(st; strata = :stype)               # no weights
        @test_throws ArgumentError SurveyDesign(lone; strata = :stype, weights = :pw)
        bad = copy(st); bad.few = fill(3.0, nrow(bad)); bad.mix = [i == 1 ? 0.5 : 900.0 for i in 1:nrow(bad)]
        @test_throws ErrorException SurveyDesign(bad; strata = :stype, weights = :pw, fpc = :few)
        @test_throws ErrorException SurveyDesign(bad; strata = :stype, weights = :pw, fpc = :mix)
        @test_throws ErrorException SurveyDesign(bad; weights = :pw, fpc = :fpc)   # varies
    end

    @testset "calibration within clusters" begin
        a2 = v5read("api_clus2a.csv"); poptab = v5read("api_clus2a_pop.csv")
        D0 = SurveyDesign(a2; psu = [:dnum, :snum], fpc = [:fpc1, :fpc2])
        D1 = calibrate(D0, [:api99], poptab; stage = 1)
        for (dn, D) in ("clus2a" => D0, "clus2a_cal" => D1)
            @test sum(D.weights) ≈ v5(dn, "weights_sum", "").estimate rtol = 1e-9
            for v in (:api99, :api00)
                v5est(svymean(D, v), v5(dn, "mean", string(v)); b = 1e-8, se = 1e-6)
                v5est(svytotal(D, v), v5(dn, "total", string(v)); b = 1e-8, se = 1e-6)
            end
        end
        @test occursin("within clusters", sprint(show, D1))
        @test_throws ErrorException calibrate(D0, [:api99], poptab; stage = 2)
        @test_throws ErrorException calibrate(D0, [:api99], poptab[2:end, :]; stage = 1)
        @test_throws ErrorException calibrate(V5_DES, [:age], poptab; stage = 1)
    end

    @testset "replicate weights" begin
        for (dn, D) in ("jk1_fpc" => as_replicate(dclus1), "jkn_fpc" => as_replicate(dstrat))
            @test degf(D) == v5(dn, "degf", "").estimate
            @test D.scale ≈ v5(dn, "scale", "").estimate
            v5est(svymean(D, :api00), v5(dn, "mean", "api00"))
            v5est(svytotal(D, :api_stu), v5(dn, "total", "api_stu"))
        end
        @test as_replicate(dclus1).type === :JK1

        # with two PSUs in every stratum, balanced replicates give exactly the
        # Taylor variance of a total, whichever Hadamard matrix is used
        for kw in ((type = :BRR,), (type = :Fay, rho = 0.3))
            b = as_replicate(V5_DES; kw...)
            @test nreplicates(b) == 32
            @test degf(b) == 30
            @test estimate(svytotal(b, :htn)) ≈ estimate(svytotal(V5_DES, :htn))
            @test stderror(svytotal(b, :htn)) ≈ stderror(svytotal(V5_DES, :htn)) rtol = 1e-8
            @test stderror(svymean(b, :htn)) ≈ stderror(svymean(V5_DES, :htn)) rtol = 0.02
        end
        for n in 1:140
            H = ComplexSurvey._hadamard(n)
            m = size(H, 1)
            @test m >= n && all(==(1), H[1, :]) && H * H' == m * I
        end

        un = SurveyDesign(c1; strata = :half, psu = :dnum, weights = :pw)
        rng() = Random.MersenneTwister(20261224)
        bt = as_replicate(un; type = :bootstrap, replicates = 50, rng = rng())
        sb = as_replicate(un; type = :subbootstrap, replicates = 50, rng = rng())
        @test bt.scale ≈ v5("boot", "scale", "").estimate
        @test sb.scale ≈ v5("subboot", "scale", "").estimate
        @test bt.repweights == as_replicate(un; type = :bootstrap, replicates = 50, rng = rng()).repweights
        # each replicate keeps the number of PSUs in every stratum
        for D in (bt, sb), h in 1:un.nstrata
            one_ = [findfirst(==(i), un.psu) for i in 1:un.npsu if un.psu_stratum[i] == h]
            mult = D.repweights[one_, :] ./ D.weights[one_]
            @test all(≈(length(one_)), sum(mult, dims = 1))
        end
        # and many of them approach the Taylor variance of a total
        for ty in (:bootstrap, :subbootstrap)
            big = as_replicate(V5_DES; type = ty, replicates = 1500, rng = rng())
            @test stderror(svytotal(big, :htn)) ≈ stderror(svytotal(V5_DES, :htn)) rtol = 0.1
        end

        @test_throws ErrorException as_replicate(V5_DES; type = :JK1)      # stratified
        @test_throws ErrorException as_replicate(V5_DES; type = :Fay)      # needs rho
        @test_throws ErrorException as_replicate(V5_DES; type = :nonsense)
        @test_throws ErrorException as_replicate(un; type = :BRR)          # odd PSU counts
        @test_throws ErrorException as_replicate(calibrate(dclus1, [:stype],
            Dict("(Intercept)" => 6194, "stypeH" => 755, "stypeM" => 1018)))
    end

    jk = as_replicate(V5_DES)

    @testset "withreplicates" begin
        th = function (w, d)
            ok = .!ismissing.(d.bmi); x = coalesce.(d.bmi, 0.0)
            wmean(k) = sum(w[k] .* x[k]) / sum(w[k])
            mu = wmean(ok)
            [wmean(ok .& (d.sex .== "Male")) / wmean(ok .& (d.sex .== "Female")),
             sqrt(sum(w[ok] .* (x[ok] .- mu) .^ 2) / sum(w[ok])) / mu]
        end
        e = withreplicates(th, jk; labels = ["ratio", "cv"])
        for (nm, est, se) in zip(coefnames(e), estimate(e), stderror(e))
            r = v5("JKn", "withreplicates", nm)
            @test est ≈ r.estimate rtol = 1e-9
            @test se ≈ r.se rtol = 1e-7
        end
        # a mean computed by hand is svymean; the do-block form works
        a = withreplicates(jk) do w, d
            sum(w .* d.htn) / sum(w)
        end
        b = svymean(jk, :htn)
        @test a isa SurveyEstimate
        @test estimate(a) ≈ estimate(b) && stderror(a) ≈ stderror(b) && degf(a) == degf(b)
        @test_throws ErrorException withreplicates((w, d) -> "x", jk)
    end

    @testset "svyciprop" begin
        old = (V5_NH.age .>= 80) .& (V5_NH.sex .== "Female")
        young = (V5_NH.age .< 25) .& (V5_NH.sex .== "Female")
        for (dn, D, dom) in (("nhanes", V5_DES, nothing), ("JKn", jk, nothing),
                             ("nhanes_old", V5_DES, old), ("nhanes_young", V5_DES, young))
            for m in ComplexSurvey.CIPROP_METHODS
                e = svyciprop(D, :htn; method = m, domain = dom)
                lo, hi = confint(e)
                rl, rh = v5(dn, "ciprop_$m", "lo"), v5(dn, "ciprop_$m", "hi")
                # the replicate logit refits stop on glm.fit's rule
                tol = dn == "JKn" && m === :logit ? 1e-5 : 1e-6
                @test lo ≈ rl.estimate rtol = tol
                @test hi ≈ rh.estimate rtol = tol
                @test stderror(e) ≈ rl.se rtol = 1e-7
            end
        end
        # nobody / everybody has it
        d2 = copy(V5_NH); d2.none = zeros(Int, nrow(d2)); d2.all = ones(Int, nrow(d2))
        D2 = SurveyDesign(d2; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
        lo, hi = confint(svyciprop(D2, :none; method = :beta))
        @test lo == 0 && 0 < hi < 0.001
        @test last(confint(svyciprop(D2, :all; method = :beta))) == 1
        @test all(isnan, confint(svyciprop(D2, :none)))
        @test occursin("beta", sprint(show, svyciprop(V5_DES, :htn; method = :beta)))
        @test_throws ArgumentError svyciprop(V5_DES, :htn; method = :likelihood)
        @test_throws ErrorException svyciprop(V5_DES, :age)
        @test_throws ErrorException confint(svyciprop(V5_DES, :htn); level = 0.9)
    end

    @testset "GLM links, offsets, predictions" begin
        cats, cont = [:sex, :education], [:age, :sex, :bmi]
        fits = ("bin_log" => svyglm(V5_DES, :htn, cats; family = Binomial(:log)),
                "bin_identity" => svyglm(V5_DES, :htn, cats; family = Binomial(:identity)),
                "bin_probit" => svyglm(V5_DES, :htn, cont; family = Binomial(:probit)),
                "bin_cloglog" => svyglm(V5_DES, :htn, cont; family = Binomial(:cloglog)),
                "gau_log" => svyglm(V5_DES, :bmi, [:age, :sex]; family = Gaussian(:log)))
        for (qty, m) in fits
            @testset "$qty" begin
                @test m.converged
                v5fit(m, "nhanes", qty)
                @test dof_residual(m) == v5("nhanes", qty * "_df", "").estimate
            end
        end
        pm = svyglm(V5_DESM, :event, [:age, :sex]; family = Poisson(), offset = :logt)
        @test pm.converged
        v5fit(pm, "mort", "pois_offset")

        # what the coefficients are called
        @test "RR" in names(coeftable(fits[1].second))
        @test "Coef" in names(coeftable(fits[2].second))
        @test occursin("log link", sprint(show, fits[1].second))
        @test Binomial() == Binomial(:logit)
        @test_throws ArgumentError Binomial(:sqrt)

        # saturated log-binomial and identity models reproduce the group means
        g = svyglm(V5_DES, :htn, [:sex]; family = Binomial(:log))
        men = estimate(svymean(V5_DES, :htn; domain = V5_NH.sex .== "Male"))
        women = estimate(svymean(V5_DES, :htn; domain = V5_NH.sex .== "Female"))
        @test exp(coef(g)[2]) ≈ men / women rtol = 1e-8
        # replicate designs take the new links and the offset too
        jl = svyglm(jk, :htn, cats; family = Binomial(:log))
        @test coef(jl) ≈ coef(fits[1].second) rtol = 1e-8
        @test stderror(jl) ≈ stderror(fits[1].second) rtol = 0.05

        nd = DataFrame(age = [30, 50, 75], sex = ["Male", "Female", "Male"], bmi = [22, 31, 27])
        models = ("logit" => svyglm(V5_DES, :htn, cont), "probit" => fits[3].second,
                  "gau_log" => fits[5].second)
        for (k, m) in models, ty in (:link, :response)
            p = predict(m, nd; type = ty)
            for i in 1:3
                r = v5("nhanes", "predict_$(k)_$ty", string(i))
                @test p.estimate[i] ≈ r.estimate rtol = 1e-6
                @test p.se[i] ≈ r.se rtol = 1e-6
            end
            @test all(p.ci_low .< p.estimate .< p.ci_high)
        end
        # one row, one level present: still coded as in the model
        one_ = predict(models[1].second, nd[2:2, :])
        @test one_.estimate[1] ≈ predict(models[1].second, nd).estimate[2]
        nm = DataFrame(age = [30, missing], sex = ["Male", "Male"], bmi = [22, 31])
        @test ismissing(predict(models[1].second, nm).estimate[2])
        @test_throws ErrorException predict(models[1].second, nd[:, [:age, :sex]])
        @test_throws ErrorException predict(models[1].second,
            DataFrame(age = 30, sex = "Other", bmi = 22))
        # the offset counts: twice the person-time, twice the deaths
        po = predict(pm, DataFrame(age = [60, 60], sex = "Male", logt = log.([12, 24])))
        @test po.estimate[2] ≈ 2 * po.estimate[1]

        # help is attached to the functions users call
        for f in (:svyglm, :svycoxph, :svyciprop, :withreplicates, :as_replicate)
            @test haskey(Base.Docs.meta(ComplexSurvey), Base.Docs.Binding(ComplexSurvey, f))
        end
    end

    @testset "Cox: strata and delayed entry" begin
        for ties in (:efron, :breslow)
            kw = (ties = ties,)
            v5fit(svycoxph(V5_DESM, :time, :event, [:age, :smoking]; strata = :sex, kw...),
                  "mort", "cox_strata_$ties")
            v5fit(svycoxph(V5_DESM, :age_out, :event, [:sex, :smoking]; entry = :age_in, kw...),
                  "mort", "cox_entry_$ties")
            v5fit(svycoxph(V5_DESM, :age_out, :event, [:smoking]; entry = :age_in,
                           strata = :sex, kw...), "mort", "cox_both_$ties")
        end
        v5fit(svycoxph(as_replicate(V5_DESM), :age_out, :event, [:smoking];
                       entry = :age_in, strata = :sex), "mort_JKn", "cox_both_efron"; se = 1e-4)
        m = svycoxph(V5_DESM, :age_out, :event, [:smoking]; entry = :age_in, strata = :sex)
        @test occursin("stratified by sex", sprint(show, m))
        # entry at zero is no truncation at all
        z = copy(V5_MORT); z.zero = zeros(nrow(z))
        dz = SurveyDesign(z; strata = :SDMVSTRA, psu = :SDMVPSU, weights = :WTMEC4YR)
        @test coef(svycoxph(dz, :time, :event, [:age]; entry = :zero)) ≈
              coef(svycoxph(dz, :time, :event, [:age]))
        @test_throws ErrorException svycoxph(dz, :time, :event, [:age]; entry = :time)
    end

    @testset "two-phase with a survey at phase 1" begin
        tp1 = TwoPhaseDesign(c1; subset = :insub, strata = :stype, phase1_psu = :dnum,
                             phase1_fpc = :fpc)
        nh = copy(V5_NH)
        sel = Set(v5read("nhanes_phase2.csv").SEQN)
        nh.assayed = [s in sel for s in nh.SEQN]; nh.fpc1 = fill(40, nrow(nh))
        tp2 = TwoPhaseDesign(nh; subset = :assayed, strata = [:sex, :htn], phase1_psu = :SDMVPSU,
                             phase1_strata = :SDMVSTRA, phase1_fpc = :fpc1)
        for (dn, D, y, x, terms) in (
                ("tp_api", tp1, :api00, :api_stu, [:ell, :meals]),
                ("tp_api_cal", calibrate(tp1, [:api99]), :api00, :api_stu, [:ell, :meals]),
                ("tp_nhanes", tp2, :age, :htn, [:htn, :sex]),
                ("tp_nhanes_cal", calibrate(tp2, [:age, :sex]), :age, :htn, [:htn, :sex]))
            @testset "$dn" begin
                @test degf(D) == v5(dn, "degf", "").estimate
                @test sum(D.weights) ≈ v5(dn, "weights_sum", "").estimate rtol = 1e-9
                v5est(svymean(D, y), v5(dn, "mean", ""); b = 1e-8, se = 1e-6)
                v5est(svytotal(D, x), v5(dn, "total", ""); b = 1e-8, se = 1e-6)
                v5est(svyratio(D, y, x), v5(dn, "ratio", ""); b = 1e-8, se = 1e-6)
                v5fit(svyglm(D, y, terms; family = Gaussian()), dn, "glm")
            end
        end
        @test occursin("survey sample", sprint(show, tp1))

        # selecting everyone at phase 2 gives back the phase-1 design, with and
        # without a finite population correction
        ev = copy(c1); ev.everyone = trues(nrow(ev))
        for (kw, D) in (((phase1_fpc = :fpc,), dclus1),
                        ((phase1_weights = :pw,), SurveyDesign(c1; psu = :dnum, weights = :pw)))
            t = TwoPhaseDesign(ev; subset = :everyone, phase1_psu = :dnum, kw...)
            for v in (:api00, :api_stu)
                @test stderror(svymean(t, v)) ≈ stderror(svymean(D, v)) rtol = 1e-9
            end
        end
    end
end
