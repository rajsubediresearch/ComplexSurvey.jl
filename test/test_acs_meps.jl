using ComplexSurvey
using DataFrames
using CSV
using StatsAPI
using Test

# Ground truth: R survey 4.5, sandbox/17_acs_meps_ground_truth.R, on real
# replicate-weight files -- a fixed random 3,000 persons each from
#   ACS PUMS 2023 1-year, Wyoming (80 successive-difference weights, type ACS)
#   MEPS 2023 full-year file merged with HC-036BRR (128 BRR half-sample flags)
# The references are computed on the same samples, so these check the
# estimators exactly, not population quantities.

const AM_DIR = joinpath(@__DIR__, "data")
const AM_REF = CSV.read(joinpath(AM_DIR, "acs_meps_reference.csv"), DataFrame;
                        missingstring = ["NA", ""])
am(src, qty) = AM_REF[(AM_REF.source .== src) .& (AM_REF.quantity .== qty), :]
am(src, qty, term) = only(AM_REF[(AM_REF.source .== src) .& (AM_REF.quantity .== qty) .&
                                 (string.(coalesce.(AM_REF.term, "")) .== term), :])

function am_common(src, rd, df, y, bin, grp)
    m = svymean(rd, y); r = am(src, "svymean", string(y))
    @test estimate(m) ≈ r.estimate rtol = 1e-10
    @test stderror(m) ≈ r.se rtol = 1e-8

    t = svytotal(rd, bin); r = am(src, "svytotal", string(bin))
    @test estimate(t) ≈ r.estimate rtol = 1e-10
    @test stderror(t) ≈ r.se rtol = 1e-8

    c = svymean(rd, grp)
    for (lv, est, se) in zip(c.levels, estimate(c), stderror(c))
        r = am(src, "svymean_cat", string(lv))
        @test est ≈ r.estimate rtol = 1e-10
        @test se ≈ r.se rtol = 1e-8
    end

    q = svymedian(rd, y); r = am(src, "median", string(y))
    @test estimate(q)[1] ≈ r.estimate rtol = 1e-12
    @test stderror(q)[1] ≈ r.se rtol = 1e-8

    by = svyby(rd, bin, grp)
    for row in eachrow(by)
        r = am(src, "svyby", string(row[grp]))
        @test row.estimate ≈ r.estimate rtol = 1e-10
        @test row.se ≈ r.se rtol = 1e-8
    end

    cs = svychisq(rd, bin, grp); r = am(src, "chisq_F", "stat")
    @test cs.stat ≈ r.estimate rtol = 1e-6
    @test cs.p ≈ r.se rtol = 1e-5

    @test degf(rd) == am(src, "degf", "").estimate
end

@testset "real replicate-weight files" begin
    @testset "ACS PUMS (Wyoming, 80 replicates)" begin
        df = CSV.read(joinpath(AM_DIR, "acs_wy_extract.csv"), DataFrame;
                      missingstring = ["NA", ""])
        rd = ReplicateDesign(df; weights = :PWGTP, repweights = r"^PWGTP\d+$",
                             type = :ACS)
        @test nreplicates(rd) == 80 && rd.mse && rd.scale ≈ 4 / 80
        am_common("ACS", rd, df, :PINCP, :uninsured, :sex)

        # One person in this extract has negative replicate weights (Census's
        # replicate method allows them). R's svyglm refits replicates with
        # glm.fit, which keeps only rows with weight > 0, so R drops that person
        # from 15 of the 80 replicate fits -- while its svymean/svytotal use the
        # same negative weights as given. ComplexSurvey uses them as given
        # everywhere. With negatives set to zero the fits must match R exactly,
        # which shows that person is the whole difference.
        @test count(<(0), rd.repweights) == 15
        rd0 = ReplicateDesign(df; weights = :PWGTP,
                              repweights = max.(rd.repweights, 0.0), type = :ACS)
        g0 = svyglm(rd0, :uninsured, [:AGEP, :sex])
        g  = svyglm(rd,  :uninsured, [:AGEP, :sex])
        for (nm, b, se0, se) in zip(coefnames(g), coef(g), stderror(g0), stderror(g))
            r = am("ACS", "glm_logit", nm)
            @test b ≈ r.estimate rtol = 1e-6
            @test se0 ≈ r.se rtol = 1e-6       # R's treatment, reproduced
            @test se ≈ r.se rtol = 1e-3        # weights as given: within 0.1%
        end
        k = svyratio(rd, :PINCP, :AGEP); r = am("ACS", "svyratio", "PINCP/AGEP")
        @test estimate(k) ≈ r.estimate rtol = 1e-10
        @test stderror(k) ≈ r.se rtol = 1e-8
    end

    @testset "MEPS 2023 + HC-036BRR (128 BRR replicates)" begin
        df = CSV.read(joinpath(AM_DIR, "meps_extract.csv"), DataFrame)
        flags = Matrix{Float64}(df[:, ["BRR$k" for k in 1:128]])
        # MEPS: replicate weight k = BRRk x 2 x person weight
        rd = ReplicateDesign(df; weights = :PERWT23F, repweights = 2 .* flags,
                             type = :BRR, combined_weights = false)
        @test nreplicates(rd) == 128 && !rd.mse && rd.scale ≈ 1 / 128
        am_common("MEPS", rd, df, :totexp, :anyexp, :inscov)

        g = svyglm(rd, :anyexp, [:age, :sex])
        for (nm, b, se) in zip(coefnames(g), coef(g), stderror(g))
            r = am("MEPS", "glm_logit", nm)
            @test b ≈ r.estimate rtol = 1e-6
            @test se ≈ r.se rtol = 1e-6
        end
        g2 = svyglm(rd, :totexp, [:age, :sex]; family = Gaussian())
        for (nm, b, se) in zip(coefnames(g2), coef(g2), stderror(g2))
            r = am("MEPS", "glm_gauss", nm)
            @test b ≈ r.estimate rtol = 1e-8
            @test se ≈ r.se rtol = 1e-6
        end
    end
end
