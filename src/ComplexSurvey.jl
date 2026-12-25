"""
    ComplexSurvey

Design-based inference for complex survey samples, by Taylor-series
linearization (influence functions) or with replicate weights.

Handles stratified and clustered designs with or without finite population
corrections, multistage designs, replicate-weight designs and two-phase
designs.

Validated against R's `survey` package, coefficient by coefficient.
"""
module ComplexSurvey

using DataFrames
import DataAPI
using LinearAlgebra
import Random
using Statistics
using StatsFuns: tdistinvcdf, tdistccdf, fdistccdf, chisqccdf,
                 norminvcdf, normccdf, normcdf, normpdf, betainvcdf

# Extend the StatsAPI generics rather than defining same-named functions.
# Without this, `using StatsBase` alongside this package makes every one of
# these names ambiguous at the call site.
import StatsAPI: coef, coefnames, coeftable, confint, nobs,
                 stderror, vcov, dof, dof_residual, modelmatrix, response,
                 pvalue, HypothesisTest, predict

export
    # design
    SurveyDesign, degf, nsingleton,
    AbstractSurveyDesign, ReplicateDesign, as_replicate, nreplicates,
    TwoPhaseDesign, withreplicates,
    # estimates
    SurveyEstimate, estimate, deff,
    # estimators
    svymean, svytotal, svyprop, svyby, svyratio, svycontrast, svypredmeans,
    svyciprop, SurveyCIProp,
    SurveyEstimates, svyquantile, svymedian, SurveyQuantiles,
    # models
    svyglm, SurveyGLM, SurveyFamily, Binomial, Poisson, Gaussian,
    designmatrix, waldtest, WaldTest,
    svycoxph, SurveyCoxPH, naive_vcov,
    svykm, SurveyKM, svyolr, SurveyOLR,
    # weight adjustment
    postStratify, rake, calibrate,
    # hypothesis tests
    svychisq, SurveyChisq, svyttest, SurveyTTest,
    # re-exported StatsAPI generics
    coef, coefnames, coeftable, confint, nobs,
    stderror, vcov, dof, dof_residual, modelmatrix, response,
    pvalue, HypothesisTest, predict

include("design.jl")
include("variance.jl")
include("twophase.jl")
include("replicate.jl")
include("estimates.jl")
include("estimators.jl")
include("categorical.jl")
include("quantiles.jl")
include("ratio.jl")
include("svyby.jl")
include("glm.jl")
include("propci.jl")
include("cox.jl")
include("tests.jl")
include("contrast.jl")
include("predmeans.jl")
include("calibrate.jl")
include("km.jl")
include("olr.jl")

end # module
