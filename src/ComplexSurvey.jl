"""
    ComplexSurvey

Design-based inference for stratified, clustered, weighted survey samples,
using Taylor-series linearization (influence functions) rather than
replicate weights.

Targets the NHANES/BRFSS/NHIS class of design: stratified, single-stage,
with-replacement, no finite population correction.

Validated coefficient-by-coefficient against R's `survey` package on
NHANES 2015-2018.
"""
module ComplexSurvey

using DataFrames
import DataAPI
using LinearAlgebra
using Statistics
using StatsFuns: tdistinvcdf, tdistccdf, fdistccdf, chisqccdf,
                 norminvcdf, normccdf, normcdf, normpdf

# Extend the StatsAPI generics rather than defining same-named functions.
# Without this, `using StatsBase` alongside this package makes every one of
# these names ambiguous at the call site.
import StatsAPI: coef, coefnames, coeftable, confint, nobs,
                 stderror, vcov, dof, dof_residual, modelmatrix, response,
                 pvalue, HypothesisTest

export
    # design
    SurveyDesign, degf, nsingleton,
    AbstractSurveyDesign, ReplicateDesign, as_replicate, nreplicates,
    TwoPhaseDesign,
    # estimates
    SurveyEstimate, estimate, deff,
    # estimators
    svymean, svytotal, svyprop, svyby, svyratio, svycontrast, svypredmeans,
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
    pvalue, HypothesisTest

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
include("cox.jl")
include("tests.jl")
include("contrast.jl")
include("predmeans.jl")
include("calibrate.jl")
include("km.jl")
include("olr.jl")

end # module
