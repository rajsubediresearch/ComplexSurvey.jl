# Build locally from the package root:
#   julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
#   julia --project=docs docs/make.jl
using Documenter
using ComplexSurvey

makedocs(
    sitename = "ComplexSurvey.jl",
    authors = "Raj Kumar Subedi",
    modules = [ComplexSurvey],
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://rajsubediresearch.github.io/ComplexSurvey.jl",
    ),
    pages = [
        "Home" => "index.md",
        "Survey designs" => "designs.md",
        "Estimates" => "estimates.md",
        "Models" => "models.md",
        "Adjusting weights" => "weights.md",
        "Coming from R" => "from_r.md",
        "Reference" => "reference.md",
    ],
    checkdocs = :none,
    warnonly = true,
)

deploydocs(repo = "github.com/rajsubediresearch/ComplexSurvey.jl.git", devbranch = "main")
