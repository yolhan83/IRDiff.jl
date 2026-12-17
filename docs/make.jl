using Documenter, IRDiff

makedocs(;
    sitename = "IRDiff.jl",
    modules = [IRDiff],
    authors = "Yolhan Mannes",
    repo = "https://github.com/yolhan83/IRDiff.jl/blob/{commit}{path}#{line}",
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://yolhan83.github.io/IRDiff.jl", edit_link = "main",
        repolink = "https://github.com/yolhan83/IRDiff.jl"),
    pages = [
        "Home" => "index.md",
        "Tutorials" => [
            "Getting started" => "tutorials/getting_started.md",
            "Second order and sparsity" => "tutorials/second_order_sparse.md",
            "Writing rules" => "tutorials/rules.md",
            "Standalone binaries (juliac)" => "tutorials/juliac.md"
        ],
        "Explanation" => [
            "Architecture" => "explanation/architecture.md",
            "Limitations" => "explanation/limitations.md"
        ],
        "API reference" => "reference/api.md"
    ],
    checkdocs = :exports
)

deploydocs(;
    repo = "github.com/yolhan83/IRDiff.jl", devbranch = "main", push_preview = false)
