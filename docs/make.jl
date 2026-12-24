using Documenter, IRDiff
include("performance.jl")

makedocs(;
    sitename = "IRDiff.jl",
    modules = [IRDiff],
    authors = "Yolhan Mannes",
    repo = "https://github.com/yolhan83/IRDiff.jl/blob/{commit}{path}#{line}",
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", "false") == "true",
        assets = ["assets/performance.css", "assets/performance.js"],
        example_size_threshold = 192 * 1024,
        size_threshold_ignore = ["performance.md"],
        canonical = "https://yolhan83.github.io/IRDiff.jl", edit_link = "main",
        repolink = "https://github.com/yolhan83/IRDiff.jl"),
    pages = [
        "Home" => "index.md",
        "Performance" => "performance.md",
        "Tutorials" => [
            "Getting started" => "tutorials/getting_started.md",
            "Second order and sparsity" => "tutorials/second_order_sparse.md",
            "Multithreading" => "tutorials/multithreading.md",
            "Kernels" => "tutorials/kernels.md",
            "Rules" => "tutorials/rules.md",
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
