# Julia 1.10 ignores [sources]. Resolve the same monorepo revision explicitly.
using Pkg, TOML

if VERSION < v"1.11"
    let ast = TOML.parsefile(Base.active_project())["sources"]["EarthSciAST"]
        Pkg.add(PackageSpec(url = ast["url"], rev = ast["rev"], subdir = ast["subdir"]))
    end
end
