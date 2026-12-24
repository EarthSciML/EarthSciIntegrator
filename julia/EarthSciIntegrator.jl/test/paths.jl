# The repository paths the test files share. Each file that uses them includes
# this one when they are not yet defined, so the order they run in does not matter.

const REPO = normpath(joinpath(@__DIR__, "..", "..", ".."))
const CONF = joinpath(REPO, "tests", "conformance")
const PFIX = joinpath(CONF, "plans", "fixtures")

# A new directory for each run, removed when Julia exits, so no run reads what
# another wrote (m3.jl reuses a plan it finds, whichever EarthSciAST wrote it).
# EARTHSCIINTEGRATOR_RESULTS names a directory to use instead;
# EARTHSCIINTEGRATOR_KEEP_RESULTS=1 keeps the new one and prints its path.
results_dir() = get(ENV, "EARTHSCIINTEGRATOR_RESULTS") do
    keep = get(ENV, "EARTHSCIINTEGRATOR_KEEP_RESULTS", "") == "1"
    dir = mktempdir(; prefix = "earthsciintegrator-results-", cleanup = !keep)
    keep && println("Test results are kept in ", dir)
    return dir
end
