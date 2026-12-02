# Focused adaptive BUG acceptance entrypoint. This does not load any full suite.
# Run from the repository root with GraftTestUtils on JULIA_LOAD_PATH.
# Start Julia with OPENBLAS_NUM_THREADS=1 for the outer-threaded fixtures.
using Test
using GraftParallel

configure_parallel_runtime!(blas_threads=1, strided_threads=1, transformer_threads=1)

module BUGRuntimeChecks
include("../lib/GraftParallel/test/proposals.jl")
end

module BUGNetworkChecks
include("../lib/GraftNetworks/test/bug_frames.jl")
end

module BUGContractionChecks
include("../lib/GraftContractions/test/bug_fields.jl")
end

module BUGEvolutionChecks
include("../lib/GraftEvolution/test/bug.jl")
include("../lib/GraftEvolution/test/bug_tree_oracle.jl")
include("../lib/GraftEvolution/test/bug_augmented.jl")
end

include("bug_facade.jl")
