using GraftParallel
using Test

@testset "BUG outer proposal runtime admission" begin
    before = parallel_runtime_config()
    try
        configure_parallel_runtime!(blas_threads=1, strided_threads=1, transformer_threads=1)
        result = proposal_foreach(_ -> nothing, 1:2, ThreadedProposals();
            retained_memory_bytes=0, item_memory_bytes=1, memory_cap_bytes=100)
        @test result.completed_items == 2
        @test result.mode == (Threads.nthreads() > 1 ? :threaded : :serial)
        if Threads.nthreads() > 1
            configure_parallel_runtime!(blas_threads=1, strided_threads=2, transformer_threads=1)
            called = Ref(false)
            @test_throws ArgumentError proposal_foreach(
                _ -> (called[] = true), 1:2, ThreadedProposals(); memory_cap_bytes=100)
            @test !called[]
        end
    finally
        configure_parallel_runtime!(blas_threads=before.blas_threads,
            strided_threads=before.strided_threads, transformer_threads=before.transformer_threads)
    end
end
