using Test
import Graft
import GraftEvolution
using Serialization

@testset "BUG umbrella binding and serialization" begin
    @test Graft.BUG === Graft.BasisUpdateGalerkin === GraftEvolution.BUG
    @test Graft.ParallelBUG1 === GraftEvolution.ParallelBUG1
    @test Graft.ParallelBUG2V2 === GraftEvolution.ParallelBUG2V2
    @test !isnothing(@doc Graft.BUG)
    @test !isnothing(@doc Graft.BasisUpdateGalerkin)
    ev = Graft.BUG(order=Graft.ParallelBUG1(), memory_cap_bytes=2^26)
    io = IOBuffer()
    serialize(io, ev)
    seekstart(io)
    @test typeof(deserialize(io)) === typeof(ev)
end
