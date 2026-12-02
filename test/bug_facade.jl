using Test
import Graft
import GraftEvolution
using Serialization

@testset "BUG umbrella binding and serialization" begin
    @test Graft.BUG === Graft.BasisUpdateGalerkin === GraftEvolution.BUG
    @test Graft.AbstractBUGOrder === GraftEvolution.AbstractBUGOrder
    @test Graft.AbstractParallelBUGOrder === GraftEvolution.AbstractParallelBUGOrder
    @test Graft.ParallelBUG1 === GraftEvolution.ParallelBUG1
    @test Graft.ParallelBUG2V2 === GraftEvolution.ParallelBUG2V2
    @test Graft.AugmentedBUG2 === GraftEvolution.AugmentedBUG2
    @test Graft.AugmentedBUG2 <: Graft.AbstractBUGOrder
    @test !isnothing(@doc Graft.BUG)
    @test !isnothing(@doc Graft.BasisUpdateGalerkin)
    for order in (Graft.ParallelBUG1(), Graft.AugmentedBUG2())
        ev = Graft.BUG(; order, memory_cap_bytes=2^26)
        io = IOBuffer()
        serialize(io, ev)
        seekstart(io)
        @test typeof(deserialize(io)) === typeof(ev)
    end
end
