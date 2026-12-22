# Graft.jl test suite — every kernel is cross-validated against exact
# diagonalization / exact propagation on small trees, plus gauge-invariance
# property tests (architecture §9.11: this is a merge requirement, CI-enforced).
using Test
include("test_harness.jl")
using Graft
using GraftTestUtils
using Graft.Backend: ℂ, ⊗, ←, dim, domain, dual, space, id, numind, numout, numin,
    U1Space, U1Irrep, FermionParity, TensorMap, blocks, oneunit, sectors
using TensorOperations
using Graft.Trees: edges
using Graft.Contractions: two_site_tensor, two_site_space, split_two_site!,
    _rsvd_random_probe
using Random
using LinearAlgebra: I, dot, norm, BLAS

const RNG = Xoshiro(20260709)

"Transverse-field Ising OpSum on all edges/nodes of a topology."
function tfi(topo; J=1.0, g=0.7)
    S = spin_ops()
    H = OpSum()
    for (c, p) in edges(topo)
        H += Term(-J, SiteOp(nodeid(topo, c), :Z, S.Z), SiteOp(nodeid(topo, p), :Z, S.Z))
    end
    for i in 1:nnodes(topo)
        H += Term(-g, SiteOp(nodeid(topo, i), :X, S.X))
    end
    return H
end

"Heisenberg chain over physical leaves; internal branching nodes stay physless."
function heisenberg_chain(sites; J::Real=1.0)
    S = spin_ops()
    H = OpSum()
    for (a, b) in zip(sites[1:end-1], sites[2:end])
        H += Term(J / 2, SiteOp(a, :Sp, S.Sp), SiteOp(b, :Sm, S.Sm))
        H += Term(J / 2, SiteOp(a, :Sm, S.Sm), SiteOp(b, :Sp, S.Sp))
        H += Term(J / 4, SiteOp(a, :Z, S.Z), SiteOp(b, :Z, S.Z))
    end
    return H
end

allspin(topo) = Dict(nodeid(topo, i) => spin_ops().P for i in 1:nnodes(topo))
bonddims(ψ) = [dim(domain(ψ.tensors[c])[1]) for c in 1:nnodes(ψ.topo) if ψ.topo.parent[c] != 0]
function fused_u1_charge(ops)
    q = U1Irrep(0)
    for op in ops
        q = only(q ⊗ charge(op))
    end
    return q
end

function dense_two_site_ttno(O)
    topo = topology(O)
    @assert nnodes(topo) == 2
    root = topo.root
    child = only(topo.children[root])
    Wr = convert(Array, O[root])
    Wc = convert(Array, O[child])
    χ = size(Wc, 3)
    droot = size(Wr, 2)
    dchild = size(Wc, 1)
    M = zeros(eltype(Wr), droot, dchild, droot, dchild)
    for a in 1:χ, ro in 1:droot, co in 1:dchild, ri in 1:droot, ci in 1:dchild
        M[ro, co, ri, ci] += Wr[a, ro, ri, 1] * Wc[co, ci, a]
    end
    return reshape(M, droot * dchild, droot * dchild)
end

function dense_two_leaf_star_ttno(O)
    topo = topology(O)
    @assert nnodes(topo) == 3
    root = topo.root
    children_ = topo.children[root]
    @assert length(children_) == 2
    W0 = convert(Array, O[root])
    W1 = convert(Array, O[children_[1]])
    W2 = convert(Array, O[children_[2]])
    χ1, χ2 = size(W1, 3), size(W2, 3)
    d0, d1, d2 = size(W0, 3), size(W1, 1), size(W2, 1)
    M = zeros(eltype(W0), d0, d1, d2, d0, d1, d2)
    for a in 1:χ1, b in 1:χ2,
        o0 in 1:d0, o1 in 1:d1, o2 in 1:d2,
        i0 in 1:d0, i1 in 1:d1, i2 in 1:d2
        M[o0, o1, o2, i0, i1, i2] += W0[a, b, o0, i0, 1] * W1[o1, i1, a] * W2[o2, i2, b]
    end
    return reshape(M, d0 * d1 * d2, d0 * d1 * d2)
end

struct LocalZEvolver <: Evolver
    site::Symbol
    omega::Float64
end

function Graft.step!(ev::LocalZEvolver, ψ::TTNS, ::TTNO, dz::Number)
    P = physspace(ψ, nodeindex(topology(ψ), ev.site))
    U = TensorMap(ComplexF64[exp(dz * ev.omega) 0; 0 exp(-dz * ev.omega)], P ← P)
    ϕ = apply_local(ψ, U, ev.site)
    ψ.tensors .= ϕ.tensors
    ψ.center = center(ϕ)
    return ψ
end

struct LocalXEvolver <: Evolver
    site::Symbol
    omega::Float64
end

function Graft.step!(ev::LocalXEvolver, ψ::TTNS, ::TTNO, dz::Number)
    P = physspace(ψ, nodeindex(topology(ψ), ev.site))
    a = dz * ev.omega
    U = TensorMap(ComplexF64[cosh(a) sinh(a); sinh(a) cosh(a)], P ← P)
    ϕ = apply_local(ψ, U, ev.site)
    ψ.tensors .= ϕ.tensors
    ψ.center = center(ϕ)
    return ψ
end

struct NoOpEvolver <: Evolver end
Graft.step!(::NoOpEvolver, ψ::TTNS, ::TTNO, ::Number) = ψ

try
@testset "Graft.jl" begin

@graft_testset "Trees: topology & paths" begin
    t = star_topology(3, 2)
    @test nnodes(t) == 7
    @test isleaf(t, nodeindex(t, :b1_2))
    @test is_t3ns(t)                                        # bare junction: degree 3
    @test !is_t3ns(t; physical=[:center])                   # degree 3 + physical leg
    @test is_t3ns(mps_topology(5); physical=[Symbol(:site, i) for i in 1:5])
    po = postorder(t)
    @test po[end] == t.root
    @test length(po) == 7 && allunique(po)
    p = path_between(t, nodeindex(t, :b1_2), nodeindex(t, :b3_2))
    @test nodeid(t, p[1]) == :b1_2 && nodeid(t, p[end]) == :b3_2
    @test length(p) == 5                    # b1_2 b1_1 center b3_1 b3_2
    # value semantics (§9.4): equal trees hash equal
    t2 = star_topology(3, 2)
    @test t == t2 && hash(t) == hash(t2)
    @test binary_topology(2) != t2
end

include("t3ns_geometry.jl")
include("statediagram_ir.jl")
include("statediagram_realize.jl")
include("statediagram_structural.jl")
include("statediagram_gamma.jl")
include("statediagram_sge.jl")
include("statediagram_facade.jl")
include("statediagram_promotion.jl")
include("ttno_compression.jl")
include("ttno_compression_integration.jl")
include("graded_ttno_embedding.jl")
include("graded_multimode_carrier.jl")
include("fermionic_operator_algebra.jl")
include("purified_apply.jl")
include("charged_local_orientation_covariance.jl")
include("thc.jl")
include("spectral.jl")
include("exponential_search.jl")
include("metts.jl")
include("p4_pp_lbo_thermal.jl")
include("direct_krylov_bootstrap.jl")
include("siam_handoff_fixture.jl")
include("adaptive_krylov.jl")
include("krylov_comparison.jl")

@graft_testset "Parallel helpers" begin
    out = zeros(Int, 8)
    threaded_foreach(1:8; threaded=false) do i
        out[i] = i^2
    end
    @test out == [i^2 for i in 1:8]

    out2 = zeros(Int, 8)
    threaded_foreach((i for i in 1:8); threaded=true, minbatch=1) do i
        out2[i] = 2 * i
    end
    @test out2 == [2 * i for i in 1:8]
    @test_throws ArgumentError threaded_foreach(identity, [1]; minbatch=0)

    bounded_out = zeros(Int, 8)
    bounded = bounded_threaded_foreach(
        1:8;
        threaded=true,
        minbatch=1,
        retained_memory_bytes=10,
        item_memory_bytes=20,
        memory_cap_bytes=50,
    ) do i
        bounded_out[i] = i
    end
    @test bounded_out == collect(1:8)
    @test bounded.completed_items == 8
    @test bounded.peak_admitted_bytes <= 50
    @test bounded.mode ==
          (Base.Threads.nthreads() > 1 ? :threaded : :serial)

    fallback = bounded_threaded_foreach(
        identity, 1:3; threaded=true, minbatch=1)
    @test fallback.mode == :serial
    @test fallback.fallback ==
          (Base.Threads.nthreads() == 1 ? :single_thread :
           :missing_memory_cap)

    admitted = Int[]
    admission_error = try
        bounded_threaded_foreach(
            1:3;
            threaded=true,
            minbatch=1,
            retained_memory_bytes=10,
            item_memory_bytes=20,
            memory_cap_bytes=29,
        ) do i
            push!(admitted, i)
        end
        nothing
    catch err
        err
    end
    @test admission_error isa BoundedFanoutAdmissionError
    @test isempty(admitted)
    if admission_error isa BoundedFanoutAdmissionError
        @test admission_error.item_index == 1
        @test admission_error.item_id == 1
        @test occursin("admission rejected item 1",
                       sprint(showerror, admission_error))
    end

    item_error = try
        bounded_threaded_foreach(
            1:16;
            threaded=true,
            minbatch=1,
            item_memory_bytes=1,
            memory_cap_bytes=Base.Threads.nthreads(),
            item_id=(index, item) -> Symbol(:item_, item),
        ) do i
            i in (2, 3) && error("injected item $i")
        end
        nothing
    catch err
        err
    end
    @test item_error isa BoundedFanoutItemError
    if item_error isa BoundedFanoutItemError
        @test item_error.item_index == 2
        @test item_error.item_id == :item_2
        @test item_error.cancelled_items ==
              16 - (Base.Threads.nthreads() == 1 ? 2 :
                    min(Base.Threads.nthreads(), 16))
        @test occursin("injected item 2", sprint(showerror, item_error))
    end
    @test_throws ArgumentError bounded_threaded_foreach(
        identity, [1]; minbatch=0)

    runtime = configure_parallel_runtime!()
    @test runtime isa ParallelRuntimeConfig
    @test runtime.julia_threads == Base.Threads.nthreads()
    @test runtime.blas_threads == 1
    @test runtime.strided_threads == 1
    @test runtime.configured
    @test runtime.julia_version == VERSION
    @test runtime.machine == Sys.MACHINE
    @test runtime.blas_vendor == BLAS.vendor()
    @test runtime.active_regions == 0
    observed_runtime = parallel_runtime_config()
    @test observed_runtime == runtime
    repeated_runtime = configure_parallel_runtime!(
        ; blas_threads=runtime.blas_threads,
        strided_threads=runtime.strided_threads)
    @test repeated_runtime.generation == runtime.generation
    @test_throws ArgumentError configure_parallel_runtime!(; blas_threads=0)
    @test_throws ArgumentError configure_parallel_runtime!(; strided_threads=0)

    if Base.Threads.nthreads() > 1
        entered = Channel{Nothing}(1)
        release = Channel{Nothing}(1)
        region = Base.Threads.@spawn threaded_foreach(
                1:2; threaded=true, minbatch=1) do i
            if i == 1
                put!(entered, nothing)
                take!(release)
            end
        end
        take!(entered)
        try
            active_runtime = parallel_runtime_config()
            @test active_runtime.active_regions == 1
            same_runtime = configure_parallel_runtime!(
                ; blas_threads=active_runtime.blas_threads,
                strided_threads=active_runtime.strided_threads)
            @test same_runtime.generation == active_runtime.generation
            different_blas = active_runtime.blas_threads == 1 ? 2 : 1
            config_error = try
                configure_parallel_runtime!(
                    ; blas_threads=different_blas,
                    strided_threads=active_runtime.strided_threads)
                nothing
            catch err
                err
            end
            @test config_error isa ParallelRuntimeConfigurationError
            if config_error isa ParallelRuntimeConfigurationError
                @test config_error.active_regions == 1
                @test config_error.current.blas_threads ==
                      active_runtime.blas_threads
                @test config_error.requested.blas_threads == different_blas
                @test occursin(
                    "cannot change process-global parallel runtime",
                    sprint(showerror, config_error),
                )
            end
        finally
            put!(release, nothing)
            fetch(region)
        end
        @test parallel_runtime_config().active_regions == 0
    end

    U = spin_ops_u1()
    probe_target = U.P ← U.P
    rng_serial = Xoshiro(2026072501)
    rng_threaded = Xoshiro(2026072501)
    probe_serial = _rsvd_random_probe(
        rng_serial, ComplexF64, probe_target; threaded=false, minbatch=1)
    probe_threaded = _rsvd_random_probe(
        rng_threaded, ComplexF64, probe_target; threaded=true, minbatch=1)
    @test length(collect(blocks(probe_serial))) == 2
    @test iszero(norm(probe_threaded - probe_serial))
    @test rand(rng_threaded, UInt64) == rand(rng_serial, UInt64)
    @test_throws ArgumentError _rsvd_random_probe(
        Xoshiro(1), ComplexF64, probe_target; minbatch=0)
end

@graft_testset "canonical form & gauge invariance" begin
    for topo in (mps_topology(6), star_topology(3, 2), binary_topology(2))
        phys = allspin(topo)
        ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^3)
        @test norm(ψ) ≈ 1 atol = 1e-12
        v = to_dense(ψ)
        @test norm(v) ≈ 1 atol = 1e-12
        # property test: a nontrivial move to a leaf leaves the state invariant
        w = to_dense(move_center!(copy(ψ), leaves(topo)[end]))
        @test norm(v - w) < 1e-12
    end
end

@graft_testset "graded spaces (U(1)) gauge moves" begin
    topo = star_topology(2, 2)
    P = U1Space(0 => 1, 1 => 1)
    V = U1Space(-1 => 1, 0 => 2, 1 => 1)
    phys = Dict(nodeid(topo, i) => P for i in 1:nnodes(topo))
    ψ = random_ttns(RNG, ComplexF64, topo, phys, V)
    v = to_dense(ψ)
    w = to_dense(move_center!(copy(ψ), leaves(topo)[1]))
    @test norm(v - w) < 1e-12
    φ = random_ttns(RNG, ComplexF64, topo, phys, V)
    @test abs(inner(φ, ψ) - dot(to_dense(φ), v)) < 1e-12
end

@graft_testset "TTNO builder vs dense" begin
    S = spin_ops()
    # Three physical sites are sufficient for the long-range and three-factor
    # builder contracts; deeper pass-through and branching remain covered by
    # the binary and explicit physless fixtures below.
    for topo in (mps_topology(3), star_topology(3, 1), binary_topology(2))
        phys = allspin(topo)
        H = tfi(topo)
        # add a long-range term and a 3-site term to exercise pass-through /
        # merge channels (postorder first node, a middle node, and the root
        # are always three distinct nodes)
        po = postorder(topo)
        a, b, c = po[1], po[max(2, length(po) ÷ 2)], topo.root
        H += Term(0.37, SiteOp(nodeid(topo, a), :Z, S.Z),
                  SiteOp(nodeid(topo, c), :Z, S.Z))
        H += Term(-0.21, SiteOp(nodeid(topo, a), :X, S.X),
                  SiteOp(nodeid(topo, b), :Z, S.Z),
                  SiteOp(nodeid(topo, c), :X, S.X))
        O = ttno_from_opsum(H, topo, phys; hermitian=true)
        ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^2)
        @test norm(to_dense(O) - dense_hamiltonian(H, ψ)) < 1e-12
    end
    # branching (physless) node: hang two chains off a bare junction
    topo = TreeTopology(:j, [:j => :a1, :a1 => :a2, :j => :b1, :b1 => :b2])
    phys = Dict(s => S.P for s in (:a1, :a2, :b1, :b2))
    H = OpSum()
    H += Term(0.8, SiteOp(:a1, :Z, S.Z), SiteOp(:b1, :Z, S.Z))
    H += Term(-0.5, SiteOp(:a2, :X, S.X))
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^2)
    @test norm(to_dense(O) - dense_hamiltonian(H, ψ)) < 1e-12
end

@graft_testset "TTNO apply" begin
    topo = mps_topology(2)
    S = spin_ops()
    phys = Dict(:site1 => S.P, :site2 => S.P)
    H = OpSum()
    H += Term(0.7, SiteOp(:site1, :X, S.X), SiteOp(:site2, :Z, S.Z))
    H += Term(0.2, SiteOp(:site2, :X, S.X))
    O = ttno_from_opsum(H, topo, phys; hermitian=false)
    ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^2)
    move_center!(ψ, :site1)
    ϕ = apply(O, ψ)
    @test check_arrows(ϕ)
    @test center(ϕ) == center(ψ)
    @test norm(to_dense(ϕ) - dense_hamiltonian(H, ψ) * to_dense(ψ)) < 1e-10

    B = boson_ops_u1(2)
    phys_b = Dict(:site1 => B.P, :site2 => B.P)
    Hb = OpSum()
    Hb += Term(0.5, SiteOp(:site1, :Bd, B.Bd), SiteOp(:site2, :B, B.B))
    Hb += Term(0.5, SiteOp(:site1, :B, B.B), SiteOp(:site2, :Bd, B.Bd))
    Ob = ttno_from_opsum(Hb, topo, phys_b; hermitian=true)
    ψb = product_ttns(ComplexF64, topo, phys_b,
                      Dict(:site1 => U1Irrep(1), :site2 => U1Irrep(0)))
    ϕb = apply(Ob, ψb)
    @test check_arrows(ϕb)
    @test norm(to_dense(ϕb) - dense_hamiltonian(Hb, topo, phys_b) * to_dense(ψb)) < 1e-10
end

@graft_testset "variational fit" begin
    topo = mps_topology(2)
    S = spin_ops()
    phys = Dict(:site1 => S.P, :site2 => S.P)
    H = OpSum()
    H += Term(0.7, SiteOp(:site1, :X, S.X), SiteOp(:site2, :Z, S.Z))
    H += Term(0.2, SiteOp(:site2, :X, S.X))
    O = ttno_from_opsum(H, topo, phys; hermitian=false)
    ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^2)
    target = apply(O, ψ)

    φ = random_ttns(RNG, ComplexF64, topo, phys, virtualspace(target, nodeindex(topo, :site1)))
    _, errs = fit!(φ, target; nsweeps=4)
    @test check_arrows(φ)
    @test !isempty(errs)
    @test norm(to_dense(φ) - to_dense(target)) < 1e-8

    φlow = random_ttns(RNG, ComplexF64, topo, phys, ℂ^1)
    initial = norm(to_dense(φlow) - to_dense(target))
    _, errslow = fit!(φlow, target; nsweeps=4)
    @test errslow[end] < initial

    target2 = apply(ttno_from_opsum(OpSum() + Term(0.3, SiteOp(:site1, :Z, S.Z)),
                                    topo, phys; hermitian=true), ψ)
    coeffs = ComplexF64[1.0, -0.4im]
    φsum = random_ttns(RNG, ComplexF64, topo, phys, ℂ^4)
    _, errsum = fit!(φsum, (target, target2); coeffs, nsweeps=4)
    refsum = coeffs[1] * to_dense(target) + coeffs[2] * to_dense(target2)
    # The squared-norm residual has a sqrt(eps)-scale numerical floor near zero.
    @test errsum[end] ≤ 2sqrt(eps(Float64))
    @test norm(to_dense(φsum) - refsum) < 1e-8

    O2 = ttno_from_opsum(OpSum() + Term(0.3, SiteOp(:site1, :Z, S.Z)),
                         topo, phys; hermitian=true)
    φop = random_ttns(RNG, ComplexF64, topo, phys, ℂ^4)
    _, errop = fit!(φop, (ψ, ψ); Hs=(O, O2), coeffs, nsweeps=4)
    refop = coeffs[1] * to_dense(apply(O, ψ)) + coeffs[2] * to_dense(apply(O2, ψ))
    @test errop[end] ≤ 2sqrt(eps(Float64))
    @test norm(to_dense(φop) - refop) < 1e-8
end

@graft_testset "charged TTNO builder vs dense" begin
    U = spin_ops_u1()
    @test charge(SiteOp(:s, :Sp, U.Sp)) == U1Irrep(1)
    @test charge(SiteOp(:s, :Z, U.Z)) == U1Irrep(0)
    @test_throws ArgumentError Term(1.0, SiteOp(:s, :Sp, U.Sp))

    topo = mps_topology(2)
    phys = Dict(nodeid(topo, i) => U.P for i in 1:nnodes(topo))
    H = OpSum()
    for (c, p) in edges(topo)
        a, b = nodeid(topo, c), nodeid(topo, p)
        H += Term(0.5, SiteOp(a, :Sp, U.Sp), SiteOp(b, :Sm, U.Sm))
        H += Term(0.5, SiteOp(a, :Sm, U.Sm), SiteOp(b, :Sp, U.Sp))
        H += Term(0.2, SiteOp(a, :Z, U.Z), SiteOp(b, :Z, U.Z))
    end
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    @test norm(dense_two_site_ttno(O) - dense_hamiltonian(H, topo, phys)) < 1e-12

    topo_star = star_topology(2, 1)
    phys_star = Dict(nodeid(topo_star, i) => U.P for i in 1:nnodes(topo_star))
    Hstar = OpSum()
    for (c, p) in edges(topo_star)
        a, b = nodeid(topo_star, c), nodeid(topo_star, p)
        Hstar += Term(0.5, SiteOp(a, :Sp, U.Sp), SiteOp(b, :Sm, U.Sm))
        Hstar += Term(0.5, SiteOp(a, :Sm, U.Sm), SiteOp(b, :Sp, U.Sp))
    end
    Ostar = ttno_from_opsum(Hstar, topo_star, phys_star; hermitian=true)
    @test check_arrows(Ostar)
    @test norm(dense_two_leaf_star_ttno(Ostar) - dense_hamiltonian(Hstar, topo_star, phys_star)) < 1e-12

    B = boson_ops_u1(2)
    topo_b = mps_topology(2)
    phys_b = Dict(nodeid(topo_b, i) => B.P for i in 1:nnodes(topo_b))
    Hb = OpSum()
    Hb += Term(0.7, SiteOp(:site1, :Bd, B.Bd), SiteOp(:site2, :B, B.B))
    Hb += Term(0.7, SiteOp(:site1, :B, B.B), SiteOp(:site2, :Bd, B.Bd))
    Ob = ttno_from_opsum(Hb, topo_b, phys_b; hermitian=true)
    @test norm(dense_two_site_ttno(Ob) - dense_hamiltonian(Hb, topo_b, phys_b)) < 1e-12

    F = fermion_ops_z2()
    phys_f = Dict(nodeid(topo_b, i) => F.P for i in 1:nnodes(topo_b))
    Hf = OpSum()
    Hf += Term(-1.0, SiteOp(:site1, :Cd, F.Cd), SiteOp(:site2, :C, F.C))
    Hf += Term(-1.0, SiteOp(:site1, :C, F.C), SiteOp(:site2, :Cd, F.Cd))
    Of = ttno_from_opsum(Hf, topo_b, phys_f; hermitian=true)
    @test check_arrows(Of)
    @test collect(sectors(virtualspace(Of, nodeindex(topo_b, :site1)))) == [FermionParity(1)]
    @test_logs (:warn, r"FermionParity Arrays") begin
        @test norm(dense_two_site_ttno(Of) - dense_hamiltonian(Hf, topo_b, phys_f)) < 1e-12
    end

    ψprod = product_ttns(ComplexF64, topo, phys,
                         Dict(:site1 => U1Irrep(1), :site2 => U1Irrep(0)))
    @test check_arrows(ψprod)
    @test collect(sectors(virtualspace(ψprod, nodeindex(topo, :site1)))) == [U1Irrep(1)]
    @test collect(sectors(domain(ψprod[topo.root])[1])) == [U1Irrep(1)]

    ψvac = product_ttns(ComplexF64, topo_b, phys_f,
                        Dict(:site1 => FermionParity(0), :site2 => FermionParity(0)))
    ϕ1 = apply_local(ψvac, F.Cd, :site1)
    ϕ2 = apply_local(ψvac, F.Cd, :site2)
    @test check_arrows(ϕ1)
    @test check_arrows(ϕ2)
    @test inner(ϕ1, ϕ1) ≈ 1
    @test inner(ϕ2, ϕ2) ≈ 1
    @test collect(sectors(domain(ϕ1[topo_b.root])[1])) == [FermionParity(1)]
    @test norm(to_dense(ψvac) - ComplexF64[1, 0, 0, 0]) < 1e-12
    @test_logs (:warn, r"FermionParity Arrays") begin
        @test norm(to_dense(ϕ1) - ComplexF64[0, 0, 1, 0]) < 1e-12
        @test norm(to_dense(ϕ2) - ComplexF64[0, 1, 0, 0]) < 1e-12
    end

    topo_one = mps_topology(1)
    phys_one = Dict(:site1 => F.P)
    ψeven = product_ttns(ComplexF64, topo_one, phys_one, Dict(:site1 => FermionParity(0)))
    ψodd = product_ttns(ComplexF64, topo_one, phys_one, Dict(:site1 => FermionParity(1)))
    @test inner(ψodd, ψodd) ≈ 1

    # A dual physical ancilla closes a fermionic loop. The state-state
    # contraction needs the Euclidean pivotal correction rather than the
    # categorical supertrace (which would cancel the even/odd Bell sectors).
    topo_bell = TreeTopology(:site, [:site => :aux])
    bell = zeros(ComplexF64, dual(F.P) ⊗ F.P ← oneunit(typeof(F.P)))
    for (_, b) in blocks(bell)
        b[:, 1] .= inv(sqrt(2))
    end
    ψbell = TTNS(topo_bell,
                 [bell, ComplexF64(1) * id(dual(F.P))], topo_bell.root)
    @test inner(ψbell, ψbell) ≈ 1 atol = 1e-12
    @test inner(move_center!(copy(ψbell), :aux),
                move_center!(copy(ψbell), :aux)) ≈ 1 atol = 1e-12

    bra_bell = apply_local(ψbell, adjoint(F.C), :site)
    ket_bell = apply_local(ψbell, F.Cd, :site)
    @test inner(bra_bell, ket_bell) ≈ 0.5 atol = 1e-12

    phys_bell = Dict(:site => F.P, :aux => dual(F.P))
    I_bell = ttno_from_opsum(
        OpSum() + Term(1.0, SiteOp(:site, :I, F.I)),
        topo_bell, phys_bell; hermitian=true)
    @test expect(ψbell, I_bell) ≈ 1 atol = 1e-12
    for n in 1:nnodes(topo_bell)
        ψn = move_center!(copy(ψbell), n)
        h1 = eff_h1(EnvCache(topo_bell), ψn, I_bell, n)
        @test dot(ψn[n], h1(ψn[n])) ≈ expect(ψn, I_bell) atol = 1e-12
    end

    ψbell2 = move_center!(copy(ψbell), :aux)
    Θbell = two_site_tensor(ψbell2, 2, topo_bell.root)
    h2bell = eff_h2(EnvCache(topo_bell), ψbell2, I_bell, 2, topo_bell.root)
    @test dot(Θbell, h2bell(Θbell)) ≈ expect(ψbell2, I_bell) atol = 1e-12

    φbell = copy(ψbell)
    fit!(φbell, ψbell; nsweeps=1, tol=0.0)
    @test abs(inner(φbell, ψbell)) ≈ 1 atol = 1e-12

    # With no virtual edge, no gauge link can carry the dual-physical pivotal
    # correction, so the fit output itself must retain that twist.
    topo_dual_one = mps_topology(1)
    Adual_odd = zeros(ComplexF64, dual(F.P) ← F.Q)
    for (_, b) in blocks(Adual_odd)
        b[1, 1] = 1
    end
    ψdual_odd = TTNS(topo_dual_one, [Adual_odd], topo_dual_one.root)
    φdual_odd = copy(ψdual_odd)
    fit!(φdual_odd, ψdual_odd; nsweeps=1, tol=0.0)
    @test inner(φdual_odd, ψdual_odd) ≈ 1 atol = 1e-12
    @test norm(to_dense(φdual_odd) - to_dense(ψdual_odd)) < 1e-12

    Hzero = OpSum() + Term(0.0, SiteOp(:site1, :I, F.I))
    Ozero = ttno_from_opsum(Hzero, topo_one, phys_one; hermitian=true)
    G = correlator(ψeven, 0.0, :site1 => F.C, :site1 => F.Cd, [0.0, 0.2];
                   H=Ozero, evolver=NoOpEvolver())
    @test G ≈ ComplexF64[1, 1]

    topo_fstar = star_topology(2, 1)
    phys_fstar = Dict(nodeid(topo_fstar, i) => F.P for i in 1:nnodes(topo_fstar))
    Hfs = OpSum()
    Hfs += Term(-1.0, SiteOp(:b1_1, :Cd, F.Cd), SiteOp(:b2_1, :C, F.C))
    Hfs += Term(-1.0, SiteOp(:b1_1, :C, F.C), SiteOp(:b2_1, :Cd, F.Cd))
    Ofs = ttno_from_opsum(Hfs, topo_fstar, phys_fstar; hermitian=true)
    @test check_arrows(Ofs)
    # Opening all graded operator legs through a raw Array contraction loses
    # the sibling-junction categorical ordering. Use the exact product-basis
    # action oracle for fermionic stars; the direct helper remains a valid
    # ungraded/U(1) structural check above.
    @test norm(to_dense(Ofs) - dense_hamiltonian(Hfs, topo_fstar, phys_fstar)) < 1e-12
end

@graft_testset "projected purification rewrite" begin
    B = boson_ops(2)
    PP = boson_ops_pp(2)
    @test charge(SiteOp(:p, :Bpd, PP.Bpd)) == U1Irrep(1)
    @test charge(SiteOp(:b, :Bbd, PP.Bbd)) == U1Irrep(-1)
    @test charge(SiteOp(:p, :Bp, PP.Bp)) == U1Irrep(-1)
    @test charge(SiteOp(:b, :Bb, PP.Bb)) == U1Irrep(1)
    @test reshape(convert(Array, PP.Bb), 3, 3, 1)[:, :, 1][1, 2] == 1
    @test reshape(convert(Array, PP.Bbd), 3, 3, 1)[:, :, 1][2, 1] == 1

    topo = mps_topology(1)
    phys = Dict(:site1 => B.P)
    H = OpSum()
    H += Term(0.3, SiteOp(:site1, :X, B.X))
    H += Term(0.7, SiteOp(:site1, :N, B.N))
    Hp, topop, physp = ppdress(H, topo, phys; nmax=2, boson_sites=[:site1])
    @test nnodes(topop) == 2
    @test haskey(physp, :site1_B1)
    @test length(Hp) == 3
    @test all(t -> fused_u1_charge(t.ops) == U1Irrep(0), Hp)
    Op = ttno_from_opsum(Hp, topop, physp; hermitian=true)
    @test check_arrows(Op)
    H0 = dense_hamiltonian(H, topo, phys)
    Hpp = dense_hamiltonian(Hp, topop, physp)
    d = 3
    # B leaves carry the dual representation, so fixed PP charge is nB_index == nP.
    pp_subspace = [n + 1 + d * n for n in 0:2]
    @test norm(Hpp[pp_subspace, pp_subspace] - H0) < 1e-12

    topo_m = star_topology(1, 1; center=:spin, prefix=:b)
    phys_m = Dict(:spin => spin_ops().P, :b1_1 => B.P)
    Hm = boson_modes([:b1_1 => 0.7]; ops=B)
    Hm += BosonCoupling([(:spin, :b1_1) => 0.2],
                        :density; matter_ops=spin_ops(), boson_ops=B, density=:Z)
    Hmp, topomp, physmp = ppdress(Hm, topo_m, phys_m; nmax=2, boson_sites=[:b1_1])
    @test all(P -> typeof(first(sectors(P))) == U1Irrep, values(physmp))
    @test physmp[:spin] == U1Space(0 => 2)
    Omp = ttno_from_opsum(Hmp, topomp, physmp; hermitian=true)
    @test check_arrows(Omp)
end

@graft_testset "expectation values & overlaps" begin
    topo = star_topology(3, 2)
    phys = allspin(topo)
    S = spin_ops()
    H = tfi(topo)
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^4)
    v = to_dense(ψ)
    Hd = dense_hamiltonian(H, ψ)
    @test abs(expect(ψ, O) - v' * Hd * v) < 1e-12
    @test abs(expect(ψ, S.Z, :b2_1) -
              v' * dense_hamiltonian(OpSum() + Term(1.0, SiteOp(:b2_1, :Z, S.Z)), ψ) * v) < 1e-12
    φ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^3)
    @test abs(inner(φ, ψ) - dot(to_dense(φ), v)) < 1e-12
    # eff_h1 closes to the expectation value at the center
    cache = EnvCache(topo)
    h1 = Graft.eff_h1(cache, ψ, O, ψ.center)
    @test abs(dot(ψ.tensors[ψ.center], h1(ψ.tensors[ψ.center])) - expect(ψ, O)) < 1e-12
end

@graft_testset "two-site merge/split roundtrip" begin
    topo = star_topology(3, 2)
    phys = allspin(topo)
    ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^3)
    v = to_dense(ψ)
    n = nodeindex(topo, :b2_2); m = nodeindex(topo, :b2_1)
    move_center!(ψ, n)
    Θ = two_site_tensor(ψ, n, m)
    split_two_site!(ψ, Θ, n, m; center_on=:m)
    @test norm(to_dense(ψ) - v) < 1e-12
    @test check_arrows(ψ)
end

@graft_testset "DMRG vs ED" begin
    topo = star_topology(3, 1)
    phys = allspin(topo)
    H = tfi(topo; g=0.9)
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^2)
    E0, _ = exact_groundstate(dense_hamiltonian(H, ψ))
    _, Es = dmrg2!(ψ, O; trunc=TruncationScheme(maxdim=16), nsweeps=8,
                   verbose=TEST_VERBOSE)
    @test Es[end] ≈ E0 atol = 1e-10
    # `ψ` is already converged by DMRG2; one DMRG1 sweep is the fixed-point/API
    # smoke. Independent DMRG1-3S convergence lives in the physless-root gate.
    _, Es1 = dmrg1!(ψ, O; nsweeps=1, verbose=TEST_VERBOSE)
    @test Es1[end] ≈ E0 atol = 1e-10

    ψx = random_ttns(RNG, ComplexF64, topo, phys, ℂ^1)
    vx = to_dense(ψx)
    leaf = leaves(topo)[1]
    expand!(ψx, O, (leaf, topo.parent[leaf]);
            trunc=TruncationScheme(maxdim=4), max_add=3)
    @test norm(to_dense(ψx) - vx) < 1e-10
    @test maximum(bonddims(ψx)) > 1
    ψr = random_ttns(MersenneTwister(1101), ComplexF64, topo, phys, ℂ^1)
    @test_throws ArgumentError expand!(copy(ψr), O, (leaf, topo.parent[leaf]);
                                       scheme=:rsvd,
                                       trunc=TruncationScheme(maxdim=4), max_add=1)
    @test_throws ArgumentError expand!(copy(ψr), O, (leaf, topo.parent[leaf]);
                                       scheme=:rangefinder,
                                       trunc=TruncationScheme(maxdim=4), max_add=1)
    @test_throws ArgumentError expand!(copy(ψr), O, (leaf, topo.parent[leaf]);
                                       scheme=:unknown,
                                       trunc=TruncationScheme(maxdim=4), max_add=1)
    ψr1, ψr2 = copy(ψr), copy(ψr)
    expand!(ψr1, O, (leaf, topo.parent[leaf]); scheme=:rsvd,
            rng=MersenneTwister(2202), trunc=TruncationScheme(maxdim=4),
            max_add=3, rsvd_oversample=2, rsvd_threaded=false)
    expand!(ψr2, O, (leaf, topo.parent[leaf]); scheme=:rsvd,
            rng=MersenneTwister(2202), trunc=TruncationScheme(maxdim=4),
            max_add=3, rsvd_oversample=2,
            rsvd_threaded=true, rsvd_minbatch=1)
    @test norm(to_dense(ψr1) - to_dense(ψr)) < 1e-10
    @test norm(to_dense(ψr1) - to_dense(ψr2)) < 1e-12
    @test maximum(bonddims(ψr1)) > 1

    ψq = copy(ψr)
    expand!(ψq, O, (leaf, topo.parent[leaf]); scheme=:directqr,
            trunc=TruncationScheme(maxdim=4), max_add=3)
    @test norm(to_dense(ψq) - to_dense(ψr)) < 1e-10
    @test 1 < maximum(bonddims(ψq)) ≤ 4

    ψf1, ψf2 = copy(ψr), copy(ψr)
    expand!(ψf1, O, (leaf, topo.parent[leaf]); scheme=:rangefinder,
            rng=MersenneTwister(3303), trunc=TruncationScheme(maxdim=4),
            max_add=3, rsvd_oversample=2, rsvd_poweriter=1,
            rsvd_threaded=false)
    expand!(ψf2, O, (leaf, topo.parent[leaf]); scheme=:rangefinder,
            rng=MersenneTwister(3303), trunc=TruncationScheme(maxdim=4),
            max_add=3, rsvd_oversample=2, rsvd_poweriter=1,
            rsvd_threaded=true, rsvd_minbatch=1)
    @test norm(to_dense(ψf1) - to_dense(ψr)) < 1e-10
    @test norm(to_dense(ψf1) - to_dense(ψf2)) < 1e-12
    @test 1 < maximum(bonddims(ψf1)) ≤ 4

end

@graft_testset "3S bootstrap at a physless binary root" begin
    # With only two root-child edges, one-edge H|ψ⟩ predictors are each rank
    # limited by the other edge.  The paired zero-weight completion must open
    # both root subspaces while leaving the represented state exactly unchanged.
    topo = binary_topology(2; prefix=:rootexp)
    sites = [nodeid(topo, n) for n in leaves(topo)]
    phys = Dict(site => spin_ops().P for site in sites)
    H = heisenberg_chain(sites)
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    trunc = TruncationScheme(maxdim=4)
    root_children = topo.children[topo.root]

    ψembed = random_ttns(Xoshiro(20260710), ComplexF64, topo, phys, ℂ^2)
    vembed = to_dense(ψembed)
    targets = Graft.Contractions._physless_root_growth_targets(ψembed, trunc, 2)
    Graft.Contractions._bootstrap_physless_root!(ψembed, EnvCache(topo), targets)
    @test [dim(domain(ψembed.tensors[n])[1]) for n in root_children] == [4, 4]
    @test norm(to_dense(ψembed) - vembed) < 1e-12
    @test check_arrows(ψembed)

    ψ = random_ttns(Xoshiro(20260710), ComplexF64, topo, phys, ℂ^2)
    E0, _ = exact_groundstate(dense_hamiltonian(H, ψ))
    _, Es = dmrg1_3s!(ψ, O; trunc, nsweeps=4, max_add=2,
                       expand_scheme=:rsvd, rng=Xoshiro(20260711),
                       verbose=TEST_VERBOSE)
    @test [dim(domain(ψ.tensors[n])[1]) for n in root_children] == [4, 4]
    @test Es[end] ≈ E0 atol = 1e-10
end

@graft_testset "2S bootstrap at a physless binary root" begin
    # A two-site root-edge split is rank-limited by the opposite root edge.
    # dmrg2! must jointly open both zero-weight complements before its sweep;
    # otherwise a D=2 start can never access the D=4 exact ground state.
    topo = binary_topology(2; prefix=:root2s)
    sites = [nodeid(topo, n) for n in leaves(topo)]
    phys = Dict(site => spin_ops().P for site in sites)
    H = heisenberg_chain(sites)
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    trunc = TruncationScheme(maxdim=4)
    root_children = topo.children[topo.root]
    ψ = random_ttns(Xoshiro(20260710), ComplexF64, topo, phys, ℂ^2)
    E0, _ = exact_groundstate(dense_hamiltonian(H, ψ))

    # The default unbounded truncation must still choose the finite two-site
    # rank cap supplied by the two child tensors, not typemax(Int).
    @test Graft.Contractions._physless_root_two_site_targets(ψ, TruncationScheme()) ==
          [(root_children[1], 4), (root_children[2], 4)]

    _, Es = dmrg2!(ψ, O; trunc, nsweeps=4, verbose=TEST_VERBOSE)
    @test [dim(domain(ψ.tensors[n])[1]) for n in root_children] == [4, 4]
    @test Es[end] ≈ E0 atol = 1e-10
    @test check_arrows(ψ)
end

@graft_testset "bosons (trivial sector)" begin
    S = spin_ops()
    B = boson_ops(2)
    @test norm(convert(Array, B.X) - (convert(Array, B.B) + convert(Array, B.Bd))) < 1e-14
    @test eltype(convert(Array, B.X)) == Float64

    topo = star_topology(2, 1; center=:spin, prefix=:b)
    phys = Dict(:spin => S.P, :b1_1 => B.P, :b2_1 => B.P)
    H = boson_modes([:b1_1 => 0.7, :b2_1 => 1.1]; ops=B)
    H += Term(-0.35, SiteOp(:spin, :X, S.X))
    H += BosonCoupling([(:spin, :b1_1) => 0.22, (:spin, :b2_1) => -0.18],
                       :density; matter_ops=S, boson_ops=B, density=:Z)
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    ψ0 = random_ttns(RNG, ComplexF64, topo, phys, ℂ^6)
    Hd = dense_hamiltonian(H, ψ0)
    E0, _ = exact_groundstate(Hd)
    ψd = copy(ψ0)
    _, Es = dmrg2!(ψd, O; trunc=TruncationScheme(maxdim=12, atol=1e-12),
                   nsweeps=6, verbose=TEST_VERBOSE)
    @test Es[end] ≈ E0 atol = 1e-9

    dt = 0.01
    nsteps = 2
    ψt = random_ttns(RNG, ComplexF64, topo, phys, ℂ^8)
    vex = exact_evolve(Hd, to_dense(ψt), -im * dt * nsteps)
    for ev in (TDVP1(order=2, verbose=TEST_VERBOSE),
               TDVP2(trunc=TruncationScheme(maxdim=16, atol=1e-12),
                     verbose=TEST_VERBOSE),
               TDVP1_CBE(trunc=TruncationScheme(maxdim=16, atol=1e-12),
                         cbe=PredictorCBE(max_add=4, spawn_threshold=1e-12),
                         verbose=TEST_VERBOSE))
        ψe = copy(ψt)
        for _ in 1:nsteps
            step!(ev, ψe, O, -im * dt)
        end
        @test abs(1 - abs(dot(to_dense(ψe), vex))) < 1e-7
    end

    if GRAFT_EXTENDED_TESTS
        # Keep this convergence check independent of the shared suite RNG stream.
        ψim = random_ttns(Xoshiro(20260710), ComplexF64, topo, phys, ℂ^4)
        evi = TDVP2(trunc=TruncationScheme(maxdim=12, atol=1e-10),
                    verbose=TEST_VERBOSE)
        for _ in 1:50
            step!(evi, ψim, O, -0.12)
            normalize!(ψim)
        end
        @test real(expect(ψim, O)) ≈ E0 atol = 1e-3
    end

    base = mps_topology(3)
    hol = base
    for i in 1:3
        hol = mount_chain(hol, Symbol(:site, i), 1; prefix=Symbol(:ph, i, :_))
    end
    @test nnodes(base) == 3
    @test nnodes(hol) == 6
    @test all(nodeindex(hol, Symbol(:ph, i, :_1)) > 0 for i in 1:3)

    Bh = boson_ops(1)
    phys_h = Dict{Symbol,typeof(S.P)}()
    for i in 1:3
        phys_h[Symbol(:site, i)] = S.P
        phys_h[Symbol(:ph, i, :_1)] = Bh.P
    end
    Hh = boson_modes([Symbol(:ph, i, :_1) => 0.65 for i in 1:3]; ops=Bh)
    for i in 1:3
        Hh += Term(-0.45, SiteOp(Symbol(:site, i), :N, S.N))
        Hh += BosonCoupling([(Symbol(:site, i), Symbol(:ph, i, :_1)) => 0.35],
                            :density; matter_ops=S, boson_ops=Bh, density=:N)
    end
    for i in 1:2
        a = Symbol(:site, i)
        b = Symbol(:site, i + 1)
        Hh += Term(-0.25, SiteOp(a, :Sp, S.Sp), SiteOp(b, :Sm, S.Sm))
        Hh += Term(-0.25, SiteOp(a, :Sm, S.Sm), SiteOp(b, :Sp, S.Sp))
        Hh += Term(0.08, SiteOp(a, :Z, S.Z), SiteOp(b, :Z, S.Z))
    end
    Oh = ttno_from_opsum(Hh, hol, phys_h; hermitian=true)
    ψh = random_ttns(RNG, ComplexF64, hol, phys_h, ℂ^4)
    Hdh = dense_hamiltonian(Hh, ψh)
    E0h, v0h = exact_groundstate(Hdh)
    _, Esh = dmrg2!(ψh, Oh; trunc=TruncationScheme(maxdim=16, atol=1e-12),
                    nsweeps=6, verbose=TEST_VERBOSE)
    @test Esh[end] ≈ E0h atol = 1e-9
    Nb = boson_modes([Symbol(:ph, i, :_1) => 1.0 for i in 1:3]; ops=Bh)
    @test real(v0h' * dense_hamiltonian(Nb, ψh) * v0h) > 1e-4
end

@graft_testset "TDVP vs exact propagation" begin
    @test TDVP1().verbose
    @test !TDVP1().threaded_channels
    @test TDVP2().verbose
    @test TDVP2().contraction_optimize
    @test TDVP2().contraction_sector_aware
    @test TDVP1_CBE().verbose
    @test !TDVP1_CBE().threaded_channels
    gse = TDVP1_GSE(ancillary_shift=0.01, zip_maxdim=100, memory_cap_bytes=2^20)
    @test gse.verbose
    @test !gse.threaded_channels
    @test TDVP1_LSE().verbose

    topo = star_topology(3, 2)
    phys = allspin(topo)
    H = tfi(topo; g=0.9)
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    dt = 0.02; nsteps = 5

    # full-rank manifold: TDVP1 ≡ exact evolution
    ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^8)
    Hd = dense_hamiltonian(H, ψ)
    vex = exact_evolve(Hd, to_dense(ψ), -im * dt * nsteps)
    ev = TDVP1(order=2, verbose=TEST_VERBOSE)
    for _ in 1:nsteps
        step!(ev, ψ, O, -im * dt)
    end
    @test abs(1 - abs(dot(to_dense(ψ), vex))) < 1e-10
    @test norm(ψ) ≈ 1 atol = 1e-10
    @test abs(expect(ψ, O) - dot(vex, Hd * vex)) < 1e-8     # energy conservation

    # bond growth from χ=1: TDVP2 exact, CBE close, TDVP1 stuck
    ψ1 = random_ttns(RNG, ComplexF64, topo, phys, ℂ^1)
    Hd = dense_hamiltonian(H, ψ1)
    vex = exact_evolve(Hd, to_dense(ψ1), -im * dt * 10)
    ψ2 = copy(ψ1); ψ3 = copy(ψ1)

    ev2 = TDVP2(trunc=TruncationScheme(maxdim=16, atol=1e-12),
                verbose=TEST_VERBOSE)
    for _ in 1:10
        step!(ev2, ψ2, O, -im * dt)
    end
    @test abs(1 - abs(dot(to_dense(ψ2), vex))) < 1e-10
    @test maximum(bonddims(ψ2)) > 1

    evc = TDVP1_CBE(trunc=TruncationScheme(maxdim=16, atol=1e-12),
                    cbe=PredictorCBE(max_add=8, spawn_threshold=1e-10),
                    verbose=TEST_VERBOSE)
    for _ in 1:10
        step!(evc, ψ3, O, -im * dt)
    end
    @test abs(1 - abs(dot(to_dense(ψ3), vex))) < 1e-6
    @test maximum(bonddims(ψ3)) > 1

    # behavioral contract from the PyTreeNet fork's test suite:
    # disabled enrichment reproduces TDVP1 exactly
    ψa = copy(ψ1); ψb = copy(ψ1)
    eva = TDVP1(order=2, verbose=TEST_VERBOSE)
    evb = TDVP1_CBE(order=2, enabled=false, verbose=TEST_VERBOSE)
    for _ in 1:3
        step!(eva, ψa, O, -im * dt)
        step!(evb, ψb, O, -im * dt)
    end
    @test norm(to_dense(ψa) - to_dense(ψb)) < 1e-14
end

@graft_testset "GlobalKrylov vs exact propagation" begin
    topo = mps_topology(2)
    phys = allspin(topo)
    H = tfi(topo; g=0.4)
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^4)
    Hd = dense_hamiltonian(H, ψ)
    v0 = to_dense(ψ)
    dz = -0.03im
    ev = GlobalKrylov(krylovdim=8, maxiter=4, fit_nsweeps=5,
                      fit_tol=1e-11, tol=1e-10)
    step!(ev, ψ, O, dz)
    @test ev.last_info !== nothing
    @test ev.last_info.converged == 1
    @test norm(to_dense(ψ) - exact_evolve(Hd, v0, dz)) < 1e-7

    ψr = random_ttns(RNG, Float64, topo, phys, ℂ^4)
    @test_throws ArgumentError step!(GlobalKrylov(), ψr, O, dz)
end

@graft_testset "linear solve and implicit log time" begin
    topo = mps_topology(2)
    phys = allspin(topo)
    H = tfi(topo; g=0.4)
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    rhs = random_ttns(RNG, ComplexF64, topo, phys, ℂ^4)
    Hd = dense_hamiltonian(H, rhs)
    v = to_dense(rhs)
    Iden = Matrix{ComplexF64}(I, length(v), length(v))
    A = Iden + 0.05 * Hd

    ψ = copy(rhs)
    _, info = linsolve!(ψ, O, rhs; a0=1.0, a1=0.05,
                        krylovdim=8, maxiter=4, tol=1e-10,
                        fit_nsweeps=6, fit_tol=1e-11)
    @test info.converged == 1
    @test norm(to_dense(ψ) - (A \ v)) < 1e-7

    ψτ = copy(rhs)
    ev = ImplicitLogTime(krylovdim=8, maxiter=4, tol=1e-10,
                         fit_nsweeps=6, fit_tol=1e-11)
    if GRAFT_EXTENDED_TESTS
        step!(ev, ψτ, O, -0.05)
        @test ev.last_info !== nothing
        @test ev.last_info.converged == 1
        @test norm(to_dense(ψτ) -
                   ((Iden + 0.025 * Hd) \ ((Iden - 0.025 * Hd) * v))) < 1e-7

        ψbe = copy(rhs)
        evbe = ImplicitLogTime(scheme=LogBackwardEuler(), krylovdim=8, maxiter=4,
                               tol=1e-10, fit_nsweeps=6, fit_tol=1e-11)
        step!(evbe, ψbe, O, -0.05)
        @test norm(to_dense(ψbe) - (A \ v)) < 1e-7
    end
    @test_throws ArgumentError step!(ev, copy(rhs), O, -0.05im)
end

@graft_testset "subspace expansion TDVP vs exact propagation" begin
    topo = mps_topology(2)
    phys = allspin(topo)
    H = tfi(topo; g=0.4)
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    ψ0 = random_ttns(RNG, ComplexF64, topo, phys, ℂ^1)
    Hd = dense_hamiltonian(H, ψ0)
    v0 = to_dense(ψ0)
    dz = -0.02im
    vex = exact_evolve(Hd, v0, dz)

    zip = (; zip_maxdim=8, ancillary_trunc=TruncationScheme(maxdim=8),
           memory_cap_bytes=2^24)
    for ev in (TDVP1_GSE(; ancillary_shift=0.05, zip..., order=2,
                        trunc=TruncationScheme(maxdim=4, atol=1e-12),
                        max_add=3, krylovdim=8, tol=1e-10,
                        verbose=TEST_VERBOSE),
               TDVP1_LSE(order=2, trunc=TruncationScheme(maxdim=4, atol=1e-12),
                        max_add=3, krylovdim=8, tol=1e-10,
                        verbose=TEST_VERBOSE))
        ψ = copy(ψ0)
        step!(ev, ψ, O, dz)
        @test check_arrows(ψ)
        @test maximum(bonddims(ψ)) > 1
        @test abs(1 - abs(dot(to_dense(ψ), vex))) < 1e-5
    end

    ψr = random_ttns(RNG, Float64, topo, phys, ℂ^1)
    @test_throws ArgumentError step!(
        TDVP1_GSE(; ancillary_shift=0.05, zip...), ψr, O, dz)
end

@graft_testset "imaginary time (complex-step contract §5b)" begin
    if GRAFT_EXTENDED_TESTS
        topo = mps_topology(6)
        phys = allspin(topo)
        H = tfi(topo; g=1.1)
        O = ttno_from_opsum(H, topo, phys; hermitian=true)
        ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^2)
        E0, _ = exact_groundstate(dense_hamiltonian(H, ψ))
        ev = TDVP2(trunc=TruncationScheme(maxdim=16, atol=1e-10),
                   verbose=TEST_VERBOSE)
        for _ in 1:80
            step!(ev, ψ, O, -0.1)          # dz = -δτ: e^{-τH}
            normalize!(ψ)
        end
        @test real(expect(ψ, O)) ≈ E0 atol = 1e-3
    end
    @test supports_complex_step(TDVP1)
    @test !supports_complex_step(ImplicitLogTime)
    @test !isempty(methods(linsolve!))
end

@graft_testset "local insertions and zero-temperature correlators" begin
    S = spin_ops()
    topo = mps_topology(2)
    phys = allspin(topo)
    ψ0 = product_ttns(ComplexF64, topo, Dict(:site1 => [1.0, 0.0], :site2 => [0.0, 1.0]))
    ω = 0.4
    H = OpSum()
    H += Term(ω, SiteOp(:site1, :Z, S.Z))
    O = ttno_from_opsum(H, topo, phys; hermitian=true)
    v0 = to_dense(ψ0)
    E0 = real(dot(v0, dense_hamiltonian(H, ψ0) * v0))

    ϕ = apply_local(ψ0, S.X, :site1)
    @test center(ϕ) == nodeindex(topo, :site1)
    @test check_arrows(ϕ)
    @test norm(to_dense(ϕ) - dense_hamiltonian(OpSum() + Term(1.0, SiteOp(:site1, :X, S.X)), ψ0) * v0) < 1e-12
    @test norm(to_dense(ψ0) - v0) < 1e-12

    times = [0.0, 0.05, 0.11]
    vals = correlator(ψ0, E0, :site1 => S.X, :site1 => S.X, times;
                      H=O, evolver=LocalZEvolver(:site1, ω))
    series = correlator_series(ψ0, E0, :site1 => S.X, :site1 => S.X, times;
                               H=O, evolver=LocalZEvolver(:site1, ω),
                               metadata=(; kind=:test))
    @test series isa CorrelatorSeries
    @test collect(series) == collect(zip(times, vals))
    @test series.metadata.kind == :test
    @test series.metadata.Asite == :site1
    X1 = dense_hamiltonian(OpSum() + Term(1.0, SiteOp(:site1, :X, S.X)), ψ0)
    Hd = dense_hamiltonian(H, ψ0)
    ref = [
        exp(im * E0 * t) *
        dot(X1 * v0, exact_evolve(Hd, X1 * v0, -im * t))
        for t in times
    ]
    @test norm(vals - ref) < 1e-10

    topoχ = mps_topology(1)
    physχ = allspin(topoχ)
    ψχ = product_ttns(ComplexF64, topoχ, Dict(:site1 => ComplexF64[1, 1] / sqrt(2)))
    Hχ = OpSum() + Term(ω, SiteOp(:site1, :X, S.X))
    Oχ = ttno_from_opsum(Hχ, topoχ, physχ; hermitian=true)
    vχ = to_dense(ψχ)
    Eχ = real(dot(vχ, dense_hamiltonian(Hχ, ψχ) * vχ))
    Nχ = dense_hamiltonian(OpSum() + Term(1.0, SiteOp(:site1, :N, S.N)), ψχ)
    nbar = expect(ψχ, S.N, :site1)
    valsχ = correlator(ψχ, Eχ, :site1 => S.N, :site1 => S.N, times;
                       H=Oχ, evolver=LocalXEvolver(:site1, ω)) .- nbar^2
    refχ = [
        exp(im * Eχ * t) *
        dot(
            Nχ * vχ,
            exact_evolve(
                dense_hamiltonian(Hχ, ψχ), Nχ * vχ, -im * t),
        ) - nbar^2
        for t in times
    ]
    @test norm(valsχ - refχ) < 1e-10
    @test maximum(abs.(valsχ .- valsχ[1])) > 1e-4
end

if lowercase(get(ENV, "GRAFT_LONG_B5", "false")) in ("1", "true", "yes")
    include("b5_holstein_tdvp_chi.jl")
    include("b5_fz2_hopping_green.jl")
end

if lowercase(get(ENV, "GRAFT_LONG_B2", "false")) in ("1", "true", "yes")
    include("b2_graded_kernel_smoke.jl")
end

if lowercase(get(ENV, "GRAFT_LONG_B3", "false")) in ("1", "true", "yes")
    include("b3_pp_lbo.jl")
end

@graft_testset "checkpoint / resume" begin
    topo = mps_topology(4)
    phys = allspin(topo)
    ψ = random_ttns(RNG, ComplexF64, topo, phys, ℂ^3)
    path = joinpath(mktempdir(), "state.jld2")
    checkpoint!((; ψ, step=7, rng=copy(RNG)), path; metadata=(; bathhash=0x1234))
    st = resume(path)
    @test st.state.step == 7
    @test st.metadata.bathhash == 0x1234
    @test norm(to_dense(st.state.ψ) - to_dense(ψ)) < 1e-14
    # rotation: another write keeps the previous file as .1
    checkpoint!((; ψ, step=8), path)
    @test isfile(path * ".1")
    @test resume(path).state.step == 8

    # mixed spin/boson trivial-sector states are the B1/B3 checkpoint
    # boundary: future PP state must remain a serializable solver-state value.
    b = boson_ops(2)
    topo_b = mps_topology(2)
    phys_b = Dict(:site1 => spin_ops().P, :site2 => b.P)
    ψb = random_ttns(RNG, ComplexF64, topo_b, phys_b, ℂ^2)
    path_b = joinpath(mktempdir(), "boson_state.jld2")
    checkpoint!((; ψ=ψb, step=1, trunc=TruncationScheme(maxdim=8)), path_b)
    @test norm(to_dense(resume(path_b).state.ψ) - to_dense(ψb)) < 1e-14

    # JLD2 must also preserve TensorKit graded spaces, because B2/B3 introduce
    # charged virtual/physical spaces before any specialized checkpoint schema.
    topo_g = mps_topology(3)
    Pg = U1Space(0 => 1, 1 => 1)
    Vg = U1Space(-1 => 1, 0 => 2, 1 => 1)
    phys_g = Dict(nodeid(topo_g, i) => Pg for i in 1:nnodes(topo_g))
    ψg = random_ttns(RNG, ComplexF64, topo_g, phys_g, Vg)
    path_g = joinpath(mktempdir(), "graded_state.jld2")
    checkpoint!((; ψ=ψg, step=2), path_g; metadata=(; sector=:U1))
    rg = resume(path_g)
    @test rg.metadata.sector == :U1
    @test norm(to_dense(rg.state.ψ) - to_dense(ψg)) < 1e-14

    path_iter = joinpath(mktempdir(), "iter_state.jld2")
    states = ((; step=i, value=i^2) for i in 1:5)
    collected = collect(with_checkpoint(states; every=2, path=path_iter, keep=2,
                                        metadata=(value, count) -> (; count),
                                        statefn=value -> value))
    @test length(collected) == 5
    @test resume(path_iter).state.step == 4
    @test resume(path_iter).metadata.count == 4
    @test resume(path_iter * ".1").state.step == 2
end

include("contraction_planning.jl")
include("two_site_fit_projection.jl")
include("residual_orientation.jl")
include("residual_driven_expansion.jl")
include("two_site_linear_solve.jl")
include("p0_p1_memory_small.jl")
include("implicit_log_time.jl")
include("residual_driven_implicit.jl")
include("p0_thermal.jl")
include("p1_p2_thermal.jl")
include("graded_env_tdvp_regression.jl")
include("p3_charged_sector.jl")
include("p3_correlators.jl")

end
finally
    _graft_report_test_total()
end
