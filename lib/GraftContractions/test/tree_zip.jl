module TreeZipTests

using Test
using Random: Xoshiro, randn
using GraftFoundation: TensorMap, TreeTopology, TruncationScheme, sectortype,
    absorb_on_leg, childslot, dim, dual, flip, id, isdual, mps_topology, nodeindex,
    norm, numind, ⊗, ←, ℂ
using GraftNetworks: TTNS, TTNO, ZipOperator, ZipMemoryError, center, check_arrows,
    move_center!, virtualspace, zip_compress
using GraftContractions: EnvCache, build_env, zip_exterior_metrics
using GraftSymbolic: OpSum, SiteOp, Term, boson_ops_u1, fermion_ops_z2, spin_ops
using GraftTestUtils: categorical_coordinates, product_ttns, random_ttns, to_dense
using GraftTTNOBuild: ttno_from_opsum

const ZIP_MEMORY_CAP = 16 * 1024^2
const ZIP_TOL = 1e-10

function shifted_flip_operator(T, topo, sites)
    spin = spin_ops(; elt=T)
    phys = Dict(site => spin.P for site in sites)
    flips = [SiteOp(site, :X, spin.X) for site in sites]
    terms = OpSum() + Term(2.0, SiteOp(first(sites), :I, spin.I)) + Term(1.0, flips...)
    return ttno_from_opsum(terms, topo, phys; elt=T, hermitian=true)
end

function dense_fixture(T, topo, sites)
    phys = Dict(site => ℂ^2 for site in sites)
    state = random_ttns(Xoshiro(113), T, topo, phys, ℂ^2)
    other = random_ttns(Xoshiro(127), T, topo, phys, ℂ^2)
    operator = shifted_flip_operator(T, topo, sites)
    return (; state, other, operator, matrix=to_dense(operator))
end

chain_fixture(T) = dense_fixture(T, mps_topology(3), (:site1, :site2, :site3))

const JUNCTION_SITES = (:a, :b, :c, :d)

function junction_topology()
    return TreeTopology(:root, [:root => :junction, :root => :a,
        :junction => :b, :junction => :c, :junction => :d])
end

junction_fixture(T) = dense_fixture(T, junction_topology(), JUNCTION_SITES)

function flip_edge!(network, child)
    topo = network.topo
    parent = topo.parent[child]
    slot = childslot(topo, parent, child)
    network.tensors[parent] = flip(network[parent], slot)
    network.tensors[child] = flip(network[child], numind(network[child]))
    return network
end

# Match categorical_coordinates' site order. Graded to_dense(TTNO) uses
# apply, so it cannot independently validate a change of operator gauge.
function two_level_basis(T, topo, phys)
    charge = sectortype(first(values(phys)))
    return [product_ttns(T, topo, phys,
        Dict(site => charge((bits >> (i - 1)) & 1) for (i, site) in enumerate(topo.ids)))
        for bits in 0:(2^length(topo.ids) - 1)]
end

function sandwich_matrix(H, basis)
    t = H.topo
    return [virtualspace(bra, t.root) == virtualspace(ket, t.root) ?
            build_env(EnvCache(t), ket, H, bra, t.root, 0) : zero(eltype(H))
            for bra in basis, ket in basis]
end

function hopping_fixture(T)
    t = mps_topology(2)
    f = fermion_ops_z2(; elt=T)
    phys = Dict(site => f.P for site in t.ids)
    terms = OpSum() + Term(1.0, SiteOp(:site1, :Cd, f.Cd), SiteOp(:site2, :C, f.C))
    H = ttno_from_opsum(terms, t, phys; elt=T, hermitian=false)
    return H, two_level_basis(T, t, phys)
end

function check_operator_gauge(T)
    H, basis = hopping_fixture(T)
    reference = sandwich_matrix(H, basis)
    child = only(H.topo.children[H.topo.root])
    flip_edge!(H, child)
    before = copy.(H.tensors)
    @test norm(reference) > ZIP_TOL
    @test norm(sandwich_matrix(H, basis) - reference) <= ZIP_TOL
    prepared = ZipOperator(H; memory_cap_bytes=ZIP_MEMORY_CAP)
    @test isdual(virtualspace(H, child)) && H.tensors == before
    @test !isdual(virtualspace(prepared.operator, child))
    @test norm(sandwich_matrix(prepared.operator, basis) - reference) <= ZIP_TOL
end

function check_scaled_sectors(T)
    t = mps_topology(2)
    f = fermion_ops_z2(; elt=T)
    b = boson_ops_u1(1; elt=T)
    for (ops, create, destroy) in ((f, f.Cd, f.C), (b, b.Bd, b.B))
        phys = Dict(site => ops.P for site in t.ids)
        basis = two_level_basis(T, t, phys)
        function hopping(scale)
            terms = OpSum() + Term(1.0, SiteOp(:site1, :I, ops.I)) +
                Term(0.5 / scale, SiteOp(:site1, :raise, scale * create),
                     SiteOp(:site2, :lower, destroy)) +
                Term(-0.25, SiteOp(:site1, :lower, destroy), SiteOp(:site2, :raise, create))
            return ttno_from_opsum(terms, t, phys; elt=T, hermitian=false)
        end
        reference = sandwich_matrix(hopping(1.0), basis)
        H = hopping(1e-15)
        flip_edge!(H, only(t.children[t.root]))
        before = sandwich_matrix(H, basis)
        op = ZipOperator(H; memory_cap_bytes=ZIP_MEMORY_CAP)
        after = sandwich_matrix(op.operator, basis)
        tol = 1e-12 * norm(reference)
        @test norm(before - reference) <= tol
        @test norm(after - reference) <= tol
        @test abs(op.dropped_norm - norm(after - before)) <= tol
    end
end

function check_operator_change(T)
    # The leaf columns differ by an unresolved component. Its parent
    # weight makes the absolute change measurable, though still tiny
    # relative to the operator. A local SVD tail misses that weight.
    t = mps_topology(2)
    P = ℂ^2
    parent = zeros(T, 2, 2, 2, 1)
    parent[2, 1, 1, 1] = 2^26
    leaf = zeros(T, 2, 2, 2)
    leaf[1, 1, :] .= 1
    leaf[2, 2, 2] = 2.0^-51
    H = TTNO(t, [TensorMap(parent, P ⊗ P ← P ⊗ ℂ^1), TensorMap(leaf, P ← P ⊗ P)])
    op = ZipOperator(H; memory_cap_bytes=ZIP_MEMORY_CAP)
    change = norm(to_dense(H) - to_dense(op.operator))
    @test op.dropped_channels == 1
    @test change > 1e-10
    @test abs(op.dropped_norm - change) <= 1e-12
end

function check_operator_null_channels(T)
    t = mps_topology(4)
    spin = spin_ops(; elt=T)
    phys = Dict(site => spin.P for site in t.ids)
    plus = product_ttns(T, t, Dict(site => T[1, 1] / sqrt(2) for site in t.ids))
    X = [SiteOp(Symbol(:site, i), :X, spin.X) for i in 1:4]
    terms = OpSum()
    for i in 1:3
        terms += Term(-1.0, X[i], X[i + 1])
    end
    for op in X
        terms += Term(-0.7, op)
    end
    leaf = nodeindex(t, :site1)
    for shift in (0.0, 5.8)
        shifted = iszero(shift) ? terms : terms + Term(shift, SiteOp(:site1, :I, spin.I))
        H = ttno_from_opsum(shifted, t, phys; elt=T, hermitian=true)
        prepared = ZipOperator(H; memory_cap_bytes=ZIP_MEMORY_CAP)
        # The local field and the nearest-neighbor term both use X. There
        # are three incoming channels, but only I and X span the leaf.
        @test dim(virtualspace(H, leaf)) == 3
        @test dim(virtualspace(prepared.operator, leaf)) == 2
        removed = sum(dim(virtualspace(H, n)) - dim(virtualspace(prepared.operator, n))
                      for n in eachindex(t.ids) if n != t.root)
        @test prepared.dropped_channels == removed > 0
        reference = to_dense(H)
        @test 0 <= prepared.dropped_norm <= 1e-12 * norm(reference)
        @test norm(to_dense(prepared.operator) - reference) <= 1e-12 * norm(reference)

        # H|++++⟩ = (shift - 5.8)|++++⟩. A null QR completion must not
        # turn this zero projected residual into a clipped GK proposal.
        trial, report = zip_compress(((one(T), prepared, plus), (T(5.8 - shift), nothing, plus));
            metrics=zip_exterior_metrics, zip_maxdim=1, trunc=TruncationScheme(maxdim=1),
            memory_cap_bytes=ZIP_MEMORY_CAP)
        @test norm(trial) <= ZIP_TOL
        @test all(c -> !c.range_clipped, report.cuts)
        @test report.exterior_contractions == 0
    end
end

function graded_comb_fixture(T)
    topo = TreeTopology(:a, [:a => :b, :a => :c, :b => :d])
    fermion = fermion_ops_z2(; elt=T)
    P = fermion.P
    phys = Dict(:a => P, :b => P, :c => dual(P), :d => P)
    terms = OpSum() + Term(2.0, SiteOp(:a, :I, fermion.I)) +
        Term(0.3, SiteOp(:c, :N, flip(fermion.N, (1, 2)))) +
        Term(-0.7, SiteOp(:a, :Cd, fermion.Cd), SiteOp(:d, :C, fermion.C)) +
        Term(-0.7, SiteOp(:a, :C, fermion.C), SiteOp(:d, :Cd, fermion.Cd))
    operator = ttno_from_opsum(terms, topo, phys; elt=T, hermitian=true)
    matrix = sandwich_matrix(operator, two_level_basis(T, topo, phys))
    state = random_ttns(Xoshiro(131), T, topo, phys, P)
    other = random_ttns(Xoshiro(137), T, topo, phys, P)
    # The :d cut carries odd operator channels as well as odd state channels.
    child = nodeindex(topo, :d)
    flip_edge!(operator, child)
    flip_edge!(state, child)
    flip_edge!(other, child)
    return (; state, other, operator, matrix)
end

function schmidt_fixture(T; swapped=false)
    topo = mps_topology(2)
    P = ℂ^2
    entries = reshape(T[1, 0, 0, 3] ./ sqrt(10), 2, 2, 1)
    root = TensorMap(entries, P ⊗ P ← ℂ^1)
    child = id(T, P)
    if swapped
        swap = TensorMap(T[0 1; 1 0], P ← P)
        root = absorb_on_leg(root, swap, 1)
        child = swap
    end
    state = TTNS(topo, [root, child], topo.root)
    target = T[0, 0, 0, 3] ./ sqrt(10)
    return (; state, target)
end

function shifted_product_fixture(T)
    topo = junction_topology()
    sites = JUNCTION_SITES
    state = product_ttns(T, topo, Dict(site => T[1, 0] for site in sites))
    operator = shifted_flip_operator(T, topo, sites)
    target = zeros(T, 2^length(sites))
    target[end] = one(T)
    return (; state, operator, target)
end

function check_unclipped(T)
    for (name, fixture) in (("chain", chain_fixture),
                            ("junction", junction_fixture),
                            ("graded comb", graded_comb_fixture))
        @testset "$name" begin
            (; state, other, operator, matrix) = fixture(T)
            x = categorical_coordinates(state)
            y = categorical_coordinates(other)
            prepared = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
            α, β = T <: Real ? (3.0, -0.35) : (3.0 + 0.7im, -0.35 + 0.2im)
            # Cancel the identity part of Hx, and cancel a whole source in the plain sum.
            action_sources = ((α, prepared, state), (-2α, nothing, state), (β, nothing, other))
            state_sources = ((α, nothing, state), (-α, nothing, copy(state)), (β, nothing, other))
            cases = (("operator and states", action_sources, α * (matrix * x - 2x) + β * y),
                     ("states only", state_sources, β * y))
            for (label, sources, target) in cases
                @testset "$label" begin
                    result, report = zip_compress(
                        sources; metrics=zip_exterior_metrics, zip_maxdim=64,
                        trunc=TruncationScheme(maxdim=64), memory_cap_bytes=ZIP_MEMORY_CAP)
                    @test eltype(result) === T
                    @test all(cut -> !cut.range_clipped, report.cuts)
                    @test norm(categorical_coordinates(result) - target) <=
                        ZIP_TOL * max(1, norm(target))
                end
            end
        end
    end
end

function check_schmidt_clip(T)
    for swapped in (false, true)
        @testset "virtual basis swapped: $swapped" begin
            (; state, target) = schmidt_fixture(T; swapped)
            result, report = zip_compress(
                ((one(T), nothing, state),); metrics=zip_exterior_metrics,
                zip_maxdim=1, trunc=TruncationScheme(maxdim=1), memory_cap_bytes=ZIP_MEMORY_CAP)
            @test norm(categorical_coordinates(result) - target) <= ZIP_TOL * max(1, norm(target))
            cut = only(report.cuts)
            @test cut.range_clipped && cut.zip_rank == cut.retained_rank == 1
            @test report.sweep_discarded_bound == 0
            @test !report.zip_loss_unresolved
            residual = report.zip_residual_norm
            @test residual !== nothing && abs(residual - inv(sqrt(10))) <= ZIP_TOL
        end
    end
end

function check_projected_residual(T)
    (; state, operator, target) = shifted_product_fixture(T)
    prepared = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
    result, _ = zip_compress(
        ((one(T), prepared, state), (T(-2), nothing, state)); metrics=zip_exterior_metrics,
        zip_maxdim=1, trunc=TruncationScheme(maxdim=1), memory_cap_bytes=ZIP_MEMORY_CAP)
    @test norm(categorical_coordinates(result) - target) <= ZIP_TOL * max(1, norm(target))
    @test all(dim(virtualspace(result, child)) == 1 for child in eachindex(result.topo.parent)
              if result.topo.parent[child] != 0)

    plus = product_ttns(T, state.topo, Dict(site => T[1, 1] / sqrt(2) for site in JUNCTION_SITES))
    trial, report = zip_compress(((one(T), prepared, plus), (T(-3), nothing, plus));
        metrics=zip_exterior_metrics, zip_maxdim=1, trunc=TruncationScheme(maxdim=1),
        memory_cap_bytes=ZIP_MEMORY_CAP)
    @test norm(trial) <= ZIP_TOL && all(c -> !c.range_clipped, report.cuts)
end

function check_clipped_action(T)
    (; state, other, operator, matrix) = graded_comb_fixture(T)
    op = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
    β = T <: Real ? T(-0.6) : T(-0.6 + 0.4im)
    target = matrix * categorical_coordinates(state) +
             β * categorical_coordinates(other)
    out, r = zip_compress(((β, nothing, other), (one(T), op, state));
        metrics=zip_exterior_metrics, zip_maxdim=1, trunc=TruncationScheme(maxdim=1),
        memory_cap_bytes=ZIP_MEMORY_CAP)
    first_cut = first(r.cuts)
    @test first_cut.child == nodeindex(state.topo, :d)
    @test first_cut.range_clipped && first_cut.discarded_raw_channels > 0
    # :d is last in the dense site order. Its two parity sectors have
    # orthogonal exteriors, so their norms are the Schmidt values.
    halves = reshape(target, :, 2)
    tail = min(norm(halves[:, 1]), norm(halves[:, 2]))
    @test !first_cut.tail_unresolved
    @test abs(first_cut.weighted_tail_norm - tail) <= ZIP_TOL * max(1, norm(target))
    @test r.sweep_discarded_bound == 0
    @test !r.target_unresolved && !r.zip_loss_unresolved
    @test r.zip_loss_sq > 0
    @test abs(r.target_norm_sq - norm(target)^2) <= ZIP_TOL * max(1, norm(target)^2)
    @test abs(r.zip_residual_norm - norm(target - categorical_coordinates(out))) <=
        ZIP_TOL * max(1, norm(target))
    @test r.sibling_contractions > 0 && r.exterior_contractions > 0
    @test 0 < r.memory.peak_double_layer_bytes <= r.memory.peak_bytes <= ZIP_MEMORY_CAP
end

function check_refusals(T)
    (; state, operator) = shifted_product_fixture(T)
    move_center!(state, :c)
    original = copy(state)
    original_H = copy.(operator.tensors)
    @test_throws ZipMemoryError ZipOperator(operator; memory_cap_bytes=1)
    op = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
    prepared = copy.(op.operator.tensors)
    terms = ((one(T), op, state), (T(-2), nothing, state))
    config = (; metrics=zip_exterior_metrics, zip_maxdim=1, trunc=TruncationScheme(maxdim=1))
    refusal = try
        zip_compress(terms; config..., memory_cap_bytes=1)
    catch e
        e
    end
    @test refusal isa ZipMemoryError
    @test refusal.node in state.topo.ids && refusal.requested_bytes > refusal.memory_cap_bytes
    @test_throws "zip_maxdim >= trunc.maxdim" zip_compress(terms; config...,
        trunc=TruncationScheme(maxdim=2), memory_cap_bytes=ZIP_MEMORY_CAP)
    @test_throws "at most one" zip_compress((terms[1], terms[1]); config...,
        memory_cap_bytes=ZIP_MEMORY_CAP)
    @test center(state) == center(original) && state.tensors == original.tensors
    @test operator.tensors == original_H && op.operator.tensors == prepared
end

function check_growth(T)
    (; state, operator, target) = shifted_product_fixture(T)
    op = ZipOperator(operator; memory_cap_bytes=ZIP_MEMORY_CAP)
    terms = ((one(T), op, state), (zero(T), op, state))
    out, r = zip_compress(terms; metrics=zip_exterior_metrics,
        zip_maxdim=2, trunc=TruncationScheme(maxdim=2), memory_cap_bytes=ZIP_MEMORY_CAP)
    @test all(c -> dim(virtualspace(state, c.child)) == 1 &&
        c.retained_rank == dim(virtualspace(out, c.child)) == 2, r.cuts)
    @test check_arrows(out) && center(out) == out.topo.root
    @test norm(to_dense(out) - 2 * to_dense(state) - target) <= ZIP_TOL * sqrt(5)
    @test r.target_norm_sq === r.zip_loss_sq === r.zip_residual_norm === nothing
    @test r.memory.peak_double_layer_bytes == r.exterior_contractions == 0
    _, swept = zip_compress(terms; metrics=zip_exterior_metrics,
        zip_maxdim=2, trunc=TruncationScheme(maxdim=1), memory_cap_bytes=ZIP_MEMORY_CAP)
    @test abs(swept.sweep_discarded_bound - 1) <= ZIP_TOL
    @test sum(c -> c.sweep_discarded_norm, swept.cuts) == swept.sweep_discarded_bound
end

function random_operator(rng, T, t, phys, W)
    tensors = map(eachindex(t.ids)) do n
        children = fill(W, length(t.children[n]))
        parent = n == t.root ? oneunit(W) : W
        if haskey(phys, t.ids[n])
            P = phys[t.ids[n]]
            push!(children, P)
            parent = P ⊗ parent
        end
        randn(rng, T, reduce(⊗, children) ← parent)
    end
    return TTNO(t, tensors; ishermitian=false)
end

function check_lossless(T)
    t = mps_topology(4)
    phys = Dict(s => ℂ^2 for s in t.ids)
    config = (; metrics=zip_exterior_metrics, memory_cap_bytes=ZIP_MEMORY_CAP)
    for seed in 1:50
        rng = Xoshiro(seed)
        x = random_ttns(rng, T, t, phys, ℂ^4)
        z = random_ttns(rng, T, t, phys, ℂ^4)
        for terms in (((one(T), nothing, x),),
                      ((one(T), nothing, x), (T(-0.35), nothing, z)))
            _, r = zip_compress(terms; config..., zip_maxdim=16, trunc=TruncationScheme(maxdim=16))
            @test r.zip_loss_unresolved && isnothing(r.zip_loss_sq) && isnothing(r.zip_residual_norm)
        end

        # The raw panel is wider than the work cap but its span is not.
        y = random_ttns(rng, T, t, phys, ℂ^3)
        out, r = zip_compress(((one(T), nothing, y), (T(2), nothing, copy(y)));
            config..., zip_maxdim=3, trunc=TruncationScheme(maxdim=3))
        @test all(c -> !c.range_clipped, r.cuts) && r.exterior_contractions == 0
        @test r.zip_loss_unresolved && isnothing(r.zip_loss_sq) && isnothing(r.zip_residual_norm)
        @test norm(to_dense(out) - 3 * to_dense(y)) <= 3 * ZIP_TOL

        # At a four-site cut, the target Schmidt rank is at most four,
        # even though the six-column local map can require a weighted SVD.
        v = random_ttns(rng, T, t, phys, ℂ^2)
        H = ZipOperator(random_operator(rng, T, t, phys, ℂ^2); memory_cap_bytes=ZIP_MEMORY_CAP)
        _, r = zip_compress(((one(T), H, v), (T(-0.5), nothing, v));
            config..., zip_maxdim=4, trunc=TruncationScheme(maxdim=4))
        @test r.zip_loss_unresolved && isnothing(r.zip_loss_sq) && isnothing(r.zip_residual_norm)
    end
end

@testset "Supplied Gram and exact zero" begin
    (; state) = schmidt_fixture(Float64)
    terms = ((1.0, nothing, state),)
    config = (; metrics=zip_exterior_metrics, memory_cap_bytes=ZIP_MEMORY_CAP,
               zip_maxdim=2, trunc=TruncationScheme(maxdim=2))
    for g in (1 - 1e-14, 1 + 1e-14)
        _, r = zip_compress(terms; config..., gram=fill(g, 1, 1))
        @test r.target_norm_sq == g && r.zip_loss_unresolved
        @test r.zip_loss_sq === r.zip_residual_norm === nothing
    end
    @test_throws "negative squared zip loss beyond roundoff" zip_compress(
        terms; config..., gram=fill(0.9, 1, 1))
    @test_throws "complex coefficient" zip_compress(((1im, nothing, state),); config...)
    out, r = zip_compress(((0.0, nothing, state),); config...)
    @test iszero(norm(out)) && !r.target_unresolved && !r.zip_loss_unresolved
    @test r.zip_loss_sq == r.zip_residual_norm == 0.0
    _, r = zip_compress(((1.0, nothing, state), (-1.0, nothing, copy(state))); config...)
    @test r.target_unresolved && r.zip_loss_unresolved && isnothing(r.zip_residual_norm)
end

@testset "Refusals report the whole caller budget" begin
    (; state) = schmidt_fixture(Float64)
    terms = ((1.0, nothing, state),)
    t = TreeTopology(:r, [:r => :j, :j => :b, :j => :c, :j => :d])
    phys = Dict(s => ℂ^2 for s in (:r, :b, :c, :d))
    x = random_ttns(Xoshiro(1), Float64, t, phys, ℂ^2)
    H = ZipOperator(random_operator(Xoshiro(2), Float64, t, phys, ℂ^4);
                    memory_cap_bytes=ZIP_MEMORY_CAP)
    for (stage, sources, rank) in ((:panel, terms, 1), (:weighted_svd, terms, 1),
            (:canonical_sweep, terms, 2), (:double_layer, ((1.0, H, x),), 1))
        @testset "$stage" begin
            config = (; metrics=zip_exterior_metrics, zip_maxdim=rank, trunc=TruncationScheme(maxdim=1))
            if stage === :panel
                # Two copies of the 2×2 leaf panel, before taking its span.
                needed = 2 * 2 * 2 * sizeof(Float64)
            else
                # The optimized four-layer junction fits 256 KiB; a fixed
                # sibling-first fold would require more than 1 MiB.
                _, r = zip_compress(sources; config..., memory_cap_bytes=256 * 1024)
                needed = r.memory.peak_bytes
            end
            e = try
                zip_compress(sources; config..., memory_cap_bytes=needed - 1)
            catch err
                err
            end
            @test e isa ZipMemoryError
            @test e.stage === stage
            @test e.memory_cap_bytes == needed - 1
            @test e.requested_bytes == needed
        end
    end
end

@testset "Tree zip ($T)" for T in (Float64, ComplexF64)
    @testset "Dual operator bond preserves direct sandwiches" check_operator_gauge(T)
    @testset "Scaled charged and fermionic channels" check_scaled_sectors(T)
    @testset "Operator difference includes parent weights" check_operator_change(T)
    @testset "Null operator channels on a product eigenseed" check_operator_null_channels(T)
    @testset "Lossless diagnostics across seeds" check_lossless(T)
    @testset "Unclipped sums" begin
        check_unclipped(T)
    end
    @testset "Schmidt clipping and zip residual" begin
        check_schmidt_clip(T)
    end
    @testset "Rank-one projected residual" begin
        check_projected_residual(T)
    end
    @testset "Graded clipped action and lost weight" check_clipped_action(T)
    @testset "Allocation and input guards" check_refusals(T)
    @testset "Rank growth and separate sweep loss" check_growth(T)
end

end # module TreeZipTests
