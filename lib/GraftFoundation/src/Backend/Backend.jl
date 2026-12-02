"""
L0 — TensorKit adapter layer (architecture §2).

Upper layers never `import TensorKit` directly (global constraint §9.13): all
spaces, tensors, factorizations and contraction primitives are consumed through
this module, so TensorKit API churn is contained here (this file is written
against TensorKit v0.17 / MatrixAlgebraKit-style factorizations).

# Arrow / dual convention (pinned day one, §2 — guarded by asserts in Networks)

* Every tree edge points towards the root.
* TTNS node tensor:  `A :: (⊗ children spaces) ⊗ P  ←  V_parent`
  (codomain = child legs in topology order, then the physical leg (if any);
  domain = the single parent leg; the root's parent leg is `oneunit(S)` or a
  global-charge space).
* TTNO node tensor:  `O :: (⊗ children spaces) ⊗ P  ←  P ⊗ U_parent`.
* Edge space `V_e` for edge `(child, parent)`: the child's domain is `V_e` and
  the parent's child-slot codomain factor is `V_e`, so contracting an edge is
  map composition (the whole TTNS is one nested composition of node maps).
* Ancilla legs (purification, PP B-sites) are physical legs carrying dual
  representations — nothing in this layer distinguishes them.

Fermionic exchange is handled natively by TensorKit's graded braiding
(`FermionParity`); trees are planar so **no Jordan–Wigner strings** anywhere.
"""
module Backend

using TensorKit
using TensorOperations: TensorOperations, @tensor, ncon

# ---------------------------------------------------------------------------
# re-exports: the vocabulary upper layers are allowed to use
# ---------------------------------------------------------------------------
# spaces & sectors
export ℂ, ComplexSpace, GradedSpace, ElementarySpace, ProductSpace, Vect,
    U1Space, Z2Space, U1Irrep, ZNIrrep, SU2Irrep, FermionParity, Trivial,
    ⊠, ⊕, ⊗, ←, dual, oneunit, fuse, dim, space, sectortype, spacetype, sectors,
    isdual
# tensors
export AbstractTensorMap, TensorMap, DiagonalTensorMap, id, isometry, unitary,
    permute, repartition, flip, twist, twist!, catdomain, catcodomain, numind, numout, numin,
    codomain, domain, blocks, block, norm, dot, tr, scalartype, Rsymbol
# factorizations (MatrixAlgebraKit style)
export left_orth, right_orth, left_null, qr_compact, svd_compact, svd_trunc,
    svd_vals, truncrank, trunctol, truncerror, notrunc
# contraction primitives
export @tensor, ncon, contract_pair, pair_cost, pair_workload_profile,
    space_signature,
    sector_cost_supported, sector_cost_nontrivial, sector_block_peak,
    tensor_scalar, contract_pair!, allocate_contract_pair,
    contract_pair_compatible
# Graft-defined
export FermionSector, AbelianSector, TruncationScheme, truncspec, split_svd,
    split_svd_with_error, svd_factor_leg_with_error, svd_factor_leg_report,
    absorb_on_leg, transform_leg, transform_leg_space,
    orth_factor_leg,
    trivialspace, ones_tensor,
    sector_fusion_symbol, sector_braiding_symbol

# ---------------------------------------------------------------------------
# standard impurity sector types (§2)
# ---------------------------------------------------------------------------
"""Full symmetry for production impurity runs: fℤ₂ ⊠ U(1)_N ⊠ SU(2)_S. (M3+)"""
const FermionSector = FermionParity ⊠ U1Irrep ⊠ SU2Irrep

"""Abelian downgrade: fℤ₂ ⊠ U(1)_N ⊠ U(1)_Sz. First-milestone target."""
const AbelianSector = FermionParity ⊠ U1Irrep ⊠ U1Irrep

"""The trivial (unit) space of the same kind as `V` — used as the root's parent leg."""
trivialspace(V::ElementarySpace) = oneunit(V)
trivialspace(::Type{S}) where {S<:ElementarySpace} = oneunit(S)

"""
    sector_fusion_symbol(::Type{Q}) -> Symbol

TensorKit fusion structure of the sector type `Q`, reduced to the vocabulary
upper layers may branch on: `:unique` (abelian, one fusion outcome),
`:multiplicity_free` (non-abelian with trivial fusion multiplicities), or
`:generic` (explicit fusion multiplicities). Upper layers never import
TensorKit style types directly (§9.13); this adapter owns that coupling.
"""
function sector_fusion_symbol(::Type{Q}) where {Q<:TensorKit.Sector}
    style = TensorKit.FusionStyle(Q)
    style isa TensorKit.UniqueFusion && return :unique
    style isa TensorKit.SimpleFusion && return :multiplicity_free
    return :generic
end

"""
    sector_braiding_symbol(::Type{Q}) -> Symbol

TensorKit braiding structure of the sector type `Q`, reduced to `:symmetric`
(bosonic or fermionic; the braiding squares to the identity), `:anyonic`, or
`:none` (no braiding available). See [`sector_fusion_symbol`](@ref).
"""
function sector_braiding_symbol(::Type{Q}) where {Q<:TensorKit.Sector}
    style = TensorKit.BraidingStyle(Q)
    style isa TensorKit.SymmetricBraiding && return :symmetric
    style isa TensorKit.Anyonic && return :anyonic
    return :none
end

# ---------------------------------------------------------------------------
# TensorKit runtime adapter
# ---------------------------------------------------------------------------

"""
    tensor_transformer_threads() -> Int

Return TensorKit's process-global transformer thread count. Transformer
threads apply only to graded/fusion-tree coordinate transforms; TensorKit
v0.17 sector-block `mul!` execution remains serial.

This unexported adapter is the only Graft location that calls TensorKit's
internal transformer-thread API.
"""
tensor_transformer_threads() = TensorKit.get_num_transformer_threads()

"""
    set_tensor_transformer_threads!(threads::Int) -> Int

Set TensorKit's process-global transformer thread count. Callers must treat
this as process-startup configuration, not solver-local state.
"""
function set_tensor_transformer_threads!(threads::Int)
    threads >= 1 ||
        throw(ArgumentError("transformer threads must be positive"))
    threads <= Base.Threads.nthreads() || throw(ArgumentError(
        "transformer threads must not exceed Julia thread count " *
        "$(Base.Threads.nthreads())",
    ))
    return TensorKit.set_num_transformer_threads(threads)
end

"""
    ones_tensor(T, cod::ProductSpace) -> Tensor

Rank-N tensor (empty domain) with every fusion-tree coefficient of the trivial
coupled sector set to one. Used as the root cap closing ket/op/bra unit or
global-charge legs. Exact for abelian sectors (dim-1 trivial blocks).
TODO(M3): audit normalization conventions for non-abelian sectors (SU(2) caps
carry √dim factors in the fusion-tree basis).
"""
function ones_tensor(::Type{T}, cod::ProductSpace) where {T<:Number}
    t = zeros(T, cod)
    for (_, b) in blocks(t)
        fill!(b, one(T))
    end
    return t
end

# ---------------------------------------------------------------------------
# Compiled-contraction primitives
# ---------------------------------------------------------------------------

"""
    contract_pair(A, pA, conjA, B, pB, conjB, pAB) -> TensorMap

Execute one pre-planned binary tensor contraction. `pA`, `pB`, and `pAB` are
TensorOperations' expert-mode index partitions, so upper layers can compile
leg bookkeeping once and keep the Krylov hot path free of ncon label parsing.

`Backend` deliberately accepts only structural index data here: it must not
depend on `Contractions.Planning.PairStep` (L0 stays below L2).
"""
function contract_pair(A::AbstractTensorMap, pA::Tuple, conjA::Bool,
                       B::AbstractTensorMap, pB::Tuple, conjB::Bool,
                       pAB::Tuple)
    return TensorOperations.tensorcontract(A, pA, conjA, B, pB, conjB, pAB)
end

"""
    allocate_contract_pair(A, pA, conjA, B, pB, conjB, pAB) -> TensorMap

Allocate a TensorKit destination with the exact type and space required by a
planned binary contraction. Planning owns reuse policy; this L0 helper keeps
the TensorOperations allocation API below the contraction executor.
"""
function allocate_contract_pair(A::AbstractTensorMap, pA::Tuple, conjA::Bool,
                                B::AbstractTensorMap, pB::Tuple, conjB::Bool,
                                pAB::Tuple)
    T = TensorOperations.promote_contract(scalartype(A), scalartype(B))
    return TensorOperations.tensoralloc_contract(T, A, pA, conjA, B, pB, conjB,
                                                  pAB, Val(false))
end

"""Whether `C` can be the in-place destination for this planned pair."""
function contract_pair_compatible(C::AbstractTensorMap,
                                  A::AbstractTensorMap, pA::Tuple, conjA::Bool,
                                  B::AbstractTensorMap, pB::Tuple, conjB::Bool,
                                  pAB::Tuple)
    T = TensorOperations.promote_contract(scalartype(A), scalartype(B))
    Ctype = TensorOperations.tensorcontract_type(T, A, pA, conjA,
                                                  B, pB, conjB, pAB)
    Cspace = TensorOperations.tensorcontract_structure(A, pA, conjA,
                                                        B, pB, conjB, pAB)
    return C isa Ctype && space(C) == Cspace
end

"""
    contract_pair!(C, A, pA, conjA, B, pB, conjB, pAB, α=1, β=0) -> C

Accumulate one pre-planned binary contraction directly into the caller-owned
destination `C`.  This is deliberately an L0 wrapper around TensorOperations'
expert API: upper layers retain compiled leg partitions but do not need to
know its allocation or backend details.  `C` must be distinct from both input
maps, as required by TensorOperations.
"""
function contract_pair!(C::AbstractTensorMap,
                        A::AbstractTensorMap, pA::Tuple, conjA::Bool,
                        B::AbstractTensorMap, pB::Tuple, conjB::Bool,
                        pAB::Tuple, α::Number=1, β::Number=0;
                        allocator=nothing)
    if allocator === nothing
        return TensorOperations.tensorcontract!(C, A, pA, conjA, B, pB, conjB,
                                                 pAB, α, β)
    end
    return TensorOperations.tensorcontract!(C, A, pA, conjA, B, pB, conjB,
                                             pAB, α, β,
                                             TensorOperations.DefaultBackend(),
                                             allocator)
end

"""
    tensor_scalar(t::AbstractTensorMap) -> Number

L0 wrapper for TensorOperations' scalar conversion. Planned scalar networks
must use this only after their final rank-zero TensorMap is produced, matching
`ncon`'s public return convention without teaching upper layers TensorKit's
scalar API.
"""
tensor_scalar(t::AbstractTensorMap) = TensorOperations.tensorscalar(t)

"""
    space_signature(x) -> UInt

Hash the immutable codomain/domain structure of a TensorMap or TensorMapSpace.
Compiled contraction plans are shape-only artifacts: tensor values never enter
their cache identity.
"""
space_signature(x) = hash((codomain(x), domain(x)))

"""
    sector_cost_supported(W::TensorMapSpace) -> Bool

Whether the Phase-3 block-GEMM cost model is exact and applicable to the
sector type of `W`.  It is deliberately restricted to `UniqueFusion` **and
`SymmetricBraiding`** (trivial, U(1), Z₂, fermion parity, and their compatible
abelian products): in that regime every sector has quantum dimension one,
permutations are well-defined, and TensorKit's binary `mul!` is precisely a
collection of independent dense GEMMs.  Non-abelian spaces use the Phase-2
dense model.  Planar-only and anyonic spaces require a future planar
TensorOperations executor path: this predicate deliberately does not claim
that the current regular `contract_pair` wrapper can execute them.  The
Phase-3 v1 permutation coefficient is consequently fixed to zero rather than
silently pretending to price anyonic braids.
"""
sector_cost_supported(W::TensorMapSpace) =
    TensorKit.FusionStyle(TensorKit.sectortype(W)) isa TensorKit.UniqueFusion &&
    TensorKit.BraidingStyle(TensorKit.sectortype(W)) isa TensorKit.SymmetricBraiding

"""
    sector_cost_nontrivial(W::TensorMapSpace) -> Bool

Whether `W` has a Phase-3-eligible symmetry *and* an actual nontrivial sector
split.  A U(1)/Z₂ *type* alone is not enough: a charge-constrained map can
still contain exactly one dense block with the same payload as its ordinary
codomain-by-domain matrix.  Planning deliberately avoids structural HomSpace
composition in that dense-equivalent case.  This keeps pure dimension-only
fixtures and single-sector charge maps useful while avoiding planning work on
a cost model that cannot change their order.
"""
function sector_cost_nontrivial(W::TensorMapSpace)
    sector_cost_supported(W) || return false
    # `dim(W)` is TensorKit's stored HomSpace payload (Σ block rows × block
    # columns), while this product is the sector-blind dense payload.  Either
    # a payload reduction or multiple actual blocks can change Phase-3's cost.
    dense_payload = big(dim(codomain(W))) * big(dim(domain(W)))
    nblocks = count(q -> TensorKit.hasblock(W, q), TensorKit.blocksectors(W))
    return nblocks > 1 || big(dim(W)) != dense_payload
end

"""
    sector_block_peak(W::TensorMapSpace) -> Float64

Largest stored matrix block of a TensorKit HomSpace.  This is a structural
query only; no TensorMap data is allocated.  Phase 3 uses it to include input
maps in the per-plan largest-block diagnostic.
"""
function sector_block_peak(W::TensorMapSpace)
    largest = 0.0
    for q in TensorKit.blocksectors(W)
        largest = max(largest,
                      Float64(TensorKit.blockdim(codomain(W), q)) *
                      Float64(TensorKit.blockdim(domain(W), q)))
    end
    return largest
end

function _conjugated_structure(W::TensorMapSpace, p::Tuple, conjW::Bool)
    conjW || return W, p
    # Use TensorKit's index remapping rather than reproducing its flat-leg
    # convention by hand: an input flat leg is represented as dual(domain),
    # and adjoint swaps the codomain/domain index ranges.
    return adjoint(W), TensorKit.adjointtensorindices(W, p)
end

"""
    pair_cost(A::TensorMapSpace, pA, conjA, B::TensorMapSpace, pB, conjB, pAB)

Return exact, allocation-free block metadata for one TensorKit binary
contraction.  `output` is the exact output HomSpace after the requested final
partition.  For unique-fusion sector types, `sector_flops` is the sum of the
actual per-sector GEMM costs `Σ_q 2m_qk_qn_q`; `output_elements` is the exact
symmetry-reduced stored payload of the output; and `largest_block_elements`
is the largest GEMM result block.  `output_largest_block_elements` records the
largest block after `pAB`'s final repartition, while `peak_block_elements` is
their maximum and is the safe live-block diagnostic for Planning.  The three
`*_stored_elements` fields expose the known full-payload transform layouts for
Planning's live-memory model: the two matrix-product operands and the product
before final output repartition.

The block loop intentionally follows the *matrix-product* structure
`compose(permute(A, pA), permute(B, pB))`, not the final repartitioned output:
the latter can fuse those GEMM sectors differently and is not a record of the
work TensorKit executed.
"""
function pair_cost(A::TensorMapSpace, pA::Tuple, conjA::Bool,
                   B::TensorMapSpace, pB::Tuple, conjB::Bool,
                   pAB::Tuple)
    A′, pA′ = _conjugated_structure(A, pA, conjA)
    B′, pB′ = _conjugated_structure(B, pB, conjB)
    LA = TensorKit.permute(A′, pA′)
    LB = TensorKit.permute(B′, pB′)
    product_space = TensorKit.compose(LA, LB)
    output = TensorOperations.tensorcontract(A, pA, conjA, B, pB, conjB, pAB)

    supported = sector_cost_supported(A′) && sector_cost_supported(B′)
    flops = 0.0
    nblocks = 0
    largest = 0.0
    for q in TensorKit.blocksectors(product_space)
        # `product_space` describes exactly the blocks visited by TensorKit's
        # `mul!`; the two guards make a malformed structural call fail as an
        # empty/unsupported profile rather than inventing a block cost.
        TensorKit.hasblock(LA, q) && TensorKit.hasblock(LB, q) || continue
        m = TensorKit.blockdim(codomain(LA), q)
        k = TensorKit.blockdim(domain(LA), q)
        k == TensorKit.blockdim(codomain(LB), q) ||
            throw(ArgumentError("incompatible planned sector block $q"))
        n = TensorKit.blockdim(domain(LB), q)
        flops += 2.0 * m * k * n
        largest = max(largest, Float64(m) * n)
        nblocks += 1
    end
    output_largest = sector_block_peak(output)
    return (output=output,
            sector_flops=supported ? flops : NaN,
            output_elements=Float64(dim(output)),
            left_permuted_stored_elements=Float64(dim(LA)),
            right_permuted_stored_elements=Float64(dim(LB)),
            product_stored_elements=Float64(dim(product_space)),
            block_count=nblocks,
            largest_block_elements=largest,
            output_largest_block_elements=output_largest,
            peak_block_elements=max(largest, output_largest),
            supported=supported)
end

"""
    pair_workload_profile(A, pA, conjA, B, pB, conjB, pAB)

Return the exact structural GEMM block dimensions and transform payload sizes
for one planned TensorKit pair contraction. This is Tier-0 observability for
production workload histograms; it executes no numerical contraction.
"""
function pair_workload_profile(A::TensorMapSpace, pA::Tuple, conjA::Bool,
                               B::TensorMapSpace, pB::Tuple, conjB::Bool,
                               pAB::Tuple)
    A′, pA′ = _conjugated_structure(A, pA, conjA)
    B′, pB′ = _conjugated_structure(B, pB, conjB)
    LA = TensorKit.permute(A′, pA′)
    LB = TensorKit.permute(B′, pB′)
    product_space = TensorKit.compose(LA, LB)
    output = TensorOperations.tensorcontract(
        A, pA, conjA, B, pB, conjB, pAB)
    gemms = NamedTuple[]
    for q in TensorKit.blocksectors(product_space)
        TensorKit.hasblock(LA, q) && TensorKit.hasblock(LB, q) || continue
        m = TensorKit.blockdim(codomain(LA), q)
        k = TensorKit.blockdim(domain(LA), q)
        k == TensorKit.blockdim(codomain(LB), q) ||
            throw(ArgumentError("incompatible planned sector block $q"))
        n = TensorKit.blockdim(domain(LB), q)
        push!(gemms, (; sector=q, m=Int(m), k=Int(k), n=Int(n)))
    end
    transforms = (;
        left_permuted_elements=Int(dim(LA)),
        right_permuted_elements=Int(dim(LB)),
        product_elements=Int(dim(product_space)),
        output_elements=Int(dim(output)),
    )
    return (; output, gemms, transforms)
end

pair_workload_profile(A::AbstractTensorMap, pA::Tuple, conjA::Bool,
                      B::AbstractTensorMap, pB::Tuple, conjB::Bool,
                      pAB::Tuple) =
    pair_workload_profile(
        space(A), pA, conjA, space(B), pB, conjB, pAB)

pair_workload_profile(A::TensorMapSpace, pA::Tuple, conjA::Bool,
                      B::AbstractTensorMap, pB::Tuple, conjB::Bool,
                      pAB::Tuple) =
    pair_workload_profile(
        A, pA, conjA, space(B), pB, conjB, pAB)

pair_workload_profile(A::AbstractTensorMap, pA::Tuple, conjA::Bool,
                      B::TensorMapSpace, pB::Tuple, conjB::Bool,
                      pAB::Tuple) =
    pair_workload_profile(
        space(A), pA, conjA, B, pB, conjB, pAB)

"""
    pair_cost(dimsA, openA, contractA, dimsB, openB; memory_weight=0) -> Float64

Dense estimate for a binary contraction. This is intentionally sector-blind:
Phase 2 uses it for the dimensions-only planner, while sector-aware block costs
remain a Phase-3 concern. `memory_weight` prices the output intermediate in
elements; callers that need the two terms separately retain them in Planning.
"""
function pair_cost(dimsA::AbstractVector{<:Integer}, openA, contractA,
                   dimsB::AbstractVector{<:Integer}, openB;
                   memory_weight::Real=0)
    out_a = _dimprod(dimsA, openA)
    contracted = _dimprod(dimsA, contractA)
    out_b = _dimprod(dimsB, openB)
    flops = out_a * contracted * out_b
    peak = out_a * out_b
    return flops + Float64(memory_weight) * peak
end

@inline function _dimprod(dims::AbstractVector{<:Integer}, inds)
    p = 1.0
    for i in inds
        p *= Float64(dims[i])
    end
    return p
end

# ---------------------------------------------------------------------------
# TruncationScheme — the single truncation entry point (§9.5)
# ---------------------------------------------------------------------------
"""
    TruncationScheme(; maxdim, atol, rtol, discarded_weight)

The only sanctioned way to truncate anywhere in Graft (global constraint §9.5):
sector-resolved singular value spectra all pass through here, so policy (incl.
future LBO semantics on PP bonds) is defined in one place.

PyTreeNet `util/tensor_splitting.SVDParameters` mapping:
`max_bond_dim → maxdim`, `rel_tol → rtol` (relative to the largest singular
value), `total_tol → atol`. `discarded_weight` bounds the relative 2-norm error
of the discarded spectrum.
"""
Base.@kwdef struct TruncationScheme
    maxdim::Int = typemax(Int)
    atol::Float64 = 0.0
    rtol::Float64 = 0.0
    discarded_weight::Float64 = 0.0
end

const NO_TRUNCATION = TruncationScheme()

"""Convert a `TruncationScheme` into a MatrixAlgebraKit truncation strategy."""
function truncspec(ts::TruncationScheme)
    strat = nothing
    combine(a, b) = a === nothing ? b : a & b
    ts.maxdim < typemax(Int) && (strat = combine(strat, truncrank(ts.maxdim)))
    (ts.atol > 0 || ts.rtol > 0) && (strat = combine(strat, trunctol(; atol=ts.atol, rtol=ts.rtol)))
    ts.discarded_weight > 0 && (strat = combine(strat, truncerror(; rtol=ts.discarded_weight)))
    return strat === nothing ? notrunc() : strat
end

"""
    split_svd_with_error(t, ts::TruncationScheme) -> (U, S, Vᴴ, discarded_norm)

Truncated SVD across the codomain|domain split of `t` (permute first to choose
the split). This is the single `TruncationScheme`-controlled SVD entry point
for callers that must retain the discarded 2-norm in a numerical report.
"""
split_svd_with_error(t::AbstractTensorMap, ts::TruncationScheme=NO_TRUNCATION) =
    svd_trunc(t; trunc=truncspec(ts))

"""
    split_svd(t, ts::TruncationScheme) -> (U, S, Vᴴ)

Three-factor convenience form of [`split_svd_with_error`](@ref). It preserves
the established internal contract while TensorKit 0.17's `svd_trunc` also
returns a discarded norm.
"""
function split_svd(t::AbstractTensorMap, ts::TruncationScheme=NO_TRUNCATION)
    U, S, Vᴴ, _ = split_svd_with_error(t, ts)
    return U, S, Vᴴ
end

# ---------------------------------------------------------------------------
# rank-generic leg utilities
#
# These two primitives make gauge moves (and everything else that touches a
# single leg of an arbitrary-rank node tensor) expressible without @tensor
# rank-specialization: permute the target leg to the domain, act, permute back.
# ---------------------------------------------------------------------------

# permutation that restores original index order after (others..., k) reshuffle
function _restore_perm(N::Int, No::Int, k::Int)
    pos(j) = j < k ? j : (j == k ? N : j - 1)
    p1 = ntuple(j -> pos(j), No)
    p2 = ntuple(j -> pos(No + j), N - No)
    return (p1, p2)
end

_others(N::Int, k::Int) = ntuple(j -> j < k ? j : j + 1, N - 1)

"""
    absorb_on_leg(A, C, k) -> A′

Contract `C :: V_new ← V_old` into codomain leg `k` of `A` (which must have
space `V_old`), i.e. `A′ = (id ⊗ … ⊗ C ⊗ … ⊗ id) ∘ A` — but at
permute+GEMM cost instead of materializing the product operator.
Leg `k` of the result has space `V_new`.
"""
function absorb_on_leg(A::AbstractTensorMap, C::AbstractTensorMap, k::Int)
    N, No = numind(A), numout(A)
    1 <= k <= No || throw(ArgumentError("leg $k is not a codomain leg (numout=$No)"))
    domain(C)[1] == space(A, k) ||
        throw(SpaceMismatch("absorb_on_leg: domain of C ($(domain(C)[1])) ≠ leg $k of A ($(space(A, k)))"))
    t = permute(A, (_others(N, k), (k,)))          # :: others ← dual(V_old)
    t = t * transpose(C)                           # :: others ← dual(V_new)
    return permute(t, _restore_perm(N, No, k))
end

"""
    transform_leg(A, C, k) -> A′

Apply `C :: V_new ← V_old` to arbitrary flat leg `k` of `A`, preserving the
original flat-leg order and codomain/domain partition. Codomain legs use the
specialized [`absorb_on_leg`](@ref) path; domain legs use one expert-mode
TensorOperations contraction. This is an exact structural transformation,
not a truncation.
"""
function transform_leg(A::AbstractTensorMap, C::AbstractTensorMap, k::Int)
    N, No = numind(A), numout(A)
    1 <= k <= N || throw(ArgumentError("leg $k is outside tensor rank $N"))
    domain(C)[1] == space(A, k) ||
        throw(SpaceMismatch("transform_leg: domain of C ($(domain(C)[1])) ≠ leg $k of A ($(space(A, k)))"))
    k <= No && return absorb_on_leg(A, C, k)

    pA = (_others(N, k), (k,))
    # C's second flat leg is dual(V_old); its first is the new open V_new.
    pC = ((2,), (1,))
    order = (ntuple(identity, k - 1)..., N,
             ntuple(i -> k + i - 1, N - k)...)
    pAC = (Tuple(order[1:No]), Tuple(order[(No + 1):end]))
    return contract_pair(A, pA, false, C, pC, false, pAC)
end

"""
    transform_leg_space(A, Vnew, k) -> TensorMapSpace

Shape-only counterpart of [`transform_leg`](@ref). Replace flat leg `k` by
`Vnew` using TensorOperations' structural contraction, without allocating a
tensor payload. `A` may be a tensor or a TensorMapSpace.
"""
function transform_leg_space(A, Vnew::ElementarySpace, k::Int)
    W = A isa AbstractTensorMap ? space(A) : A
    N, No = numind(W), numout(W)
    1 <= k <= N || throw(ArgumentError("leg $k is outside tensor rank $N"))
    Vold = W[k]
    C = Vnew ← Vold
    pA = (_others(N, k), (k,))
    pC = ((2,), (1,))
    order = (ntuple(identity, k - 1)..., N,
             ntuple(i -> k + i - 1, N - k)...)
    pAC = (Tuple(order[1:No]), Tuple(order[(No + 1):end]))
    return TensorOperations.tensorcontract(W, pA, false, C, pC, false, pAC)
end

"""
    orth_factor_leg(A, k) -> (Q, C)

Orthogonal factorization of `A` "against" codomain leg `k`:
`A = absorb_on_leg(Q, transpose(C)?, k)`-wise, concretely
`permute(A, (others, (k,))) = Q̃ ∘ C` with `Q̃` isometric, `Q` = `Q̃` permuted
back to `A`'s index layout (leg `k` becomes the new bond, space `dual(Y)`),
and `C :: Y ← dual(V_old)`.

Used to move the orthogonality center *into* the direction of leg `k`:
the caller absorbs `transpose(C) :: V_old ← dual(Y)` into the neighbour's
parent leg.
"""
function orth_factor_leg(A::AbstractTensorMap, k::Int)
    N, No = numind(A), numout(A)
    1 <= k <= No || throw(ArgumentError("leg $k is not a codomain leg (numout=$No)"))
    t = permute(A, (_others(N, k), (k,)))          # :: others ← dual(V_old)
    Q̃, C = left_orth(t)                            # Q̃ :: others ← Y isometric, C :: Y ← dual(V_old)
    Q = permute(Q̃, _restore_perm(N, No, k))        # leg k has space dual(Y)
    return Q, C
end

"""
    svd_factor_leg_with_error(A, k, ts::TruncationScheme)
        -> (Q, C, discarded_norm)

Truncated analogue of [`orth_factor_leg`](@ref): the same
`permute(A, (others, (k,)))` split is factored by a `TruncationScheme`-
controlled SVD instead of a plain QR. `Q` is isometric away from leg `k`,
`C = S * Vᴴ :: Y ← dual(V_old)` carries the retained weight, and
`discarded_norm` is the 2-norm of the discarded spectrum. With
`NO_TRUNCATION` this reproduces the exact factorization up to gauge.
"""
function svd_factor_leg_with_error(A::AbstractTensorMap, k::Int,
                                   ts::TruncationScheme)
    N, No = numind(A), numout(A)
    1 <= k <= No || throw(ArgumentError("leg $k is not a codomain leg (numout=$No)"))
    t = permute(A, (_others(N, k), (k,)))          # :: others ← dual(V_old)
    U, S, Vᴴ, discarded = split_svd_with_error(t, ts)
    Q = permute(U, _restore_perm(N, No, k))        # leg k has space dual(Y)
    return Q, S * Vᴴ, Float64(discarded)
end

"""
    svd_factor_leg_report(A, k, policy) -> (Q, link, report)

Use the same truncation policy as `svd_factor_leg_with_error`, keeping the
discarded sector spectra and the active restriction from one compact SVD.
"""
function svd_factor_leg_report(A::AbstractTensorMap, k::Int, ts::TruncationScheme)
    N, No = numind(A), numout(A)
    1 <= k <= No || throw(ArgumentError("leg $k is not a codomain leg (numout=$No)"))
    t = permute(A, (_others(N, k), (k,)))
    factors = svd_compact(t)
    mak = TensorKit.MatrixAlgebraKit
    (U, S, Vᴴ), selected = mak.truncate(TensorKit.svd_trunc!, factors, truncspec(ts))
    values = mak.diagview(factors[2])
    tails = Pair{sectortype(spacetype(A)),Vector{eltype(factors[2])}}[]
    for (q, v) in pairs(values)
        kept = falses(length(v))
        kept[selected[q]] .= true
        dropped = v[.!kept]
        isempty(dropped) || push!(tails, q => dropped)
    end

    retained = dim(domain(U))
    full = dim(domain(factors[1]))
    disposition = if retained == full
        :none
    elseif ts.maxdim == typemax(Int)
        :tolerance
    else
        tolerance = truncspec(TruncationScheme(;
            ts.atol, ts.rtol, ts.discarded_weight))
        tolerance_selected = mak.findtruncated_svd(values, tolerance)
        tolerance_rank = sum(
            dim(q) * length(v[tolerance_selected[q]]) for (q, v) in pairs(values);
            init=0)
        retained < tolerance_rank ? :cap : :tolerance
    end
    discarded_norm = mak.truncation_error(values, selected)
    Q = permute(U, _restore_perm(N, No, k))
    return Q, S * Vᴴ, (; tails, discarded_norm, disposition)
end

end # module Backend
