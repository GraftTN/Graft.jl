# Adaptive parallel basis-update and Galerkin evolution

`BasisUpdateGalerkin` is the concrete evolver; `BUG` is the exact constant
binding to that type, not a compatibility wrapper. Select an order explicitly:

```julia
ev = BasisUpdateGalerkin(
    order=ParallelBUG2V2(),
    memory_cap_bytes=2^30,
    trunc=TruncationScheme(maxdim=64, discarded_weight=1e-10))
step!(ev, state, operator, -0.01im)
report = ev.last_report
```

`ParallelBUG1` uses rank-r frozen proposal equations, old-first endpoint
frames, evolved all-old blocks, and single-new blocks from `dz * H * Y`.
`ParallelBUG2V2` is experimental. It first constructs bottom-up basis frames
and then independent top-down co-range frames. Both retain complete old
isometries even if state weights vanish. Local frozen linear ODEs evolve over
normalized step time; their exponential action includes `dz` exactly once.
No proposal reads another proposal's endpoint.

`AugmentedBUG2` is an experimental partially parallel second-order variant
(Kusch & Sulz `arXiv:2610.11747` Sec. 5.2, adapted with old-frame-retaining
Phases 1–2). It reuses the Phase-1 basis and Phase-2 co-range passes from
`ParallelBUG2V2`, then sweeps bottom-up by tree height: equal-height nodes
solve concurrently under `execution`, while each internal node evolves its
full augmented core in its children's enlarged (up to `4r`) frames rather than
forming structured single-new blocks. Prior to Phase-5 truncation, real-time
evolution under a Hermitian operator preserves both norm and energy up to
Krylov accuracy; it shares the same fermionic product-state cross-cut lock-in
boundary as `ParallelBUG2V2`.

Second-order endpoint reconciliation retains the unweighted pre-core. It
factors residuals with two-pass re-orthogonalization and extracts the new
coefficient from that residual, not by re-projecting the full endpoint.
Complementary reconstruction is Convention 1: the child residual factor is
prolonged with the plain transpose of its co-range frame. Hermitian adjoints
remain in orthogonal projectors. TensorKit permutations and oriented spaces
implement these operations without a dense physical-state representation.
Internal physical legs remain identity modes and never grow.

Structured cores contain the base block and one single-new block per virtual
child. All multi-new blocks are implicit zero. Outer hierarchical truncation
is separate from proposal/reconciliation. Only after it succeeds is the
staged state installed in the caller; a failure leaves caller tensors,
center, and prior report unchanged. A zero step performs no preparation,
truncation, mutation, or report replacement.

## Scope and diagnostics

The initial implementation supports trivial and Abelian symmetric graded
spaces, including fermion parity. State and operator scalar types must match;
convert a real state explicitly before complex-time evolution. Non-Abelian,
anyonic, distributed-state, time-dependent-operator, and GPU paths are not
implemented. TEBD and FixedBUG remain separate deferred kernels.

Execution uses `GraftParallel.SerialProposals()` by default. The explicit
`ThreadedProposals()` policy permits bounded outer fan-out, with deterministic
topology-ordered reconciliation. It requires single-threaded BLAS, Strided,
and tensor transformers to avoid nested oversubscription. The library does not silently
change process-global threading. The report distinguishes actual threaded
execution from serial fallback and records admitted memory estimates; these
are not measured peak RSS or performance claims.

Per-edge records distinguish old, basis, co-range, new-only, and endpoint
widths, including sector-wise bounds. Reported approximation errors belong to
the numerical frame threshold and are not exact identities. A diagnostic
which has not been computed is `nothing`, never a fictitious zero. In
particular, unavailable sharp-normal or co-range-compression estimates cannot
justify a general-tree order or rejection claim. Second-order normal-defect
diagnostics are not proved acceptance criteria.

The first-order normal/omitted-block estimators, truncation-scaled rejection
threshold allocation, and saturation restart are explicit open EV3 gates in
this first implementation slice. There is no automatic retry or heuristic
acceptance threshold. This boundary was confirmed during implementation;
hard memory and solver failures remain transactional.

No noise is injected into a fermionic product state. With a number/parity
conserving hopping Hamiltonian, a rank-one definite-parity product state can
remain cross-cut locked. Use an explicitly prepared entangled state or an
explicit global/two-site bootstrap when expansion is required.

## Verification boundary

The focused entrypoint is `test/bug.jl`. Dense tensors appear only in tests.
The source of the algorithm is ratified GraftHarness
`plans/core/tree-evolution-kernels/plan.v6.md`; the archived
`knowledge/proofs/tree-bug2/xcheck/plan_vs_lean.py` is an independent dense
formula cross-check, not a runtime dependency. A passing finite fixture does
not establish an unconditional modified-TTN second-order theorem, exact norm
conservation, a graded convergence theorem, or parallel speedup. In
particular, degree-three co-range and height-two multi-new obstructions must
not be tested against an unjustified universal cubic local-error threshold.
