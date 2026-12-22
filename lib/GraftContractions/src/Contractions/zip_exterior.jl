# The pair caches reuse the scalar/fit contraction specifications, but keep
# only one pair of sources alive at a time. Grams are stored in the same
# sector-column order as Networks' local panel.
Base.@kwdef mutable struct _ZipMessages
    cap::Int
    grams::Int = 0
    sibling::Int = 0
    exterior::Int = 0
    peak::Int = 0
    sibling_peak::Int = 0
    exterior_peak::Int = 0
    double_peak::Int = 0
    up::Int = 0
    down::Int = 0
end

function _zip_message_space!(m, t, n, stage, extra)
    total = Networks._zip_admit(t, n, stage,
        m.grams + m.sibling + m.exterior + extra, m.cap)
    m.peak = max(m.peak, total)
    return nothing
end

function _zip_pair_node!(m, cache, bra, ket, n, to)
    t = cache.topo
    double = cache isa _FitDoubleCache
    # Account for an owned physical twist before lowering the local spec.
    dual_phys = hasphys(ket, n) && isdual(physspace(ket, n))
    twisted = !dual_phys ? 0 : double ? Networks._zip_bytes(cache.rightop[n]) :
              cache.operator === nothing ? Networks._zip_bytes(bra[n]) : 0
    _zip_message_space!(m, t, n, :message_inputs, twisted + sizeof(eltype(ket)))
    if double
        spec, args = _fit_double_spec(cache, bra, ket, n, to)
        if dual_phys
            # Two action output twists cancel each other. The Euclidean
            # dual-physical loop still needs one twist, unlike a sandwich.
            slot = length(args) - 2
            args = Base.setindex(args, twist(args[slot], physleg(ket, n)), slot)
        end
    elseif to == 0
        spec, args = _fit_scalar_spec(cache, bra, ket, n)
    elseif cache.operator === nothing
        spec, args = _fit_build_env_spec(cache, bra, ket, n, to)
    else
        spec, args = _fit_operator_build_env_spec(cache, bra, ket, cache.operator, n, to)
    end
    # In the double layer a left fold across all siblings leaves both
    # operator wires open per child. Let the planner interleave the layers.
    plan, _ = Planning.get_or_plan!(cache.plans, :zip_message, spec, args, eltype(ket);
                                    optimize=double)
    scratch = ceil(BigInt, plan.live_peak_bytes)
    _zip_message_space!(m, t, n, double ? :double_layer : :message, scratch)
    double && (m.double_peak = max(m.double_peak, Int(scratch)))
    return Planning.execute(plan, args)
end

function _zip_put_block!(G, E, spaces, i, j, weight)
    # Upper messages are ordered (ket state, ket op?, bra op?, bra state).
    # Bend the bra wires back in state/operator order. The open upper
    # supertrace contributes one pivotal twist on the fused primal channel.
    A = numind(E) == 2 ? repartition(E, 1, 1) :
        numind(E) == 3 ? repartition(E, 2, 1) : permute(E, ((1, 2), (4, 3)))
    A = twist(A, 1)
    numout(A) == 2 && (A = twist(A, 2))
    for (q, B) in blocks(A)
        rows = sum(k -> dim(spaces[k], q), 1:(i - 1); init=0)
        cols = sum(k -> dim(spaces[k], q), 1:(j - 1); init=0)
        I, J = rows .+ axes(B, 1), cols .+ axes(B, 2)
        dest = block(G, q)
        dest[I, J] .= weight .* B
        i == j || (dest[J, I] .= adjoint(view(dest, I, J)))
    end
end

function _zip_pair!(m, grams, spaces, needed, sources, i, j, gram)
    # For a mixed pair put the action on the ket and fill the reverse
    # block by adjoint, irrespective of the source order.
    sources[j][2] === nothing || ((i, j) = (j, i))
    a, right, ket = sources[i]
    b, left, bra = sources[j]
    t = topology(ket)
    weight = a * conj(b)
    cache = left !== nothing ? _FitDoubleCache(t, left.operator, right.operator) :
            _FitCache(t, right === nothing ? nothing : right.operator)
    if !isempty(grams) || gram === nothing
        for n in postorder(t)
            n == t.root && continue
            p = t.parent[n]
            E = _zip_pair_node!(m, cache, bra, ket, n, p)
            cache.envs[(n, p)] = E
            m.up += 1
            m.sibling += Int(Networks._zip_bytes(E))
            m.sibling_peak = max(m.sibling_peak, m.sibling)
        end
    end
    overlap = gram === nothing ? _zip_pair_node!(m, cache, bra, ket, t.root, 0) : gram[j, i]
    for n in preorder(t)
        needed[n] || continue
        for child in t.children[n]
            needed[child] || continue
            E = _zip_pair_node!(m, cache, bra, ket, n, child)
            cache.envs[(n, child)] = E
            m.down += 1
            m.exterior += Int(Networks._zip_bytes(E))
            m.exterior_peak = max(m.exterior_peak, m.grams + m.exterior)
            if haskey(grams, child)
                _zip_message_space!(m, t, child, :exterior_block, 2 * Networks._zip_bytes(E))
                _zip_put_block!(grams[child], E, spaces[child], i, j, weight)
            end
        end
        for c in t.children[n]
            m.sibling -= Int(Networks._zip_bytes(pop!(cache.envs, (c, n))))
        end
        if n != t.root
            m.exterior -= Int(Networks._zip_bytes(pop!(cache.envs, (t.parent[n], n))))
        end
    end
    empty!(cache.envs)
    m.sibling = 0
    return (i == j ? 1 : 2) * weight * overlap
end

"""
    zip_exterior_metrics(sources, children; memory_cap_bytes, gram=nothing)

Metric provider for `GraftNetworks.zip_compress`. Pass the function itself
as `metrics`; the zip supplies active, root-aligned source tuples, requested
cut child indices, remaining workspace budget and any state Gram restricted
to those active terms. The returned workspace belongs to that zip alone.

Contract sibling overlaps on the original, unprojected sources bottom-up,
then propagate the coefficient-weighted exterior Grams `W * W'` top-down
without forming `W`. Include source cross terms and the true action-action
double layer. Reuse available contractions for the target norm; never
request a double layer solely to measure the zip loss.
"""
function zip_exterior_metrics(
        sources::Tuple{Vararg{ZipSource}}, children::AbstractVector{Int};
        memory_cap_bytes::Int, gram::Union{Nothing,AbstractMatrix{<:Number}}=nothing)
    started = time_ns()
    m = _ZipMessages(; cap=memory_cap_bytes)
    isempty(sources) && return (; grams=nothing, target_norm_sq=0.0,
        target_unresolved=false, floor=0.0, stats=m, seconds=0.0)
    _, _, x = first(sources)
    t, T, S = topology(x), eltype(x), spacetype(x)
    grams = Dict{Int,AbstractTensorMap{T,S,1,1}}()
    spaces = Dict{Int,Vector{S}}()
    needed = falses(nnodes(t))
    for child in children
        spaces[child] = S[Networks._zip_raw_space(term, child) for term in sources]
        width = sum(V -> big(dim(V)), spaces[child])
        _zip_message_space!(m, t, child, :exterior_gram, width^2 * sizeof(T))
        V = foldl(⊕, spaces[child])
        G = zeros(T, V ← V)
        grams[child] = G
        m.grams += Int(Networks._zip_bytes(G))
        m.exterior_peak = m.grams
        needed[path_to_root(t, child)] .= true
    end
    measure = !isempty(children) || all(s -> s[2] === nothing, sources)
    total = scale = 0.0
    if measure
        for j in eachindex(sources), i in 1:j
            z = _zip_pair!(m, grams, spaces, needed, sources, i, j, gram)
            total += real(z)
            scale += abs(z)
        end
    end
    # Allow roundoff in the per-node contractions even for a caller-supplied
    # Gram, then in the sum of its weighted entries. Scale by the absolute
    # contributions, not by the possibly cancelling result.
    floor = eps(real(T)) * (64 * nnodes(t) + length(sources)^2) * scale
    total >= -floor || throw(ArgumentError("zip_exterior_metrics: negative target norm squared"))
    return (; grams, target_norm_sq=measure ? Float64(max(total, 0)) : nothing,
            target_unresolved=measure && total <= floor, floor, stats=m,
            seconds=(time_ns() - started) / 1e9)
end
