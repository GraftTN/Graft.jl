using GraftTestUtils: product_ttns

const FIVE_BATH_MODES = ((:d_up, :u1, :u2, :u3, :u4, :u5),
                         (:d_dn, :b1, :b2, :b3, :b4, :b5))

function five_bath_model(layout::Symbol)
    layout in LAYOUTS || throw(ArgumentError("unknown layout $layout; expected one of $LAYOUTS"))
    U = SIAMHandoff.INTERACTION
    levels = Dict(:d_up => -U / 2, :d_dn => -U / 2)
    hops = Tuple{Symbol,Symbol,Float64}[]
    for (impurity, a, b, c, d, e) in FIVE_BATH_MODES
        push!(hops, (impurity, a, 0.5))
        if layout === :direct
            # Fold the four-site chain beyond `a` into two parity branches.
            levels[d], levels[e] = 0.5, -0.5
            append!(hops, [(a, b, sqrt(1 / 8)), (a, c, sqrt(1 / 8)),
                           (b, d, 0.5), (c, e, 0.5)])
        else
            append!(hops, [(a, b, 0.5), (b, c, 0.5), (c, d, 0.5), (d, e, 0.5)])
        end
    end
    edges = [:d_up => :d_dn]
    append!(edges, (a => b for (a, b, _) in hops))
    return (; topology=TreeTopology(:d_up, edges), hops, levels)
end

function five_bath_ed(model, sitebits)
    up, down = sitebits[:d_up], sitebits[:d_dn]
    up_mask, down_mask = map(spin -> sum(sitebits[s] for s in spin), FIVE_BATH_MODES)
    occupied(bits, site) = !iszero(bits & site)
    jw_sign(bits, site) = isodd(count_ones(bits & (site - 1))) ? -1 : 1
    function sector(nup, ndn)
        return [bits for bits in 0:((1 << length(sitebits)) - 1)
                if count_ones(bits & up_mask) == nup && count_ones(bits & down_mask) == ndn]
    end
    levels = [(sitebits[s], level) for (s, level) in model.levels]
    hops = [(sitebits[a], sitebits[b], amplitude) for (a, b, amplitude) in model.hops]
    U = SIAMHandoff.INTERACTION
    function diagonalize(masks)
        index = Dict(bits => i for (i, bits) in enumerate(masks))
        H = zeros(length(masks), length(masks))
        for (col, bits) in enumerate(masks)
            H[col, col] = U * occupied(bits, up) * occupied(bits, down) +
                          sum(level * occupied(bits, site) for (site, level) in levels)
            for (a, b, amplitude) in hops
                occupied(bits, a) == occupied(bits, b) && continue
                source, target = occupied(bits, a) ? (a, b) : (b, a)
                removed = bits ⊻ source
                row = index[removed | target]
                H[row, col] += amplitude * jw_sign(bits, source) * jw_sign(removed, target)
            end
        end
        return eigen(Symmetric(H)), index
    end

    half_filled, particle = sector(3, 3), sector(4, 3)
    ground, _ = diagonalize(half_filled)
    spectrum, index = diagonalize(particle)
    seed = zeros(length(particle))
    for (i, bits) in enumerate(half_filled)
        occupied(bits, up) && continue
        seed[index[bits | up]] = jw_sign(bits, up) * ground.vectors[i, 1]
    end
    ed = (; energy=ground.values[1], seed=normalize(seed), spectrum,
          number_up=[occupied(bits, up) for bits in particle],
          number_dn=[occupied(bits, down) for bits in particle])
    return ed, particle
end

"Twelve physical sites and ED restricted to the two relevant spin sectors."
function five_bath_fixture(layout::Symbol)
    settings = HandoffSettings()
    model, ops = five_bath_model(layout), SIAMHandoff.number_fermion_ops()
    tree = model.topology
    H, physical = SIAMHandoff.hamiltonian(model, ops)
    # The first site in the tree's storage order is the least significant bit.
    sitebits = Dict(nodeid(tree, n) => 1 << (n - 1) for n in 1:nnodes(tree))
    product(bits) = product_ttns(ComplexF64, tree, physical,
        Dict(site => iszero(bits & mask) ? ops.empty : ops.filled for (site, mask) in sitebits))
    filled = (:d_up, :u2, :u4, :b1, :b3, :b5)
    ground = product(sum(sitebits[s] for s in filled))
    dmrg2!(ground, H; trunc=settings.ground_trunc, nsweeps=settings.ground_nsweeps,
           tol=settings.ground_solver_tol, verbose=false)
    ground_energy = real(expect(ground, H)) / norm(ground)^2
    seed = move_center!(apply_local(ground, ops.Cd, :d_up), tree.root)
    truncate_sweep!(seed, settings.seed_trunc)
    Graft.normalize!(seed)
    ed, particle = five_bath_ed(model, sitebits)
    basis = [product(bits) => i for (i, bits) in enumerate(particle)]
    return (; layout, settings, ground_energy, seed, hamiltonian=H, number=ops.N, ed, basis)
end
