# One stage of the approved comparison in one process. Prints one JSON record.
#
#   julia --project=test test/fixtures/krylov_comparison/run_stage.jl <stage> ...
#
#   reference <n> <file>                       exact thermal averages
#   rung      <layout> <n> <schedule> <rung> <reference file>   errors, diagnostics
#   timing    <n> <schedule>:<rung> ...        chain; warm-up, then 3 interleaved rounds
#   rss       <layout> <n> <schedule> <rung>   propagation only, for peak RSS
#   refusal   <layout> <n> <krylovdim> [max_exact_bond]
#   probe     <bond> <zip|block_sum>           flagged 8-leaf memory case
#
# Every measuring process first runs the same method on a small instance (four
# spins, or bond 2 for the probe) and records its memory as the baseline.
# Quote times from `timing` and `probe` only. A `rung` process also compiles: its
# kernel seconds exclude compilation, but its exterior seconds do not.
include("krylov_comparison.jl")
using .KrylovComparison

emit(record) = (println("RECORD ", json(record)); flush(stdout))
ladder_rung(index) = rung_settings(SETTINGS.ladder[parse(Int, index)]...)

"""Warm up, then return the process memory now and its highest value so far."""
function warm_baseline(warm_up)
    warm_up()
    GC.gc()
    now = parse(Int, strip(read(`ps -o rss= -p $(getpid())`, String))) * 1024
    return (; baseline_rss_bytes=now, warmup_peak_rss_bytes=Int(Sys.maxrss()))
end
warm_up_schedule(schedule, rung) =
    run_schedule(comparison_problem(:chain, 4), schedule, rung; reference=thermal_reference(4))

# If the peak was already reached in the warm-up, the difference only bounds
# from above what the measured run added.
memory_record(baseline, peak) = (; baseline..., peak_rss_bytes=peak,
    peak_minus_baseline_bytes=peak - baseline.baseline_rss_bytes,
    peak_set_by_warmup=peak <= baseline.warmup_peak_rss_bytes)

function run_timing(n, entries)
    problem = comparison_problem(:chain, n)
    units = map(entries) do entry
        schedule, index = split(entry, ':')
        (Symbol(schedule), ladder_rung(index))
    end
    foreach(unit -> warm_up_schedule(unit...), units)
    first_step(record) = first(record.steps).kernel_seconds
    compile = [first(run_schedule(problem, unit...)).compile_seconds for unit in units]
    rounds = map(1:3) do _
        map(units) do unit
            GC.gc()
            record, _ = run_schedule(problem, unit...)
            record.status === :completed || error("$(unit[1]) did not complete: $(record.message)")
            record
        end
    end
    return [(; stage="timing", n, schedule=unit[1], chi=unit[2].chi, dtau=unit[2].dtau,
             warmup_compile_seconds=compile[i],
             kernel_seconds=[round[i].kernel_seconds for round in rounds],
             first_step_seconds=[first_step(round[i]) for round in rounds],
             exterior_seconds=[sum(s -> s.exterior_seconds isa Real ? s.exterior_seconds : 0.0,
                                   round[i].steps) for round in rounds],
             residual_compile_seconds=[round[i].compile_seconds for round in rounds])
            for (i, unit) in enumerate(units)]
end

function main(stage, args)
    if stage == "reference"
        write_reference(args[2], parse(Int, args[1]))
        emit((; stage, n=parse(Int, args[1]), status=:completed))
    elseif stage == "rung"
        layout, n, schedule = Symbol(args[1]), parse(Int, args[2]), Symbol(args[3])
        rung = ladder_rung(args[4])
        baseline = warm_baseline(() -> warm_up_schedule(schedule, rung))
        record, _ = run_schedule(comparison_problem(layout, n), schedule, rung;
            reference=read_reference(args[5], n), state_error=n <= 8)
        emit((; stage, rung=parse(Int, args[4]), record...,
              memory_record(baseline, Int(Sys.maxrss()))...))
    elseif stage == "timing"
        foreach(emit, run_timing(parse(Int, args[1]), args[2:end]))
    elseif stage == "rss"
        layout, n, schedule = Symbol(args[1]), parse(Int, args[2]), Symbol(args[3])
        rung = ladder_rung(args[4])
        baseline = warm_baseline(() -> warm_up_schedule(schedule, rung))
        record, _ = run_schedule(comparison_problem(layout, n), schedule, rung)
        emit((; stage, layout, n, schedule, chi=record.chi, dtau=record.dtau,
              status=record.status, message=record.message,
              compile_seconds=record.compile_seconds,
              memory_record(baseline, Int(Sys.maxrss()))...))
    elseif stage == "refusal"
        guard = length(args) > 3 ? (; max_exact_bond=parse(Int, args[4])) : (;)
        emit((; stage, strict_refusal(comparison_problem(Symbol(args[1]), parse(Int, args[2])),
                                      parse(Int, args[3]); guard...)...))
    elseif stage == "probe"
        bond, path = parse(Int, args[1]), Symbol(args[2])
        baseline = warm_baseline(() -> memory_probe(2, path; repeats=1))
        record = memory_probe(bond, path)
        peak = get(record, :peak_rss_bytes, Int(Sys.maxrss()))
        emit((; stage, record..., memory_record(baseline, peak)...))
    else
        throw(ArgumentError("unknown stage $stage"))
    end
end

main(ARGS[1], ARGS[2:end])
