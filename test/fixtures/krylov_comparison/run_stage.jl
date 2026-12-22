# One stage of the approved comparison in one process. Prints one JSON record.
#
#   julia --project=test test/fixtures/krylov_comparison/run_stage.jl <stage> ...
#
#   reference <n> <file>                       exact thermal averages
#   rung      <layout> <n> <schedule> <rung> <reference file>   errors, diagnostics
#   timing    <n> <schedule>:<rung> ...        chain; warm-up, then 3 interleaved rounds
#   rss       <layout> <n> <schedule> <rung>   propagation only, for peak RSS
#   baseline  <layout> <n> <schedule>          same code at chi = 2, for peak RSS
#   refusal   <layout> <n> <krylovdim> [max_exact_bond]
#   probe     <bond>                           flagged 8-leaf memory case
# Quote times from `timing` and `probe` only. A `rung` process also compiles: its
# kernel seconds exclude compilation, but its exterior seconds do not.
include("krylov_comparison.jl")
using .KrylovComparison

emit(record) = (println("RECORD ", json(record)); flush(stdout))
ladder_rung(index) = rung_settings(SETTINGS.ladder[parse(Int, index)]...)

function run_timing(n, entries)
    problem = comparison_problem(:chain, n)
    units = map(entries) do entry
        schedule, index = split(entry, ':')
        (Symbol(schedule), ladder_rung(index))
    end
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
        record, _ = run_schedule(comparison_problem(layout, n), schedule, ladder_rung(args[4]);
            reference=read_reference(args[5], n), state_error=n <= 8)
        emit((; stage, rung=parse(Int, args[4]), record...))
    elseif stage == "timing"
        foreach(emit, run_timing(parse(Int, args[1]), args[2:end]))
    elseif stage in ("rss", "baseline")
        layout, n, schedule = Symbol(args[1]), parse(Int, args[2]), Symbol(args[3])
        problem = comparison_problem(layout, n)
        record, _ = if stage == "rss"
            run_schedule(problem, schedule, ladder_rung(args[4]))
        else
            # Two steps compile the opening and the continuation. Strict GK has no
            # cap, so its dimension is lowered to keep the baseline small.
            run_schedule(problem, schedule, rung_settings(2, SETTINGS.interval);
                         max_steps=2, strict_krylovdim=2)
        end
        emit((; stage, layout, n, schedule, chi=record.chi, dtau=record.dtau,
              status=record.status, message=record.message, peak_rss_bytes=Int(Sys.maxrss())))
    elseif stage == "refusal"
        guard = length(args) > 3 ? (; max_exact_bond=parse(Int, args[4])) : (;)
        emit((; stage, strict_refusal(comparison_problem(Symbol(args[1]), parse(Int, args[2])),
                                      parse(Int, args[3]); guard...)...))
    elseif stage == "probe"
        emit((; stage, memory_probe(parse(Int, only(args)))...))
    else
        throw(ArgumentError("unknown stage $stage"))
    end
end

main(ARGS[1], ARGS[2:end])
