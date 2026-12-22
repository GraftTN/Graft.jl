#!/usr/bin/env python3
"""Run the approved 8- and 12-spin Krylov comparison, one Julia process at a time.

    /opt/homebrew/bin/python3 test/fixtures/krylov_comparison/launch.py <output directory>

`--smoke` runs every stage on four spins with two schedules and one rung, to
test the scripts, not to measure anything. A run can be interrupted: finished jobs in `results.jsonl`
are skipped when it is started again with the same directory and commit.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STAGE = HERE / "run_stage.jl"

SCHEDULES = ["strict_gk", "fixed_gk", "adaptive_gk", "adaptive_gk_throughout",
             "gse_tdvp1", "gse_tdvp1_throughout", "tdvp2"]
ORDER3_EXTRA = "gse_tdvp1_order3_extra"    # tree only, labelled extra, not gated
RUNGS = 4
REPEATS = 3
PROCESS_LIMIT = 8 * 2**30      # approved: one third of this machine's memory
TIME_LIMIT = 30 * 60           # approved: per rung, in seconds
RESOLVED_BYTES = 64 * 2**20    # approved: smallest meaningful RSS difference

# Quiet-machine gate. Swap in use is recorded but does not block: most is stale.
MIN_FREE_PERCENT = 50


def command(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def machine_state():
    free = re.search(r"free percentage: (\d+)%", command("memory_pressure", "-Q"))
    pageouts = re.search(r"Pageouts:\s+(\d+)", command("vm_stat"))
    swap = re.search(r"used = ([\d.]+)M", command("sysctl", "-n", "vm.swapusage"))
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "free_percent": int(free.group(1)),
            "pageouts": int(pageouts.group(1)),
            "swap_used_bytes": int(float(swap.group(1)) * 2**20),
            "load": os.getloadavg()}


def obstacles(state):
    found = []
    others = [line for line in command("ps", "-Ao", "pid=,comm=").splitlines()
              if Path(line.split(None, 1)[1]).name.startswith("julia")]
    if others:
        found.append("other Julia processes: " + "; ".join(o.strip() for o in others))
    if state["free_percent"] < MIN_FREE_PERCENT:
        found.append(f"only {state['free_percent']}% memory free")
    return found


def rss(pid):
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(out.stdout.strip() or 0) * 1024


class Runner:
    def __init__(self, directory, smoke, force):
        self.directory, self.smoke, self.force = directory, smoke, force
        self.results = directory / "results.jsonl"
        self.commit = command("git", "-C", str(REPO), "rev-parse", "HEAD").strip()
        self.done = {}
        if self.results.exists():
            for line in self.results.read_text().splitlines():
                job = json.loads(line)
                if job["commit"] != self.commit:
                    sys.exit(f"{self.results} belongs to commit {job['commit']}")
                self.done[job["job"]] = job

    def run(self, *stage, repeat=1, time_limit=TIME_LIMIT):
        """Run one job and return its records; [] if it was stopped or crashed."""
        name = "_".join(str(Path(str(s)).name) for s in (*stage, f"r{repeat}")).replace(":", "-")
        if name in self.done:
            return self.done[name]["records"]
        before = machine_state()
        blocked = obstacles(before)
        if blocked and not self.force:
            sys.exit("machine is not quiet, stopped before " + name + ": " + ", ".join(blocked))
        # -O0 only shortens compilation of the smoke test.
        argv = ["julia", *(["-O0"] if self.smoke else []), "--startup-file=no",
                "--threads=1", "--project=" + str(REPO / "test"), str(STAGE), *map(str, stage)]
        environment = dict(os.environ, JULIA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           OMP_NUM_THREADS="1", JULIA_PKG_OFFLINE="true")
        print(f"{before['time']} {name}", flush=True)
        log = self.directory / (name + ".log")
        started, stopped = time.monotonic(), None
        with log.open("w") as output:
            process = subprocess.Popen(argv, cwd=REPO, env=environment, stdout=output,
                                       stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    if rss(process.pid) > PROCESS_LIMIT:
                        stopped = "memory limit"
                    elif time.monotonic() - started > time_limit:
                        stopped = "time limit"
                    if stopped:
                        process.kill()
                        process.wait()
                        break
                    time.sleep(0.5)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        records = [json.loads(line[len("RECORD "):]) for line in log.read_text().splitlines()
                   if line.startswith("RECORD ")]
        status = stopped or ("completed" if process.returncode == 0 and records else "crashed")
        after = machine_state()
        job = {"job": name, "commit": self.commit, "smoke": self.smoke, "argv": argv,
               "status": status, "exit_code": process.returncode,
               "wall_seconds": time.monotonic() - started, "before": before, "after": after,
               "memory_contaminated": after["pageouts"] != before["pageouts"],
               "forced_past": blocked, "records": records}
        with self.results.open("a") as output:
            output.write(json.dumps(job) + "\n")
        self.done[name] = job
        if job["memory_contaminated"]:
            print("  memory-contaminated: pages were swapped out during this job", flush=True)
        if status != "completed":
            print(f"  {status}, see {log}", flush=True)
        return records if status == "completed" else []


def climb(runner, layout, spins, reference):
    """First passing rung of every schedule; schedules without one are absent."""
    passing = {}
    schedules = ["adaptive_gk", "tdvp2"] if runner.smoke else list(SCHEDULES)
    if layout == "tree" and not runner.smoke:
        schedules.append(ORDER3_EXTRA)
    for schedule in schedules:
        for rung in range(1, 2 if runner.smoke else RUNGS + 1):
            records = runner.run("rung", layout, spins, schedule, rung, reference)
            if records:
                record = records[0]
                print(f"  {record['status']} max_error={record['max_error']}", flush=True)
                if record["status"] == "pass":
                    passing[schedule] = rung
                    break
    return passing


def rss_summary(runner, spins, passing):
    repeats = 1 if runner.smoke else REPEATS
    records = {schedule: [] for schedule in passing}
    # One round over all methods at a time, so that drift does not favour one.
    for repeat in range(1, repeats + 1):
        for schedule, rung in passing.items():
            records[schedule] += [r for r in runner.run("rss", "chain", spins, schedule, rung,
                                                        repeat=repeat)
                                  if r["status"] == "completed"]
    rows = {}
    for schedule, found in records.items():
        if len(found) < repeats:
            rows[schedule] = {"status": "incomplete", "records": found}
            continue
        peaks = [r["peak_rss_bytes"] for r in found]
        added = [r["peak_minus_baseline_bytes"] for r in found]
        spread = max(added) - min(added)
        rows[schedule] = {"peak_rss_bytes": peaks, "peak_minus_baseline_bytes": added,
                          "median_peak_bytes": statistics.median(peaks),
                          "median_added_bytes": statistics.median(added),
                          "spread_bytes": spread,
                          "peak_set_by_warmup": any(r["peak_set_by_warmup"] for r in found),
                          "resolved": statistics.median(added) > max(RESOLVED_BYTES, 3 * spread)
                          and not any(r["peak_set_by_warmup"] for r in found)}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true", help="four spins, scripts only")
    parser.add_argument("--force", action="store_true",
                        help="run although the machine is not quiet; recorded with every job")
    options = parser.parse_args()
    if not options.smoke and command("git", "-C", str(REPO), "status", "--porcelain").strip():
        sys.exit("commit or remove local changes first: measured runs need a clean commit")
    options.directory.mkdir(parents=True, exist_ok=True)
    directory = options.directory.resolve()
    runner = Runner(directory, options.smoke, options.force)

    accuracy, resource = (4, 4) if options.smoke else (8, 12)
    references = {}
    for spins in {accuracy, resource}:
        references[spins] = directory / f"reference_{spins}.toml"
        if not runner.run("reference", spins, references[spins]):
            sys.exit("the exact reference failed")

    summary = {"commit": runner.commit, "smoke": options.smoke, "accuracy": {}}
    for layout in ("chain", "tree"):
        summary["accuracy"][layout] = climb(runner, layout, accuracy, references[accuracy])
    passing = climb(runner, "chain", resource, references[resource])
    summary["resource"] = passing
    if passing:
        units = [f"{schedule}:{rung}" for schedule, rung in passing.items()]
        summary["timing"] = runner.run("timing", resource, *units,
                                       time_limit=TIME_LIMIT * len(units) * (REPEATS + 1))
        summary["rss"] = rss_summary(runner, resource, passing)
    if options.smoke:
        summary["refusals"] = runner.run("refusal", "chain", 4, 4, 50)
        summary["probe"] = [r for path in ("zip", "block_sum")
                            for r in runner.run("probe", 2, path)]
    else:
        summary["refusals"] = (runner.run("refusal", "chain", 8, 5) +
                               runner.run("refusal", "chain", 12, 4))
        summary["probe"] = [r for bond in (4, 8, 16)
                            for path in ("zip", "block_sum")
                            for r in runner.run("probe", bond, path)]
    summary["not_completed"] = {name: job["status"] for name, job in runner.done.items()
                                if job["status"] != "completed"}
    summary["memory_contaminated"] = [name for name, job in runner.done.items()
                                      if job["memory_contaminated"]]
    path = directory / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
