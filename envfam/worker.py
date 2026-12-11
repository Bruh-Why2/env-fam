"""Runs the pilot's items (envfam/plan.py) inside one Slurm job on a GPU slice (slurm/pilot.sbatch).

    python -m envfam.worker                 run until every item is done or nothing more can run
    python -m envfam.worker --status        list the items and their state, and exit
    python -m envfam.worker --retry-failed  forget earlier failures first

Up to EF_GPU_SLOTS (default 2) GPU items (trainings, change measurements) and EF_EVAL_SLOTS (default 1)
rollout items run at once, each in its own subprocess; the next ready item in plan order fills a free
slot. Logs, under RUNS_DIR/_logs/:
    <item>.log        the item's output
    schedule.jsonl    starts and ends of items (the report tells solo from concurrent training speed by it)
    usage.jsonl       every minute: the job's memory (programs' RAM, file cache, limit, times it was hit:
                      job_memory; a hit is also printed, MEMORY: ...), the user's threads and their limit
                      (user_threads), and the running items
    workers.jsonl     each worker's start: job, GPU slice (EF_SLICE, slurm/slices.sh), slots, CPUs

A failed item is recorded in RUNS_DIR/_failed/<item>.json and skipped (with everything that needs it) until
--retry-failed. After a stop signal (Slurm's USR1 before the time limit, or TERM at it) the worker starts no
new items; items killed by the job's end are not failures: the next job resumes them (a training from its
resume.pt, a rollout from its finished tasks). Exit code: 0 all done, 1 items left that cannot run (failed
or blocked), 2 stopped with items left.

One worker at a time: RUNS_DIR/_worker.json names the job that holds the run directory; a new worker refuses
to start while that job is alive.
"""

import argparse
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import time

from envfam.config import PROJECT_DIR, RUNS_DIR
from envfam.plan import eval_todo, failed_path, file_name, is_done, items, key, state, waiting_for

JOB = os.environ.get("SLURM_JOB_ID") or f"local{os.getpid()}@{socket.gethostname()}"
SLOTS = {"gpu": int(os.environ.get("EF_GPU_SLOTS", "2")), "eval": int(os.environ.get("EF_EVAL_SLOTS", "1"))}
LOCK = RUNS_DIR / "_worker.json"
LOGS = RUNS_DIR / "_logs"
USAGE_EVERY = 60  # seconds between memory samples


def slot_of(item: dict) -> str:
    return "eval" if item["kind"] == "eval" else "gpu"


def command(item: dict) -> list[str]:
    if item["kind"] == "train":
        return [sys.executable, "-m", "envfam.train_run", "--run", item["run"]]
    if item["kind"] == "change":
        return [sys.executable, "-m", "envfam.change", "--run", item["run"]]
    return ["bash", str(PROJECT_DIR / "slurm" / "eval.sh"), item["run"], item["weights"], ",".join(eval_todo(item))]


# --- One worker at a time --------------------------------------------------------------------------------


def _alive(job: str) -> bool:
    """Whether the job holding the lock may still run. Only a definite "no" counts as dead: a process on
    another machine, or squeue failing (e.g. a controller time-out), counts as alive."""
    if job.startswith("local"):
        pid, _, host = job[len("local"):].partition("@")
        if host != socket.gethostname():
            return True
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True)
    except FileNotFoundError:
        return True
    if out.returncode != 0:
        return "Invalid job id" not in out.stderr
    return out.stdout.strip() not in ("", "COMPLETING", "COMPLETED", "CANCELLED", "FAILED", "TIMEOUT",
                                      "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "OUT_OF_MEMORY")


def _owner() -> str | None:
    try:
        return json.loads(LOCK.read_text())["job"]
    except (OSError, ValueError, KeyError):
        return None


def acquire() -> None:
    """Take the lock, created atomically (O_EXCL); a lock whose job has ended is taken over."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            owner = _owner()
            if owner == JOB:
                return
            if owner is not None and _alive(owner):
                raise SystemExit(f"job {owner} is already working on {RUNS_DIR} ({LOCK}); not starting a second worker")
            if owner is None and time.time() - LOCK.stat().st_mtime < 60:
                raise SystemExit(f"{LOCK} is being written by another worker; not starting")
            print(f"taking over the lock of job {owner}, which has ended", flush=True)
            LOCK.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as f:
            json.dump({"job": JOB, "host": socket.gethostname(), "time": time.time()}, f)
        return
    raise SystemExit(f"could not take {LOCK}")


def running_now() -> set[str]:
    """Keys of the items the lock-holding worker is running (started, not ended), if that job is alive."""
    owner, path = _owner(), LOGS / "schedule.jsonl"
    if owner is None or not path.exists() or not _alive(owner):
        return set()
    started = set()
    for line in path.read_text().splitlines():
        e = json.loads(line)
        if e.get("job") == owner:
            (started.add if e["event"] == "start" else started.discard)(e["item"])
    return started


# --- Running -------------------------------------------------------------------------------------------------


def log_event(name: str, record: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / name, "a") as f:
        f.write(json.dumps({**record, "time": time.time(), "job": JOB}) + "\n")


def _cgroup_dirs() -> list[Path]:
    """This process's memory cgroup directory (v2, or v1's memory hierarchy), then its parents up to the root."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        hierarchy, controllers, path = line.split(":", 2)
        if hierarchy == "0" and controllers == "":
            root = Path("/sys/fs/cgroup")
        elif "memory" in controllers.split(","):
            root = Path("/sys/fs/cgroup/memory")
        else:
            continue
        here = root / path.strip("/")
        return [here] + [p for p in here.parents if p.is_relative_to(root)]
    return []


def _numbers(path: Path) -> dict[str, int]:
    """The "name number" lines of a cgroup file (memory.stat, memory.events) as a dict; {} if unreadable."""
    try:
        pairs = (line.split() for line in path.read_text().splitlines())
        return {p[0]: int(p[1]) for p in pairs if len(p) == 2 and p[1].isdigit()}
    except OSError:
        return {}


def job_memory(dirs: list[Path] | None = None) -> dict:
    """The job's memory, from its cgroup ({} if unreadable), in GB:
        ram_gb    what its programs hold: everything but the file cache (shared memory counts)
        cache_gb  the file cache, which the kernel drops when programs need the room
        limit_gb  the job's limit (on the job's or the step's cgroup, above this process's own)
        oom       times an allocation reached the limit and was about to fail (v2 only)
        oom_kill  processes the kernel killed for the limit
    Slurm's MaxRSS (sacct) and memory.current include the cache, so they sit at the limit as soon as the job
    has read and written a few big files: only ram_gb and the two counts tell whether programs ran out.
    dirs: the cgroup directories, nearest first (default: this process's, _cgroup_dirs)."""
    dirs = _cgroup_dirs() if dirs is None else dirs
    if not dirs:
        return {}
    v2 = (dirs[0] / "memory.current").exists()
    try:
        used = int((dirs[0] / ("memory.current" if v2 else "memory.usage_in_bytes")).read_text())
    except (OSError, ValueError):
        return {}
    stat = _numbers(dirs[0] / "memory.stat")
    cache = stat.get("file", 0) - stat.get("shmem", 0) if v2 else stat.get("total_cache", 0) - stat.get("total_shmem", 0)
    out = {"ram_gb": round((used - cache) / 2**30, 2), "cache_gb": round(cache / 2**30, 2)}
    for d in dirs:
        try:
            limit = int((d / ("memory.max" if v2 else "memory.limit_in_bytes")).read_text())
        except (OSError, ValueError):  # unreadable, or "max": no limit at this level
            continue
        if limit >= 2**60:  # v1's "no limit"
            continue
        events = _numbers(d / ("memory.events" if v2 else "memory.oom_control"))
        out.update(limit_gb=round(limit / 2**30, 2), oom=events.get("oom"), oom_kill=events.get("oom_kill"))
        break
    return out


def user_threads() -> dict:
    """Threads of this user on this node, and the limit on them ("ulimit -u", which counts every one)."""
    uid, count = os.getuid(), 0
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                if os.stat(f"/proc/{pid}").st_uid == uid:
                    count += len(os.listdir(f"/proc/{pid}/task"))
            except OSError:  # ended meanwhile
                pass
    limit = resource.getrlimit(resource.RLIMIT_NPROC)[0]
    return {"threads": count, "thread_limit": None if limit == resource.RLIM_INFINITY else limit}


def launch(item: dict) -> subprocess.Popen:
    log = LOGS / f"{file_name(item)}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = command(item)
    print(f"[{time.strftime('%H:%M:%S')}] start {key(item)}\n    {' '.join(cmd)}\n    log {log}", flush=True)
    log_event("schedule.jsonl", {"event": "start", "item": key(item)})
    with open(log, "a") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} job {JOB}: {' '.join(cmd)}\n")
        f.flush()
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=PROJECT_DIR)


# Exit codes of a process ended by the job's TERM / KILL (directly, or as a shell's 128 + signal).
_KILLED = {-signal.SIGTERM, -signal.SIGKILL, 128 + signal.SIGTERM, 128 + signal.SIGKILL}


def finish(item: dict, proc: subprocess.Popen, started: float, stopping: bool) -> None:
    minutes = (time.time() - started) / 60
    code = proc.returncode
    log_event("schedule.jsonl", {"event": "end", "item": key(item), "exit_code": code})
    stamp = time.strftime('%H:%M:%S')
    if code == 0 and is_done(item):
        print(f"[{stamp}] done   {key(item)} ({minutes:.0f} min)", flush=True)
        return
    if stopping and code in _KILLED:
        print(f"[{stamp}] interrupted {key(item)} (exit {code}, {minutes:.0f} min): the next job resumes it", flush=True)
        return
    path = failed_path(item)
    path.parent.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{file_name(item)}.log"
    path.write_text(json.dumps({"item": item, "exit_code": code, "log": str(log), "job": JOB}, indent=2) + "\n")
    print(f"[{stamp}] FAILED {key(item)} (exit {code}, {minutes:.0f} min): see {log}", flush=True)


def print_status(plan: list[dict], running: set[str]) -> None:
    counts = {}
    for item in plan:
        s = state(item, running)
        counts[s] = counts.get(s, 0) + 1
        why = waiting_for(item) if s == "waiting" else ""
        print(f"{s:8s} {key(item)}{f'  ({why})' if why else ''}")
    print(", ".join(f"{n} {s}" for s, n in sorted(counts.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status", action="store_true", help="list the items and their state, and exit")
    parser.add_argument("--retry-failed", action="store_true", help="forget earlier failures first")
    args = parser.parse_args()
    plan = items()
    if args.status:
        print_status(plan, running_now())
        return
    acquire()
    log_event("workers.jsonl", {"slice": os.environ.get("EF_SLICE"), "gpu_slots": SLOTS["gpu"],
                                "eval_slots": SLOTS["eval"], "cpus": len(os.sched_getaffinity(0))})
    if args.retry_failed:
        for item in plan:
            failed_path(item).unlink(missing_ok=True)

    stopping = []

    def stop(signum, _frame):
        print(f"signal {signum}: starting no new items", flush=True)
        stopping.append(signum)

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, stop)

    running: dict[str, tuple[dict, subprocess.Popen, float]] = {}
    last_usage, limit_hits = 0.0, (0, 0)
    while True:
        for k, (item, proc, started) in list(running.items()):
            if proc.poll() is not None:
                finish(item, proc, started, bool(stopping))
                del running[k]
        if time.time() - last_usage >= USAGE_EVERY:
            memory = job_memory()
            log_event("usage.jsonl", {**memory, **user_threads(), "running": sorted(running)})
            last_usage = time.time()
            hits = (memory.get("oom") or 0, memory.get("oom_kill") or 0)
            if hits[0] > limit_hits[0] or hits[1] > limit_hits[1]:
                print(f"[{time.strftime('%H:%M:%S')}] MEMORY: the job reached its {memory.get('limit_gb')} GB limit "
                      f"(so far: {hits[0]} failed allocations, {hits[1]} processes killed); programs hold "
                      f"{memory.get('ram_gb')} GB now; running: {', '.join(sorted(running)) or 'nothing'}", flush=True)
                limit_hits = hits
        if stopping:
            if not running:
                left = sum(not is_done(item) for item in plan)
                print(f"stopped with {left} item(s) left; the next job continues from here", flush=True)
                raise SystemExit(2 if left else 0)
        else:
            for slot in SLOTS:
                free = SLOTS[slot] - sum(slot_of(i) == slot for i, _, _ in running.values())
                for item in plan:
                    if free <= 0:
                        break
                    if slot_of(item) == slot and state(item, set(running)) == "ready":
                        running[key(item)] = (item, launch(item), time.time())
                        free -= 1
        if not running:
            left = [item for item in plan if not is_done(item)]
            if not left:
                print("all items done", flush=True)
                return
            print(f"{len(left)} item(s) left, none can run:", flush=True)
            print_status(left, set())
            raise SystemExit(1)
        time.sleep(10)


if __name__ == "__main__":
    main()
