"""LIBERO-Goal rollouts against a running policy server (envfam/eval/serve.py).

    python envfam/eval/libero_client.py --port 5555 --out <dir> --tasks F,G

Runs in the LIBERO simulator environment (Isaac-GR00T's libero_uv venv), CPU only. Copied from
vla-unlearning's vlu/eval/libero_client.py. Protocol: episode i of a task starts from LIBERO's fixed
initial state i, waits RECIPE.eval_wait_steps no-op steps for objects to settle, then runs the policy for
at most RECIPE.eval_max_steps env steps, executing the first RECIPE.n_action_steps actions of every
predicted chunk. Success = LIBERO's check_success at any step. Writes <out>/<task>.json per task and skips
tasks already written, so a killed rollout job can simply be rerun.

Observation/action conversion is NVIDIA's LiberoEnv (180° image flip, axis-angle state, gripper sign),
so it matches how the training data was converted.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root, for envfam.*
from envfam.config import RECIPE, TASKS, instruction  # noqa: E402

LIBERO_NOOP = [0.0] * 6 + [-1.0]  # raw LIBERO action: no motion, gripper open
RENDER_RETRIES = 4
# Time limits, so that a rollout fails instead of hanging until the job's end (GR00T's PolicyClient waits for a
# reply forever: its timeout_ms is never applied to the socket).
SERVER_START_S = 20 * 60   # the policy server loading the model (1-3 minutes normally)
REPLY_S = 5 * 60           # one action (well under a second, a few seconds with every simulator queued)
EPISODE_GAP_S = 30 * 60    # no episode finished at all for this long: something is stuck


def connect(port: int, timeout_s: float):
    """A GR00T PolicyClient whose requests fail (zmq.Again) after timeout_s instead of waiting forever."""
    import zmq
    from gr00t.policy.server_client import PolicyClient

    client = PolicyClient(host="127.0.0.1", port=port)
    client.socket.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
    client.socket.setsockopt(zmq.LINGER, 0)
    return client


def make_env(letter: str):
    """NVIDIA's LiberoEnv for a LIBERO-Goal task, plus that task's fixed initial states."""
    from gr00t.eval.sim.LIBERO.libero_env import LiberoEnv
    from libero.libero import benchmark
    from libero.libero.utils import get_libero_path

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task_id = suite.get_task_names().index(TASKS[letter])
    task = suite.get_task(task_id)
    if task.language != instruction(letter):
        raise ValueError(f"LIBERO instruction {task.language!r} != training instruction {instruction(letter)!r}")
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    return LiberoEnv(task_bddl_file=bddl, task_description=task.language), suite.get_task_init_states(task_id)


def to_policy_obs(obs: dict) -> dict:
    """One env observation -> the batched (B=1, T=1) format of Gr00tSimPolicyWrapper."""
    out = {}
    for key, value in obs.items():
        if key.startswith("video."):
            out[key] = np.asarray(value, dtype=np.uint8)[None, None]
        elif key.startswith("state."):
            out[key] = np.asarray(value, dtype=np.float32)[None, None]
        else:  # language
            out[key] = (value,)
    return out


_worker = {}  # per-process cache: the policy client and the env of the current task


def env_for(letter: str):
    """This process's env for `letter`. One env (one MuJoCo/EGL render context) per process at a time:
    vla-unlearning saw "Offscreen framebuffer is not complete" when many contexts were open; that error
    is retried after a pause, any other is raised at once."""
    current = _worker.get("env")
    if current is not None and current[0] == letter:
        return current[1], current[2]
    if current is not None:
        del _worker["env"]
        current[1]._env.close()
    for attempt in range(1, RENDER_RETRIES + 1):
        try:
            env, init_states = make_env(letter)
            break
        except Exception as error:  # mujoco.FatalError (its module exists only in the simulator env)
            if "framebuffer" not in str(error).lower() or attempt == RENDER_RETRIES:
                raise
            print(f"render context for task {letter} failed ({error}); retry {attempt}", flush=True)
            time.sleep(10 * attempt)
    _worker["env"] = (letter, env, init_states)
    return env, init_states


def run_episode(job: tuple) -> dict:
    letter, init_index, port, record, video_dir = job
    if "client" not in _worker:
        _worker["client"] = connect(port, REPLY_S)
    client = _worker["client"]
    env, init_states = env_for(letter)
    start = time.time()

    env.reset()
    env._env.set_init_state(init_states[init_index])
    for _ in range(RECIPE.eval_wait_steps):
        raw_obs, _, _, _ = env._env.step(LIBERO_NOOP)
    obs = env._process_observation(raw_obs)

    frames, success, steps = [], False, 0
    while steps < RECIPE.eval_max_steps and not success:
        action, _ = client.get_action(to_policy_obs(obs))
        for k in range(RECIPE.n_action_steps):
            obs, _, _, _, info = env.step({key: value[0, k] for key, value in action.items()})
            steps += 1
            if record:
                frames.append(obs["video.image"])
            if info["success"]:
                success = True
                break
            if steps >= RECIPE.eval_max_steps:
                break

    if record and video_dir:
        write_video(Path(video_dir) / f"{letter}_init{init_index:02d}_{'ok' if success else 'fail'}.mp4", frames)
    return {"task": letter, "init_index": init_index, "success": success, "steps": steps,
            "seconds": time.time() - start}


def write_video(path: Path, frames: list, fps: int = 20) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("h264", rate=fps)
        stream.height, stream.width = frames[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")))
        container.mux(stream.encode())


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of a success rate."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre, half = p + z * z / (2 * n), z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return max(0.0, (centre - half) / (1 + z * z / n)), min(1.0, (centre + half) / (1 + z * z / n))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", required=True, help="result directory (envfam.runs.eval_dir)")
    parser.add_argument("--tasks", required=True, help="task letters, e.g. F,G")
    parser.add_argument("--episodes", type=int, default=RECIPE.eval_episodes)
    parser.add_argument("--workers", type=int, default=4, help="parallel simulator processes")
    parser.add_argument("--videos", type=int, default=0, help="record the first N episodes of each task")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [t for t in args.tasks.split(",") if not (out / f"{t}.json").exists()]
    if not todo:
        print(f"all tasks already evaluated in {out}")
        return
    if not connect(args.port, SERVER_START_S).ping():  # waits until the server has loaded the model
        raise SystemExit(f"the policy server did not answer within {SERVER_START_S // 60} minutes")

    jobs = [(t, i, args.port, i < args.videos, str(out / "videos")) for t in todo for i in range(args.episodes)]
    results = {t: [] for t in todo}
    start = time.time()
    # A simulator process that dies mid-episode (a crash, or the kernel killing it for memory) ends the rollout
    # with an error here; multiprocessing.Pool would wait for that episode forever, until the job's time limit.
    pool = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"))
    pending = {pool.submit(run_episode, job) for job in jobs}
    while pending:
        finished, pending = wait(pending, timeout=EPISODE_GAP_S, return_when=FIRST_COMPLETED)
        if not finished:
            stop(pool, f"no episode finished for {EPISODE_GAP_S // 60} minutes: a simulator or the policy server is stuck")
        for future in finished:
            try:
                r = future.result()
            except BrokenProcessPool:
                stop(pool, "a simulator process died (crashed, or killed for memory: see the MEMORY lines in the job's output)")
            except Exception:
                traceback.print_exc()
                stop(pool, "an episode failed with the error above")
            done = results[r["task"]]
            done.append(r)
            print(f"{r['task']} init {r['init_index']:2d}: {'success' if r['success'] else 'fail'} "
                  f"({len(done)}/{args.episodes}, {time.time() - start:.0f} s)", flush=True)
            if len(done) == args.episodes:
                done.sort(key=lambda e: e["init_index"])
                n_ok = sum(e["success"] for e in done)
                summary = {"task": r["task"], "instruction": instruction(r["task"]),
                           "success_rate": n_ok / len(done), "wilson95": wilson(n_ok, len(done)),
                           "episodes": done, "sim_workers": args.workers, "seed": RECIPE.eval_seed,
                           "wall_s_since_start": time.time() - start}
                tmp = out / f"{r['task']}.json.tmp"  # atomic: the file marks the task as evaluated
                tmp.write_text(json.dumps(summary, indent=2) + "\n")
                tmp.replace(out / f"{r['task']}.json")
                print(f"== {r['task']}: SR {n_ok / len(done):.2%}", flush=True)
    pool.shutdown()


def stop(pool: ProcessPoolExecutor, why: str) -> None:
    """End the rollout now: kill the simulator processes (a stuck one would block a normal shutdown) and exit
    with an error. The tasks finished so far are kept."""
    print(f"rollout stopped: {why}; the tasks finished so far are kept", file=sys.stderr, flush=True)
    for process in (getattr(pool, "_processes", None) or {}).values():
        process.kill()
    os._exit(1)


if __name__ == "__main__":
    main()
