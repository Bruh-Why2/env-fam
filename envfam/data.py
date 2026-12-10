"""LIBERO-Goal demos by task, the held-out split, and the training batches of a run.

Copied from vla-unlearning's vlu/data.py, trimmed. The demos of a run's tasks are decoded into RAM when
the run starts (roughly 2 GB per task). Batch number t of a run depends only on (seed, its tasks, t), so
a resumed run sees the batches it would have seen without the interruption, and every run on the same
task (from base or LIBERO-GR00T, any budget) sees the same batch sequence: the runs differ only in their
start and in what may train.
"""

from contextlib import contextmanager
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from envfam.config import EMBODIMENT, GOAL_DATASET, RECIPE, VIDEO_BACKEND, instruction


@contextmanager
def _step_randomness(processor, seed: int, step: int):
    """Make image augmentation depend on the batch identity, not on worker history or prefetch."""
    py_state, np_state = random.getstate(), np.random.get_state()
    aug_seed = int(np.random.SeedSequence([seed, step]).generate_state(1)[0])
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(aug_seed)
            np.random.seed(aug_seed)
            torch.random.default_generator.manual_seed(aug_seed)  # CPU only: workers must not touch CUDA
            transform = getattr(processor, "train_image_transform", None)
            for item in [transform, *(getattr(transform, "mask_transforms", None) or [])]:
                if hasattr(item, "set_random_seed"):
                    item.set_random_seed(aug_seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def _frames_pyav(video_path: str, indices, video_backend=None, video_backend_kwargs=None) -> np.ndarray:
    """Frames `indices` of a video as RGB uint8 (N, H, W, 3), decoded with PyAV (bundles an AV1 decoder).
    Same signature as GR00T's get_frames_by_indices, which it replaces.

    One decoder thread: by default the AV1 decoder (dav1d) starts a thread pool per video, one thread per CPU
    of the job, with buffers for each; in a job already running other items, opening it failed with "Cannot
    allocate memory: avcodec_open2(libdav1d)" (dav1d reports a failed thread start that way too). AV1 decoding
    is exact, so the frames do not depend on the thread count, and these small videos decode fast on one."""
    import av

    with av.open(video_path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        frames = np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(stream)])
    return frames[np.asarray(indices)]


def process_memory() -> str:
    """This process's resident memory, peak resident memory and virtual size, for logs."""
    try:
        fields = dict(line.split(":", 1) for line in open("/proc/self/status") if line.startswith(("VmRSS", "VmHWM", "VmSize")))
    except OSError:
        return "memory unknown"
    gb = {k: int(v.split()[0]) / 2**20 for k, v in fields.items()}  # kB -> GB
    return f"RAM {gb.get('VmRSS', 0):.1f} GB (peak {gb.get('VmHWM', 0):.1f}), virtual {gb.get('VmSize', 0):.1f} GB"


def episode_loader(modality_configs: dict):
    """GR00T's episode loader for LIBERO-Goal, decoding with VIDEO_BACKEND (PyAV by default)."""
    from gr00t.data.dataset import lerobot_episode_loader
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader

    if VIDEO_BACKEND == "pyav":
        lerobot_episode_loader.get_frames_by_indices = _frames_pyav
    return LeRobotEpisodeLoader(GOAL_DATASET, modality_configs, video_backend=VIDEO_BACKEND)


class TaskDemos:
    """Demos of one task (GR00T episode DataFrames), with the usable (episode, step) pairs: steps with a
    full action chunk ahead (no padding, as in GR00T)."""

    def __init__(self, letter: str, episodes: list, action_horizon: int, label: str = ""):
        self.letter, self.episodes, self.action_horizon, self.label = letter, episodes, action_horizon, label
        self.index = [(e, s) for e, df in enumerate(episodes) for s in range(len(df) - action_horizon + 1)]

    def subset(self, positions, label: str) -> "TaskDemos":
        return TaskDemos(self.letter, [self.episodes[i] for i in positions], self.action_horizon, label)

    def __repr__(self) -> str:
        return f"TaskDemos({self.letter}{self.label}: {len(self.episodes)} demos, {len(self.index)} frames)"


def held_out_positions(letter: str, n_demos: int, n_held: int) -> list[int]:
    """Which demos of a task are held out: n_held positions drawn once from a fixed seed per task."""
    if not 0 < n_held < n_demos:
        raise ValueError(f"cannot hold out {n_held} of {n_demos} demos of task {letter}")
    rng = np.random.default_rng([RECIPE.seed, ord(letter)])
    return sorted(int(i) for i in rng.choice(n_demos, n_held, replace=False))


def split(demos: TaskDemos, n_held: int) -> tuple[TaskDemos, TaskDemos]:
    """(training demos, held-out demos) of a task."""
    held = held_out_positions(demos.letter, len(demos.episodes), n_held)
    train = [i for i in range(len(demos.episodes)) if i not in held]
    return demos.subset(train, ":train"), demos.subset(held, ":held-out")


def load_demos(modality_configs: dict, letters) -> dict[str, TaskDemos]:
    """All demos of each task in `letters`, matched by instruction."""
    loader = episode_loader(modality_configs)
    action_horizon = len(modality_configs["action"].delta_indices)
    demos = {}
    for letter in letters:
        positions = [i for i, meta in enumerate(loader.episodes_metadata)
                     if meta["tasks"][0].strip().lower() == instruction(letter)]
        if not positions:
            raise ValueError(f"no demos of task {letter} ({instruction(letter)!r}) in {GOAL_DATASET}")
        demos[letter] = TaskDemos(letter, [loader[i] for i in positions], action_horizon)
        print(f"loaded {demos[letter]}; process {process_memory()}", flush=True)
    return demos


def make_sample(processor, modality_configs: dict, demos: TaskDemos, episode: int, step: int) -> dict:
    """One processed training sample, exactly as GR00T's ShardedSingleStepDataset builds it."""
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.types import EmbodimentTag, MessageType

    step_data = extract_step_data(demos.episodes[episode], step, modality_configs, EmbodimentTag(EMBODIMENT))
    return processor([{"type": MessageType.EPISODE_STEP.value, "content": step_data}])


def batch_seed(letters) -> int:
    """The batch seed of a run: depends only on the recipe seed and the run's tasks."""
    return int(np.random.SeedSequence([RECIPE.seed, *map(ord, letters)]).generate_state(1)[0])


class Batches(Dataset):
    """Item t = batch number t of a run: `batch_size` samples, each from a task drawn uniformly from the
    run's tasks (equal expected shares), then a uniform frame of that task. Used with a DataLoader with
    batch_size=None, so worker processes build (and augment) whole batches."""

    def __init__(self, demos: dict[str, TaskDemos], processor, modality_configs, batch_size: int, num_steps: int):
        self.demos, self.processor, self.modality_configs = demos, processor, modality_configs
        self.letters = tuple(sorted(demos))
        self.batch_size, self.num_steps = batch_size, num_steps
        self.seed = batch_seed(self.letters)

    def __len__(self) -> int:
        return self.num_steps

    def picks(self, step: int) -> list[tuple[str, int, int]]:
        """The (task, episode, step) of each sample of batch `step`."""
        rng = np.random.default_rng([self.seed, step])
        out = []
        for _ in range(self.batch_size):
            letter = self.letters[rng.integers(len(self.letters))]
            episode, t = self.demos[letter].index[rng.integers(len(self.demos[letter].index))]
            out.append((letter, episode, t))
        return out

    def __getitem__(self, step: int) -> dict:
        with _step_randomness(self.processor, self.seed, step):
            samples = [make_sample(self.processor, self.modality_configs, self.demos[letter], episode, t)
                       for letter, episode, t in self.picks(step)]
            return dict(self.processor.collator(samples)["inputs"])


def fixed_batches(demos: TaskDemos, n: int, processor, modality_configs, size: int | None = None) -> list[dict]:
    """n evenly spread frames of a task, processed without augmentation, in batches of `size` (default: one
    batch): the fixed frames of the probe losses and of the change measurement."""
    was_training = processor.training
    processor.eval()
    picks = np.linspace(0, len(demos.index) - 1, n).round().astype(int)
    samples = [make_sample(processor, modality_configs, demos, *demos.index[i]) for i in picks]
    if was_training:
        processor.train()
    size = size or n
    return [dict(processor.collator(samples[i:i + size])["inputs"]) for i in range(0, n, size)]


def fixed_batch(demos: TaskDemos, n: int, processor, modality_configs) -> dict:
    return fixed_batches(demos, n, processor, modality_configs)[0]
