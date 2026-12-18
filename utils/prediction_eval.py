"""Tactile prediction error of UniVTAC evaluations, per future frame, from the per-episode debug records
(`<run dir>/results/*/model.npz`, older runs `<run dir>/debug/*/model.npz`, written by the UniVTAC cosmos3 deploy).

At every inference step s the prediction for t = s + offset is compared with the tactile observation at t, in the
latent space of the tactile target encoder (layer-normalized, mean over the latent channels and the sensors):
  e = MSE(pred(s -> t), obs(t)), averaged over all inference steps of the run.
One step is one executed action (one physics step). Only the steps with an observation at both s and t count.

Usage (from the repo root, with .venv/bin/python):

    # One or more runs; a run name directory takes its latest dated eval
    python utils/prediction_eval.py ~/proj/UniVTAC/eval_result/cosmos3/lift_can/deploy/tac-trainable_ftp1_15k_d30k-015000-ema-rtc10

    # Every run under the root, optionally only some tasks and run names containing all --match strings
    python utils/prediction_eval.py --root ~/proj/UniVTAC/eval_result/cosmos3 --tasks lift_can put_bottle_in_shelf --match c32 rtc10

    # A model with other future frame offsets (the debug records do not store them), e.g. +2,+4,+8,+16,+32
    python utils/prediction_eval.py <run dir> --offsets 2,4,8,16,32

A run dir is `<task>/deploy/<run name>/<date>`. --offsets: the future frame offsets of the model in data frames
(default 5,10,...,30 = stride 5 x 6); a count that does not match the recorded future frames is an error.
--workers: runs evaluated in parallel (default 8). Output: one line per run with the number of episodes and e per
future frame; runs without recorded tactile predictions are marked as such.
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

DEFAULT_OFFSETS = "5,10,15,20,25,30"


def _episodes(run: str) -> list[str]:
    """The model.npz of every episode of a run: results/<seed>_<result>/ (older runs: debug/<seed>_<result>/)."""
    return sorted(glob.glob(f"{run}/results/*/model.npz") + glob.glob(f"{run}/debug/*/model.npz"))


def latest(run: str) -> str:
    """The run dir itself if it has debug records, else its latest dated subdirectory with them."""
    run = run.rstrip("/")
    if _episodes(run):
        return run
    dated = sorted(d for d in glob.glob(f"{run}/*/") if _episodes(d.rstrip("/")))
    return dated[-1].rstrip("/") if dated else run


def evaluate(run: str, offsets: list[int]) -> dict:
    """Mean e per offset, the number of checks and of episodes."""
    sums = np.zeros(len(offsets))
    counts = np.zeros(len(offsets), dtype=int)
    episodes = 0
    for path in _episodes(run):
        m = np.load(path)
        if "pred_tactile" not in m.files:
            continue
        pred = m["pred_tactile"]  # [inferences, 1 + future frames, sensors, latent]
        if pred.shape[1] - 1 != len(offsets):
            raise ValueError(f"{path}: {pred.shape[1] - 1} future frames, but {len(offsets)} --offsets")
        episodes += 1
        obs = dict(zip(m["obs_tactile_step"].tolist(), m["obs_tactile"].astype(np.float32)))
        for i, s in enumerate(m["pred_tactile_step"].tolist()):
            if s not in obs:
                continue
            for k, offset in enumerate(offsets):
                t = s + offset
                if t in obs:
                    p = pred[i, k + 1].astype(np.float32)
                    sums[k] += ((p - obs[t]) ** 2).mean()
                    counts[k] += 1
    return dict(run=run, e=sums / np.maximum(counts, 1), n=counts, episodes=episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="run dirs (<task>/deploy/<run name>[/<date>])")
    parser.add_argument("--root", help="eval_result/cosmos3: evaluate every run of the tasks")
    parser.add_argument("--tasks", nargs="*", help="with --root: only these tasks (default all)")
    parser.add_argument("--match", nargs="*", default=[], help="with --root: run names containing all of these")
    parser.add_argument("--offsets", default=DEFAULT_OFFSETS, help=f"future frame offsets (default {DEFAULT_OFFSETS})")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    runs = [latest(r) for r in args.runs]
    if args.root:
        tasks = args.tasks or sorted(d for d in os.listdir(args.root) if os.path.isdir(f"{args.root}/{d}/deploy"))
        for task in tasks:
            for name in sorted(glob.glob(f"{args.root}/{task}/deploy/*/")):
                if all(s in os.path.basename(name.rstrip("/")) for s in args.match):
                    runs.append(latest(name))
    if not runs:
        parser.error("no runs: give run dirs or --root")
    offsets = [int(x) for x in args.offsets.split(",")]

    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(evaluate, runs, [offsets] * len(runs)))

    header = " ".join(f"{'+' + str(o):>6}" for o in offsets)
    print(f"e per future frame\n{'run':<70} {'eps':>4} {header}")
    for r in results:
        name = r["run"].split("eval_result/cosmos3/")[-1].replace("/deploy/", " ")
        if not r["episodes"]:
            print(f"{name:<70}    - no tactile predictions recorded")
            continue
        e = " ".join(f"{x:6.3f}" if n else f"{'-':>6}" for x, n in zip(r["e"], r["n"]))
        print(f"{name:<70} {r['episodes']:>4} {e}")


if __name__ == "__main__":
    main()
