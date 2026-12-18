"""Settings of every Cosmos3 training run, read from the train_config.json of its last checkpoint (what the run really
used), as a Markdown table.

    python utils/list_runs.py [--outputs /anvme/workspace/g107ea11-univtac/cosmos3/outputs] [--filter <substring>]

Columns: run (output dir without `cosmos3_`), dataset, checkpoints saved, and the settings that tell the runs apart
(steps / LR decay end, action preset, state input, chunk, tactile encoder, tactile history and future frames, the
video-to-tactile attention, residual targets, tactile loss weight, closed-loop window options, batch size).
"""

import argparse
import json
from pathlib import Path

DEFAULT_OUTPUTS = "/anvme/workspace/g107ea11-univtac/cosmos3/outputs"


def settings(tc: dict) -> str:
    p = tc["policy"]
    out = [f"steps {tc['steps']}, decay {p.get('scheduler_decay_steps')}", f"{p.get('action_preset') or 'absolute'}",
           f"state {p.get('use_state')}", f"chunk {p.get('chunk_size')}"]
    if not p.get("tactile_keys"):
        out.append("no touch")
    else:
        future = p.get("tactile_future_offsets") or [
            p.get("tactile_future_stride", 0) * (k + 1) for k in range(p.get("tactile_future_steps", 0))
        ]
        out += [
            "touch " + ("trainable" if p.get("tactile_encoder_trainable") else "frozen"),
            f"history {p.get('tactile_history_offsets', [0])}",
            f"future +{future[0]}..+{future[-1]} ({len(future)})" if future else "future none",
            "video sees touch" if p.get("video_attends_tactile", True) else "video does not see touch",
        ]
        if p.get("tactile_residual"):
            out.append("residual targets")
        if p.get("tactile_loss_weight") not in (None, 10.0):
            out.append(f"tactile loss weight {p.get('tactile_loss_weight')}")
        if p.get("tactile_innovation"):
            out.append(
                f"o-p window: k {p.get('tactile_pred_from')}, self p {p.get('tactile_pred_self_p')} over steps "
                f"{p.get('tactile_pred_self_ramp')}, {p.get('tactile_pred_self_steps')} sampling steps, otherwise "
                + (f"noise {p['tactile_pred_noise_max']}" if "tactile_pred_noise_max" in p else "ground truth")
            )
        if p.get("tactile_window_drop_p"):  # removed option (first close-loop version)
            out.append(f"window drop {p.get('tactile_window_drop_p')}")
    out.append(f"batch {tc.get('batch_size')}")
    return "; ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default=DEFAULT_OUTPUTS)
    ap.add_argument("--filter", default="")
    args = ap.parse_args()
    print("| run | dataset | checkpoints | settings |\n|---|---|---|---|")
    for run in sorted(Path(args.outputs).glob("cosmos3_*")):
        if args.filter not in run.name:
            continue
        ckpts = sorted(c for c in (run / "checkpoints").glob("[0-9]*") if c.is_dir())
        tc = None
        for c in reversed(ckpts):
            path = c / "pretrained_model" / "train_config.json"
            if path.exists():
                tc = json.loads(path.read_text())
                break
        name = run.name.removeprefix("cosmos3_")
        if tc is None:
            print(f"| {name} | - | none yet | - |")
            continue
        steps = ", ".join(str(int(c.name)) for c in ckpts)
        print(f"| {name} | {Path(tc['dataset']['root']).name} | {steps} | {settings(tc)} |")


if __name__ == "__main__":
    main()
