# Cosmos3-WAM

Fine-tuning of the pretrained video world-action model Cosmos3-Edge (`lerobot/Cosmos3-Edge`) on UniVTAC
demonstrations, with tactile sensing as a third generated modality next to video and actions.

This repository covers training (cluster scripts) and the policy code. Evaluation runs in the UniVTAC
simulator, through the deploy files in `univtac_eval/`.

## Model

Cosmos3-Edge is a Mixture-of-Transformers: a frozen understanding pathway reads the task prompt, and the
trainable generation pathway denoises with flow matching, sharing self-attention with it in every layer.
Here the generation pathway denoises, jointly:

- video: Wan2.2-VAE latents of the head | wrist canvas (or the head camera alone), the current frame clean,
  `video_latent_frames` future latent frames `video_stride` dataset frames apart;
- actions: the action chunk (`chunk_size` actions, one per dataset frame);
- touch: one UniVTAC ResNet18 latent per tactile stream and frame, the current frame (and past frames of
  `tactile_history_offsets`) clean and
  `tactile_future_steps` future frames `tactile_future_stride` dataset frames apart. The encoder is frozen,
  or trained with the future-frame targets taken from its EMA copy (`tactile_encoder_trainable`).

Each modality has its own input projection, output head and loss; the generation tokens attend to each other
bidirectionally. At inference only the actions are used. Real-Time Chunking (`rtc_config`) guides each sampled
chunk towards the unexecuted rest of the previous one.

## Code

`src/lerobot` is a trimmed copy of [LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0, see
`LICENSE`) at commit `fe1c545`, keeping the training stack and the `cosmos3` policy. Against it, 15 files are
modified and 2 added (lines added / removed); everything else kept in `src/lerobot` is unchanged:

```
src/lerobot/
├── policies/
│   ├── cosmos3/
│   │   ├── modeling_cosmos3.py        +486 / -38  video clip decoupled from the action chunk; tactile tokens in the
│   │   │                                          generation pathway (loss, sampling, attention mask); RTC guidance;
│   │   │                                          state action
│   │   ├── configuration_cosmos3.py   +161 / -13  video_stride / video_latent_frames, tactile_*, action presets,
│   │   │                                          use_state, quantile eps / clip, z-score clip
│   │   ├── processor_cosmos3.py       +168 / -8   joint state step, per-layout action statistics, prompt of the clip
│   │   ├── tactile_cosmos3.py         new (74)    UniVTAC tactile encoder wrapper
│   │   ├── action_presets.py          new (32)    absolute | ftp1 action representation
│   │   └── prev_observation.py        new (62)    closed-loop tactile window: the observation k frames earlier
│   ├── __init__.py                    +7 / -73    imports of the removed policies dropped, RTC helpers exported
│   └── factory.py                     +3 / -16    policy features from the dataset only (no sim env)
├── processor/
│   ├── normalize_processor.py         +23 / -3    quantile eps and clip, z-score clip (openpi / FTP-1 style)
│   ├── factory.py                     +9 / -1     passes those options to the normalizer
│   └── __init__.py                    +0 / -24    imports of the removed processors dropped
├── datasets/
│   └── factory.py                     +3 / -1     per image key frame offsets (image_delta_indices_for_key)
├── scripts/
│   └── lerobot_train.py               +29 / -79   in-training environment evaluation removed; the earlier
│                                                  observation of the closed-loop tactile window preprocessed;
│                                                  older checkpoints dropped with COSMOS3_KEEP_CKPTS
├── configs/
│   ├── train.py                       +1 / -12    env config removed
│   └── __init__.py                    +1 / -1     docstring
├── common/
│   ├── __init__.py                    +0 / -1     import of the removed control_utils dropped
│   └── trackio_utils.py               +0 / -2     same
└── utils/
    └── __init__.py                    +1 / -1     docstring
```

Removed (71 files and directories): the other 28 policies (and `policies/pi_gemma.py`), `robots`, `teleoperators`,
`motors`, `cameras`, `envs`, `sim`, `rl`, `rollout`, `inference`, `remote_inference`, `transport`, `env_server`,
`annotations`, `data_processing`, `templates`, `common/control_utils.py`, `configs/eval.py`, the gym and HIL
processors, and the CLI scripts other than `lerobot-train`.

Outside `src/lerobot` (ours): `scripts/` (cluster training), `univtac_eval/` (deploy files copied to
`UniVTAC/policy/cosmos3`), `utils/` (checkpoint fetch, eval queue, `prediction_eval.py` for the tactile prediction
error of evaluations).

## Setup (NHR alex)

```bash
git clone <this repo> ~/Projects/cosmos3-wam
bash ~/Projects/cosmos3-wam/scripts/install_cluster.sbatch   # venv + Cosmos3-Edge base checkpoint
cp <UniVTAC>/encoder/checkpoints/resnet18/20251128-125750/best.pth \
    $WS/cosmos3/ckpt/univtac_resnet18_20251128-125750.pth
```

Everything heavy lives on the anvme workspace (`$WS/cosmos3`: venv, checkpoints, outputs). The datasets are
the UniVTAC LeRobot datasets (`$WS/smolvla/data/local/<task>-clean-100_vitac`).

## Train

```bash
sbatch scripts/train_cluster.sbatch put_bottle_in_shelf
sbatch --export=NONE,TACTILE=none scripts/train_cluster.sbatch put_bottle_in_shelf  # vision only
```

The cameras follow the UniVTAC benchmark: head and wrist for insert_tube and lift_can, the head camera alone
for the other tasks. Environment variables: `TACTILE=none|frozen|trainable`, `TACTILE_STRIDE`,
`TACTILE_STEPS`, `TACTILE_HISTORY_STRIDE`, `TACTILE_HISTORY_STEPS`, `VIDEO_STRIDE`, `VIDEO_LATENT_FRAMES`, `CHUNK_SIZE`, `BATCH_SIZE`, `STEPS`, `MODE=full|lora`.
Run names are `<task>_tac-<mode>` (e.g. `cosmos3_put_bottle_in_shelf_tac-none`); settings that differ from
the defaults are appended. `RESUME=1` continues a run from its last checkpoint (`--dependency=afterany:<job>`). `SMOKE=1` runs short
training checks. Runs log to Trackio, mirrored to wandb by `scripts/sync_wandb.py`.

Measured on one A40 (put_bottle_in_shelf, batch 16, bf16, gradient checkpointing, EMA): about 44 GB and
2.6 s/step; 30000 steps take about 21.5 h.

## Evaluate

See `univtac_eval/README.md`.

`utils/` (run on the evaluation machine): `fetch_ckpt.sh` copies a checkpoint from the cluster, converted to
bfloat16 by `to_bf16.py`; `eval_queue.sh` evaluates several checkpoints one after the other.
