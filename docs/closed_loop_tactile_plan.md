# Closed-loop tactile window for Cosmos3-WAM: experiment plan

Status: implemented on branch `close-loop` (2026-12-18), smoke-tested on alex, not yet trained or evaluated.
Every change sits behind a config or deploy option whose default keeps the current behaviour, so the existing runs,
checkpoints and deploy settings stay valid if the plan is dropped.

## 1. Goal

At a replanning at time `t`, the plan made `k` frames earlier (`k` = the replanning interval, 10 for rtc10) predicted
the tactile latents of the frames since then, and those frames have now been observed. Today that prediction is
discarded (RTC carries only the unexecuted actions), the tactile loss covers only the frames after the current one,
and the history window (h5x2: observations at `t-10, t-5, t`) passes observations without what the model expected
for them.

The plan: every frame of a dense history window carries the observation `o` and the prediction error `o - p` of
the last plan, so the next plan is conditioned on what was expected and what happened. Corrections enter through
the conditions of the next plan; actions are not interrupted (no early chunk drop or forced resampling; the
existing `cosmos3_tactile_replan_e` does that and is not part of this plan). One training run from the Cosmos3 base
weights.

## 2. Design

- Window: history frames `t-10, t-8, t-6, t-4, t-2, t` (`tactile_history_offsets`, sbatch `TACTILE_HISTORY_STRIDE=2
  TACTILE_HISTORY_STEPS=5`), one token per frame and sensor as before (observation, online encoder).
- Prediction error: every frame `t + j` the last plan predicted (`k + j` a predicted future offset; with `k = 10` and
  future `+1..+16` that is `j = -8 ... 0`; `t-10` is the frame that plan started from, so it has no prediction)
  gets `W_err (o - p) + e_age(j)` added to its token: `o` and `p` are target-encoder latents (the space of the
  predictions; in the deploy records the online and target encodings of one frame differ by MSE 1e-4, against
  ~3e-3 of real change per frame and ~8e-2 of +10 prediction error). `W_err` and the age embedding start at zero,
  so the tokens start as the plain observations. Adding the projection of `o - p` to the projection of `o` is a
  linear projection of their concatenation `[o, o - p]`, so the token keeps the observation and the deviation.
- No loss on `o - p`: `o` is observed, and "p close to o" is the tactile loss the earlier plan already had. The
  prediction `p` gets no gradient from the window (it is sampled without gradient).
- Which frames matter is left to the model: it always sees the full window, and attention weights the frames per
  sample by content (a large `o - p` is a natural cue). No fixed window configurations and no mask sampling are
  needed for that. A switch (`tactile_window_drop_p`, default 0) trains with random past frames replaced by a
  learned "missing" token, so frames can be switched off at inference (`cosmos3_window_drop`) as an ablation. It is
  unrelated to the attention mask that keeps the video tokens from attending to the tactile tokens
  (`video_attends_tactile`).
- Viewer: the deploy records, per inference, the attention share of the action tokens on every history frame (per
  layer) and `o - p` per frame; the eval viewer shows them in its own panel ("Tactile window: attention and o − p",
  brighter = more attention).

## 3. Training

`p` must be the model's own prediction, with real error statistics:

1. With `tactile_pred_self_p > 0`, every sample also carries the observation `k` frames earlier, loaded and
   processed like a deploy observation (camera frame, tactile history, state; no action).
2. With a probability rising linearly from 0 to `tactile_pred_self_p` between the steps of `tactile_pred_self_ramp`
   (default 1000 to 5000; scheduled sampling, Bengio et al. 2015: the model's outputs replace the ground truth as
   they become useful), the current weights sample the plan from that observation without gradient
   (`tactile_pred_self_steps` sampling steps, its own `o - p` taken as zero), and its predictions of the window
   frames give `p`. The step comes from the training loop, so the ramp continues after a resume.
3. Otherwise (and for samples closer than `k` to the episode start) `p` is `o` interpolated towards noise at a level
   drawn in [0, `tactile_pred_noise_max`].

Cost (smoke run, batch 16, A40): 3.0 s per step without, ~5.1 s with a self-generated prediction, so ~4 s at a
share of 0.5; memory 39.5 GB. Logged: `tactile_pred_self` (share of steps), `tactile_pred_self_p` (ramp value),
`tactile_innovation` (MSE of `o - p`), `tactile_window_dropped`.

## 4. Experiments

Base: new mask, ftp1, `_15k_d30k` 15000 EMA, tactile future `+1..+16`, rtc10 deploy (k = 10 matches the replanning
interval; another interval shifts the age of `p`, printed once). Task: lift_bottle first, then the others.

| | Checkpoint | Question |
|---|---|---|
| C0 | h5x2 (exists) | reference: history -10, -5, 0 |
| C1 | dense window, no `o - p` | the denser observation window alone |
| C2 | dense window + `o - p`, self-generated `p` | the closed loop |
| C3 | as C2, `tactile_pred_self_p = 0` | does the self-generated `p` matter (noised `o` only) |
| C4 | C2 deploy with `cosmos3_window_drop` (needs `tactile_window_drop_p > 0` in training) | which frames the model needs |

Metrics: success; lift_bottle phase timing and failure classes (`_analysis/lift_bottle_release_2026-12-18`); the
attention share per frame and task phase in the viewer.

## 5. Related work

- TacPAC (arXiv 2609.05266, Fudan, Sep 2026): world action model with tactile prediction. After a chunk is planned,
  one clean pass caches the keys/values of the predicted tactile and action tokens. A separate tactile expert
  (initialized from the action expert, trained in a second stage on the frozen model's own plans) attends to that
  cache and to each new tactile frame and adds a correction to the unexecuted actions; no replanning between
  chunks, no window of past observations. Ablation on 5 real tasks: 64% with the cached prediction, 47% without.
  Shared: the model's own prediction as reference for new touch, training on self-generated plans. Different:
  correction of actions by a second module (two-stage training) vs conditioning the next plan in the same model
  (one run); single current frame vs a window of the elapsed interval with `o - p` per frame.
- Exposure bias / self-generated context: Scheduled Sampling (Bengio et al., 2015), Self Forcing (arXiv 2506.08009,
  post-training on own rollouts), Resampling Forcing (arXiv 2512.15702, simulated inference errors on history),
  self-conditioning (Analog Bits, arXiv 2208.04202).
- Learned history length: Gated Memory Policy (arXiv 2604.18933), SeedPolicy (arXiv 2603.05117), AdaptiveContext
  ("How Much Context Does a Robot Need?"). They gate observation history; none conditions on the policy's own past
  predictions.

## 6. Idea kept for later: rolling denoising

Not the focus; recorded only. Keep the partly denoised future across replanning instead of regenerating it: per-token
noise levels (a ramp, low near the present), shift by `k`, append noise tokens, refresh the conditions, a few
denoising calls. New observations then still reshape the far, uncertain part of the plan while the near actions stay
nearly fixed, continuity needs no RTC, and a replanning costs a few network calls instead of 30. It needs per-token
noise levels in training (Diffusion Forcing style, a run from the base weights) and re-anchoring of the carried ftp1
actions to the new state.

## 7. Implementation (branch `close-loop`)

Config (`configuration_cosmos3.py`), all off by default: `tactile_innovation`, `tactile_pred_from` (k),
`tactile_pred_self_p`, `tactile_pred_self_steps`, `tactile_pred_self_ramp`, `tactile_pred_noise_max`,
`tactile_window_drop_p`; property `tactile_innovation_offsets`.

- `modeling_cosmos3.py`: `tactile_err2llm`, `tactile_age_embed`, `tactile_missing_embed` (zero-initialized) in
  `embed_tactile`; the inputs travel in `SequencePlan` (`tactile_innovation`, `tactile_window_drop`);
  `Cosmos3Policy.tactile_window_inputs` builds them in training; `predict_action_chunk(tactile_innovation=...,
  tactile_window_drop=..., window_attention=True)`; an attention probe in `MoTAttention.two_way_attention` gives
  `last_window_attention` `[layers, batch, history frames]`.
- `prev_observation.py` + `lerobot_train.py`: the observation `k` frames earlier with every sample (processed like a
  deploy observation), and the training step for the ramp.
- `univtac_eval/deploy_policy.py`: `o - p` from the last plan (zero before the first plan has predicted the frame),
  `cosmos3_window_drop`, debug records `window_attention`, `window_innovation`, `window_from_plan`. The viewer panel
  lives in UniVTAC `scripts/eval_viewer`.
- `scripts/train_cluster.sbatch`: `TACTILE_INNOVATION`, `TACTILE_PRED_FROM`, `TACTILE_PRED_SELF_P`,
  `TACTILE_PRED_SELF_STEPS`, `TACTILE_PRED_SELF_RAMP` (`start:end`), `TACTILE_PRED_NOISE_MAX`, `TACTILE_WINDOW_DROP_P`;
  run name `-inn<k>[-self<p>][-wdrop<p>]`; `REPO=<worktree>` trains that worktree's code.

C2 on alex:

    cd ~/Projects/cosmos3-wam-close-loop
    sbatch --export=NONE,REPO=$HOME/Projects/cosmos3-wam-close-loop,ACTION_PRESET=ftp1,STEPS=15000,DECAY_STEPS=30000,\
    TACTILE_STRIDE=1,TACTILE_STEPS=16,TACTILE_HISTORY_STRIDE=2,TACTILE_HISTORY_STEPS=5,TACTILE_INNOVATION=1,\
    TACTILE_PRED_SELF_P=0.5,NUM_WORKERS=2,SAVE_FREQ=5000 scripts/train_cluster.sbatch lift_bottle

Checks before a full run: with the options off the code paths are those of main; smoke training of C2 (and with
`TACTILE_WINDOW_DROP_P`) on alex.
