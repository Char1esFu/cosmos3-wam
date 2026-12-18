# Closed-loop tactile planning for Cosmos3-WAM: experiment plan

Status: sections 3-5 implemented on branch `close-loop` (2026-12-18), not yet trained or evaluated; see section 10
for the options and what is left out. Replaces `rolling_denoising_plan.md`; rolling denoising is kept as a
later stage (section 8). Every change sits behind a config or deploy option whose default keeps the current
behaviour, so the existing runs, checkpoints and deploy settings stay valid if the plan is dropped.

## 1. Goal

At replanning time `t = s + k` (k = the replanning interval, 10 for rtc10), the model planned at `s` has already
predicted the tactile latents of `s+1 ... s+16`, and `s+1 ... s+k` have now been observed. Today both are mostly
lost:

- the previous tactile prediction is discarded at every replanning (RTC carries only the unexecuted actions);
- the tactile loss covers only the future frames after the current one, so the near predictions made at `s` play no
  role in the planning at `t`;
- the h5x2 history (observations at `t-10, t-5, t`, clean conditions without loss) passes past observations, but
  not what the model expected for them.

The plan: at `t`, give the model a window of the elapsed interval in which every slot holds the previous prediction,
the new observation, or both, so the next plan is conditioned on what was expected and what happened. Corrections
enter through the conditions of the next plan. Actions are not interrupted: no early chunk drop or forced
resampling (the existing `cosmos3_tactile_replan_e` option does that and is not part of this plan, since execution
changes alone moved lift_bottle a lot: rtc10 vs rtc20 vs rtc16).

One training run from the Cosmos3 base weights; no staged training.

## 2. Facts of the current code this relies on

- Tactile tokens: one token per sensor stream and frame (2 per frame). A window of 10 observations plus 10
  predictions is 40 tokens, negligible next to the video tokens. The window size is a modelling choice, not a cost
  issue.
- Positions: M-RoPE gives every tactile token the time position of its dataset frame offset
  (`get_rope_index`, `tactile_token_offsets`), so slots at any offsets (-10, -8, ...) need no new position
  parameters. An observation and a prediction of the same frame get the same position, so they must be told apart
  by an embedding (section 3).
- Condition tokens get no timestep embedding (zeroed by `tactile_condition_mask`): today the model cannot tell a
  predicted latent from an observed one.
- Encoders: conditions use the online tactile encoder, predictions target the EMA target encoder (decay 0.999). In
  the deploy records the same frame encoded by both differs by MSE 0.0001 (median), against 0.002-0.003 for one
  frame of real change and ~0.08 for the +10 prediction error: practically the same space. Observed slots of the
  window should still use the target encoder, the space of the predictions, so the pair (prediction, observation)
  is compared exactly.
- Data: tactile offsets are a sorted list of history and future frames; the first `len(tactile_history_offsets)`
  are the conditions. State and video load only the current frame and the future clip.

## 3. Model input at replanning

Window slots at offsets `W` relative to `t` (e.g. `-10, -8, -6, -4, -2`, and always `0` = current observation).
Every past slot has a source:

| source | content | meaning |
|---|---|---|
| `obs` | observed latent `o_j` | what happened (also carries the motion: the policy sees no velocity today) |
| `pred` | latent `p_j` predicted at `s`, `j - (t-k)` steps ahead | what the plan expected |
| `pair` | both tokens | the deviation, explicitly |
| `err` (variant of pair) | `o_j - p_j` | the deviation as one token |

New parameters, zero initialized so the base behaviour is unchanged at start:
- one embedding per predicted slot, added to its token. A slot has a fixed offset `j` and a fixed source plan
  (`tactile_pred_from` = k steps back), so the slot embedding marks both the source (a prediction, not an
  observation) and the age (predicted `k + j` steps ahead; the near predictions are the reliable ones);
- no gating module (section 5).

The current observation `o_t` is always present. The h5x2 setting is the special case `W = {-10, -5}`, all `obs`.

## 4. Training

The predictions in the window must be the model's own, with real error statistics (a prediction of a contact that
did not happen is not Gaussian noise around the ground truth):

1. The dataset also returns the observation at `t - k` (state, camera frame, tactile window) for the sampled `t`.
   It loads as extra keys, not merged into the current clip and tactile offsets, so the VAE latent grid and the
   "leading frames are conditions" rule stay as they are.
2. For a fraction `p_self` of the samples, without gradient, the current weights sample the plan from the `t - k`
   observation (few Euler steps, 4-6). The predicted latents of `t-k+1 ... t` fill the `pred` slots.
3. The normal training step at `t` with that window, loss on the future after `t` (actions, video, tactile) as now.
   No loss on the past slots: they are observed.
4. Samples without a self-generated plan (`1 - p_self`, and all of them during a warm-up of ~2k steps while the
   predictions are still poor) get the `pred` slots filled with the ground truth plus noise at a random level and
   that level as a timestep-like embedding (cheap stand-in, Diffusion-Forcing style), or an `absent` embedding.

With ftp1 relative actions the self-generated actions are relative to the state at `t - k`; only their tactile
latents are used here, so no re-anchoring is needed (it is needed in section 8).

Cost: 4-6 no-grad calls on `p_self` (0.25-0.5) of the samples, about +20-40% per step. Memory: more tactile images
per sample. The prefetched tactile frames in `/dev/shm` already caused the h5x2 OOM (fixed with `NUM_WORKERS=2`);
options are lower resolution for past slots or cached target-encoder latents of the past frames (target encoder is
EMA, so slightly stale latents are acceptable).

## 5. Which slots to use: the window hyperparameter

The question is how far back the next plan should look and from which source, ideally decided by the model.

**Fixed configurations (first experiments).** A config option `tactile_window: [(offset, source), ...]`, one run per
configuration:

- W-obs: `{-10..-2 step 2: obs}` (dense h5x2)
- W-pred: `{-10: obs, -8, -6, -4, -2: pred}`: the elapsed window only from the plan, plus `o_t` and the observation
  the plan started from (the user's proposal: the near predictions of the last plan are reliable, the current
  observation is real)
- W-pair: `{-10..-2 step 2: pair}` (everything)
- W-pred-near: `{-10: obs, -8, -6: pred}` (only the nearest, most reliable predictions)

**Learned use of the window.** Give the full W-pair window with source and age embeddings, and let attention weight
the slots. This does not collapse to "only the nearest prediction" by construction: the loss is on the future after
`t`, not on reproducing the past, so a slot is weighted by how much it helps predict what comes next. A far
prediction with a large error is not a worse input than a near accurate one when the observation is next to it:
the deviation is the signal that something unexpected happened. A far prediction alone (no observation of that
frame) carries little beyond `o_t`, and down-weighting it is the right behaviour. If the trained model ignores the
prediction slots entirely, that is a result (the predictions add nothing beyond the observations), not a failure of
the mechanism. Checked by: attention mass per slot and per task phase, and deploy-time slot ablation on the
W-pair checkpoint (zero a slot's source embedding / replace by `absent`).

**Why not uniform random slot dropout.** Near-replan predictions are systematically more reliable than far ones, and
long windows would be under-trained if subsets were drawn uniformly. If subsets are trained, use nested windows,
nearest first (`{-2}`, `{-4,-2}`, ..., full) with weights favouring the full window, so that a deploy-time choice of
a shorter window is supported without retraining. This is an option, not the first experiment.

**Gating.** Learned history gates exist (Gated Memory Policy, SeedPolicy, AdaptiveContext, section 7), so a gate is
not new by itself. What is new here is the content of the window (the model's own past predictions next to the
observations, in the latent space of a world action model, at replanning). Keep the mechanism plain (attention plus
source/age embeddings) and put the contribution in the closed loop.

## 6. Experiments

Base: new mask, ftp1, `_15k_d30k` 15000 EMA, tactile future s1x16 (+1..+16), rtc10 deploy unless stated. Tasks:
lift_bottle first (open problem: release decision and push), pull_out_key, then the others.

| | Checkpoint | Question |
|---|---|---|
| C0 | h5x2 (exists) | reference |
| C1 | W-obs | dense observation history vs h5x2 |
| C2 | W-pred | predictions of the elapsed window + current observation |
| C3 | W-pair | both, with source/age embeddings |
| C4 | W-pred-near | is the near part of the plan enough |
| C5 | C3, `p_self` = 0 (noise stand-in only) | does the self-generated prediction matter |
| C6 | C3, deploy slot ablation | which slots the model uses, per phase |
| C7 | best of C1-C4 | rtc10 vs rtc20 vs replan10 (execution sensitivity, since that moved lift_bottle a lot) |

Metrics: success; lift_bottle phase timing and failure classes (`_analysis/lift_bottle_release_2026-12-18/phases.py`,
`push_windows.py`); tactile prediction error vs the no-change baseline (`tac_phase.py`; today the +10 prediction is
2-10x worse than "nothing changes" in every phase).

## 7. Related work

- TacPAC (arXiv 2609.05266, Fudan, Sep 2026): world action model with tactile prediction. After a chunk is planned,
  one clean pass caches the keys/values of the predicted tactile and action tokens. A separate tactile expert
  (initialized from the action expert, trained in a second stage on the frozen model's own plans) attends to that
  cache and to each new tactile frame and adds a correction to the unexecuted actions; no replanning between
  chunks, no window of past observations. Ablation on 5 real tasks: 64% with the cached prediction, 47% without.
  Shared with this plan: the model's own prediction as reference for new touch, training on self-generated plans.
  Different: correction of actions by a second module (two-stage training) vs conditioning the next plan in the
  same model (one run); single current frame vs a window of the elapsed interval; no window selection.
- History-Guided Video Diffusion / Diffusion Forcing Transformer (Song et al., ICML 2025): per-frame noise levels
  let one model condition on any history length; history guidance. Relevant to the noise stand-in (section 4) and
  to section 8.
- Learned history length: Gated Memory Policy (arXiv 2604.18933), SeedPolicy (arXiv 2603.05117), AdaptiveContext
  ("How Much Context Does a Robot Need?"). They gate observation history; none conditions on the policy's own past
  predictions.

## 8. Later stage: rolling denoising

Keep the partly denoised future window across replanning instead of regenerating it: per-token noise levels (a ramp,
low near the present), shift by `k`, refresh the conditions, a few denoising calls. The network already takes one
timestep per token (`embed_actions`, `embed_tactile`, video per latent frame); `sample_training_sigmas`,
`add_noise`, `predict_velocity` and `tactile_network_inputs` broadcast one sigma per sample and need a `[B, T]`
path; sampling needs a `generate_rolling` next to `generate`; carried ftp1 actions need re-anchoring to the new
state (as `_reanchor` in the deploy). It extends section 3 (the carried window contains the predictions of the
elapsed interval) and needs a new noise schedule in training, so it comes after the window experiments show that
the predictions help.

## 9. Compatibility checks before any GPU run

1. With the window options off, the loss is bit-identical to the current code for a fixed seed and batch.
2. Existing checkpoints load (new fields have defaults; new embeddings absent = zero) and deploy unchanged.
3. Smoke training (`SMOKE=1`) of C3 with `p_self` > 0, peak host memory checked against the 60 GB job limit.

## 10. Implementation (branch `close-loop`)

Config (`configuration_cosmos3.py`), all off by default:

| option | meaning |
|---|---|
| `tactile_pred_offsets` | frame offsets `j <= 0` of the predicted slots; empty = no slots (the model is unchanged) |
| `tactile_pred_from` | `k`: the slots hold the plan made `k` frames earlier; `k + j` must be a predicted future offset |
| `tactile_pred_self_p` | fraction of training steps whose slots hold the model's own prediction (section 4) |
| `tactile_pred_self_steps` | sampling steps of that prediction (no gradient) |
| `tactile_pred_self_warmup` | steps before the first self-generated prediction (counted per process: restarts on resume) |
| `tactile_pred_noise_max` | otherwise: target latents of the slot frames interpolated towards noise at a level in [0, max] |

The observed window is `tactile_history_offsets` as before, so the configurations of section 5 are:
W-obs = history only; W-pred = history `[-10, 0]` + slots `[-8, -6, -4, -2]`; W-pair = history `[-10, -8, ..., 0]` +
slots `[-8, -6, -4, -2]`; W-pred-near = history `[-10, 0]` + slots `[-8, -6]`.

Code:
- Token sequence: `[predicted slots | history | future]`, the first `num_tactile_clean_frames` clean; the slots sit at
  their frame times on the M-RoPE axis (`tactile_token_frame_offsets`) with `tactile_pred_embed` (one zero-initialized
  vector per slot) added in `embed_tactile`.
- Training data: tactile frames at `tactile_load_offsets` (history, slots, future), split in `prepare_tactile_window`.
  With `tactile_pred_self_p > 0`, `prev_observation.py` wraps the dataset so every sample also carries the
  observation `k` frames earlier, loaded and processed like a deploy observation (camera frame, tactile history and
  slot frames, state; no action); `lerobot_train.py` runs the preprocessor on it (`batch["cosmos3_prev"]`).
- `Cosmos3Policy.tactile_pred_latents`: noised target latents, or (probability `p`) `generate` on the earlier
  observation with `tactile_pred_self_steps` steps, its own slots holding the observed latents; samples closer than
  `k` to the episode start keep the noised targets. Logged: `tactile_pred_self`, `tactile_pred_err` (MSE of the slots
  to the target latents).
- Deploy (`univtac_eval/deploy_policy.py`): the slots at a replanning at step `t` take the last plan's prediction of
  frame `t + j` when that plan predicted it, otherwise (first plan, frames out of its range) the observed latent
  (target encoder). A replanning interval other than `k` shifts the age (printed once). `pred_slots_from_plan` in the
  debug records.
- `scripts/train_cluster.sbatch`: `TACTILE_PRED_OFFSETS` (e.g. `-8,-6,-4,-2`), `TACTILE_PRED_FROM`,
  `TACTILE_PRED_SELF_P`, `TACTILE_PRED_SELF_STEPS`, `TACTILE_PRED_SELF_WARMUP`, `TACTILE_PRED_NOISE_MAX`; run name
  `-pred<k>_<offsets>[-self<p>]`. `REPO=<worktree>` trains a worktree's code (its `src` first on `PYTHONPATH`).

Example (C3 = W-pair, lift_bottle, on alex from the `close-loop` worktree):

    cd ~/Projects/cosmos3-wam-close-loop
    sbatch --export=NONE,REPO=$HOME/Projects/cosmos3-wam-close-loop,ACTION_PRESET=ftp1,STEPS=15000,DECAY_STEPS=30000,\
    TACTILE_STRIDE=1,TACTILE_STEPS=16,TACTILE_HISTORY_STRIDE=2,TACTILE_HISTORY_STEPS=5,\
    TACTILE_PRED_OFFSETS=-8:-6:-4:-2,TACTILE_PRED_SELF_P=0.5,NUM_WORKERS=2,SAVE_FREQ=5000 \
        scripts/train_cluster.sbatch lift_bottle

(`--export` splits on commas, so the offsets are written with colons.)

Not implemented: the `err` slot variant (`o - p` as one token), nested-window training, attention diagnostics per
slot, rolling denoising (section 8). Checks done: config validation and the tactile frame split on CPU; the model
path needs the smoke training of section 9 (GPU).
