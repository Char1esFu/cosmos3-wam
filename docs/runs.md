# Cosmos3 training runs

Two records:

- **Settings** of every run come from the `train_config.json` of its checkpoints (what the run really used):
  `python utils/list_runs.py` on alex prints them as a table for all of `/anvme/.../cosmos3/outputs`. The snapshot
  below is from 2026-12-18 07:40; runs without a checkpoint yet are not in it.
- **Submissions** (below): job ids, code version and sbatch environment, which the checkpoints do not record. The
  Slurm log `~/Projects/cosmos3-wam*/cosmos3-train-<job name>-<job id>.out` prints the commit the job ran
  (`repo=<hash>`, `uncommitted` if the tree differed).

Commit hashes before the 2026-12-18 history rewrite (import of LeRobot fe1c545 as the first commits) map to new ones
with the same files: a58172b -> 9c4e58b, e72a871 -> def5eda (main).

## Submissions

Common to all runs below: `ACTION_PRESET=ftp1 STEPS=15000 DECAY_STEPS=30000` (15k steps, LR decaying to 0 at 30k;
checkpoint `15000-ema` evaluated), batch 16, chunk 50, video stride 5 x 2 latent frames, trainable tactile encoder,
the video does not attend to the touch, state input. `NUM_WORKERS=2` for every run with more than the current
tactile frame (host RAM). Each run has an `afternotok` resume job (`RESUME=1`, same environment).

| date | runs (tasks) | jobs (train / resume) | branch, commit | environment beyond the common one | purpose |
|---|---|---|---|---|---|
| 2026-12-14 | `<task>_tac-trainable-h5x2-s1x16_ftp1_15k_d30k` (lift_bottle, put_bottle_in_shelf, lift_can, pull_out_key) | 5194105/07/09/11, resumes 5194106/08/10/12, 5197498-501 | main a58172b + history-window changes (= 2af38ec of the rewritten history) | `TACTILE_STRIDE=1 TACTILE_STEPS=16 TACTILE_HISTORY_STRIDE=5 TACTILE_HISTORY_STEPS=2 SAVE_FREQ=1000` | tactile history -10, -5, 0, future +1..+16 |
| 2026-12-14 | `lift_bottle_tac-trainable_ftp1_15k_d30k` | 5192265, resume 5192432 | main a58172b | `SAVE_FREQ=1000` | chunk-50 baseline of lift_bottle |
| 2026-12-16 | `<task>_tac-trainable-s1x16_ftp1_15k_d30k` (4 tasks as above) | 5198327/29/31/33, resumes 5198328/30/32/34 | main (history code, default history) | `TACTILE_STRIDE=1 TACTILE_STEPS=16 SAVE_FREQ=1000` | control: current frame only, future +1..+16 |
| 2026-12-18 | `lift_bottle_tac-trainable-h5x2-s1x16_ftp1_15k_d30k` continued to 30000 (same run dir) | 5206029, resume 5206030 | main (log: a58172b + uncommitted = def5eda) | `RESUME=1 RUN_TAG=lift_bottle_tac-trainable-h5x2-s1x16_ftp1_15k_d30k`, args `--steps=30000 --save_freq=5000` | 15k -> 30k, LR to 0 at 30k |
| 2026-12-18 | `<task>_tac-trainable-h5x2-s1x16_ftp1_15k_d30k` (insert_tube, insert_hole) | 5206031/33, resumes 5206032/34 | main (as above) | as the 2026-12-14 h5x2 runs, `SAVE_FREQ=5000` | h5x2 for the two insert tasks |
| 2026-12-18 | `<task>_tac-trainable-h2x5-s1x16-inn10-self0.5_ftp1_15k_d30k` (lift_bottle, lift_can, pull_out_key, put_bottle_in_shelf) | 5206889/91/93/95, resumes 5206890/92/94/96 (5206868-75 cancelled before starting: 5000-step saves) | close-loop 42b732e, `REPO=$HOME/Projects/cosmos3-wam-close-loop` | `TACTILE_STRIDE=1 TACTILE_STEPS=16 TACTILE_HISTORY_STRIDE=2 TACTILE_HISTORY_STEPS=5 TACTILE_INNOVATION=1 TACTILE_PRED_FROM=10 TACTILE_PRED_SELF_P=0.5 TACTILE_PRED_SELF_STEPS=4 TACTILE_PRED_SELF_RAMP=1000:5000 TACTILE_PRED_NOISE_MAX=0.5 SAVE_FREQ=1000 KEEP_CKPTS=1` | closed-loop window C2: history -10..0 every 2 frames with o - p, self-generated p (docs/closed_loop_tactile_plan.md); only the newest checkpoint kept |

Smoke runs (no outputs kept): 5206524 and 5206537 (close-loop slots, superseded), 5206778 (close-loop 2a1f311 with
`TACTILE_WINDOW_DROP_P=0.3`), probe inference test 5206779.

## Settings snapshot (`utils/list_runs.py`, 2026-12-18)

| run | dataset | checkpoints | settings |
|---|---|---|---|
| insert_hole_tac-none_ftp1 | insert_hole-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; no touch; batch 16 |
| insert_hole_tac-trainable-s5x0_ftp1 | insert_hole-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future none; video sees touch; batch 16 |
| insert_hole_tac-trainable_ftp1 | insert_hole-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video sees touch; batch 16 |
| insert_tube_tac-none_ftp1 | insert_tube-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; no touch; batch 16 |
| insert_tube_tac-trainable_ftp1 | insert_tube-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video sees touch; batch 16 |
| lift_bottle_tac-none_ftp1 | lift_bottle-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; no touch; batch 16 |
| lift_bottle_tac-trainable | lift_bottle-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; absolute; state False; chunk 50; touch trainable; history [0]; future +5..+30 (6); video sees touch; batch 16 |
| lift_bottle_tac-trainable-h5x2-s1x16_ftp1_15k_d30k | lift_bottle-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [-10, -5, 0]; future +1..+16 (16); video does not see touch; batch 16 |
| lift_bottle_tac-trainable-res-tw0.4_ftp1_15k_d30k | lift_bottle-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; residual targets; tactile loss weight 0.4; batch 16 |
| lift_bottle_tac-trainable-res_ftp1_15k_d30k | lift_bottle-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; residual targets; batch 16 |
| lift_bottle_tac-trainable-s1x16_ftp1_15k_d30k | lift_bottle-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +1..+16 (16); video does not see touch; batch 16 |
| lift_bottle_tac-trainable_c32_ftp1_15k_d30k | lift_bottle-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 32; touch trainable; history [0]; future +5..+30 (6); video does not see touch; batch 16 |
| lift_bottle_tac-trainable_ftp1 | lift_bottle-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video sees touch; batch 16 |
| lift_bottle_tac-trainable_ftp1_15k_d30k | lift_bottle-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; batch 16 |
| lift_can_tac-none_ftp1 | lift_can-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; no touch; batch 16 |
| lift_can_tac-trainable-h5x2-s1x16_ftp1_15k_d30k | lift_can-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [-10, -5, 0]; future +1..+16 (16); video does not see touch; batch 16 |
| lift_can_tac-trainable-res-tw0.4_ftp1_15k_d30k | lift_can-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; residual targets; tactile loss weight 0.4; batch 16 |
| lift_can_tac-trainable-res_ftp1_15k_d30k | lift_can-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; residual targets; batch 16 |
| lift_can_tac-trainable-s1x16_ftp1_15k_d30k | lift_can-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +1..+16 (16); video does not see touch; batch 16 |
| lift_can_tac-trainable_c32_ftp1_15k_d30k | lift_can-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 32; touch trainable; history [0]; future +5..+30 (6); video does not see touch; batch 16 |
| lift_can_tac-trainable_ftp1 | lift_can-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video sees touch; batch 16 |
| lift_can_tac-trainable_ftp1_15k_d30k | lift_can-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; batch 16 |
| pull_out_key_tac-none_ftp1 | pull_out_key-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; no touch; batch 16 |
| pull_out_key_tac-trainable-h5x2-s1x16_ftp1_15k_d30k | pull_out_key-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [-10, -5, 0]; future +1..+16 (16); video does not see touch; batch 16 |
| pull_out_key_tac-trainable-res-tw0.4_ftp1_15k_d30k | pull_out_key-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; residual targets; tactile loss weight 0.4; batch 16 |
| pull_out_key_tac-trainable-res_ftp1_15k_d30k | pull_out_key-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; residual targets; batch 16 |
| pull_out_key_tac-trainable-s1x16_ftp1_15k_d30k | pull_out_key-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +1..+16 (16); video does not see touch; batch 16 |
| pull_out_key_tac-trainable-s5x0_ftp1 | pull_out_key-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future none; video sees touch; batch 16 |
| pull_out_key_tac-trainable_c32_ftp1_15k_d30k | pull_out_key-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 32; touch trainable; history [0]; future +5..+30 (6); video does not see touch; batch 16 |
| pull_out_key_tac-trainable_ftp1 | pull_out_key-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video sees touch; batch 16 |
| pull_out_key_tac-trainable_ftp1_15k_d30k | pull_out_key-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; batch 16 |
| put_bottle_in_shelf_tac-none_ftp1 | put_bottle_in_shelf-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; no touch; batch 16 |
| put_bottle_in_shelf_tac-trainable | put_bottle_in_shelf-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; absolute; state False; chunk 50; touch trainable; history [0]; future +5..+30 (6); video sees touch; batch 16 |
| put_bottle_in_shelf_tac-trainable-h5x2-s1x16_ftp1_15k_d30k | put_bottle_in_shelf-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [-10, -5, 0]; future +1..+16 (16); video does not see touch; batch 16 |
| put_bottle_in_shelf_tac-trainable-res-tw0.4_ftp1_15k_d30k | put_bottle_in_shelf-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; residual targets; tactile loss weight 0.4; batch 16 |
| put_bottle_in_shelf_tac-trainable-res_ftp1_15k_d30k | put_bottle_in_shelf-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; residual targets; batch 16 |
| put_bottle_in_shelf_tac-trainable-s1x16_ftp1_15k_d30k | put_bottle_in_shelf-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +1..+16 (16); video does not see touch; batch 16 |
| put_bottle_in_shelf_tac-trainable_c32_ftp1_15k_d30k | put_bottle_in_shelf-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 32; touch trainable; history [0]; future +5..+30 (6); video does not see touch; batch 16 |
| put_bottle_in_shelf_tac-trainable_ftp1 | put_bottle_in_shelf-clean-100_vitac | 5000, 10000, 15000, 20000, 25000, 30000 | steps 30000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video sees touch; batch 16 |
| put_bottle_in_shelf_tac-trainable_ftp1_15k_d30k | put_bottle_in_shelf-clean-100_vitac | 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 | steps 15000, decay 30000; ftp1; state True; chunk 50; touch trainable; history [0]; future +5..+30 (6); video does not see touch; batch 16 |
