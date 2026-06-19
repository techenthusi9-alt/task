# Best agent — Franka pick-place (Subnet 49 task)

This directory is the best agent produced: a **trained low-level (LL) policy** plus
a **tuned high-level (HL) classical-planner config**.

## What's here
- `best_policy/best_policy.pt` — trained LL goal-conditioned EE-tracking policy
  (winner of a 10-config warm-start training sweep).
- `source/.../hl_policy/mdp/commands.py` — HL planner config tuned to the best
  found values (35-knob config-best).
- `source/.../ll_policy/...` — LL task definition (used to load the policy at eval).

## Measured performance (eval-nav, task-franka-pickplace-multibase, 90 episodes)

| stage | all-object success |
|---|---|
| original HL + original (untrained) LL | 1.1% |
| original HL + trained LL | 4.4% |
| **tuned HL + trained LL (this agent)** | **~22–23%** |

LL tracking quality (training metrics): position error ~0.004–0.006 m,
orientation error ~0.017–0.025 rad.

## How it was reached
1. **LL training** — 10 parallel warm-started runs over reward shaping + PPO
   hyperparameters; winner = ultra-sharp tracking config (lr 3e-4, low entropy,
   `warm_start_reset_std=False`). Lifted eval score 0.0095 → 0.0392.
2. **HL config search** — evolutionary search over ~35 planner knobs (grasp depth,
   tolerances, heights, retries, settle/hold, recovery). Best: grasp depth −0.015,
   tight approach tol, clearance, reach-recovery. Lifted success 4.4% → ~23%.
3. **Grasp-logic search** — per-object grasp metadata (axis/symmetry/depth). No
   gain beyond the config-best.

## Honest ceiling note
Every config/grasp/planner-logic lever independently converged at **~22–23%**.
The dominant remaining failure is **PRE_GRASP reachability** (~47/90 attempts: the
arm cannot physically reach the commanded grasp pose for many objects). This is a
kinematics limit, not a tuning one — no HL config changes which poses are
reachable. Breaking past ~23% requires **retraining the LL** to reach a wider
position/orientation range (or a learned HL policy), not further config tuning.
