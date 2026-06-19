# Best LL policy — winner of the 10-way warm-start sweep (agent_2)

`best_policy/best_policy.pt` is the trained model from the winning configuration
(agent_2) of a 10-config sweep, all warm-started from the original
`best_policy.pt`.

## Measured tracking error (Metrics/ee_pose, training)
- position_error: best 0.0034 m, converged ~0.004–0.006 m
- orientation_error: best 0.0173 rad, converged ~0.017–0.025 rad

(Position well under the 0.01 target; orientation settled at a ~0.017 floor.)

## Winning configuration
Rewards (`ll_policy/ll_env_cfg.py`):
- pos fine (tanh): weight 3.5, std 0.01
- ori fine (tanh): weight 1.2, std 0.03
- pos coarse (L2): -1.2
- ori coarse (L2): -0.7

PPO (`ll_policy/agents/ppo_cfg.py`):
- net [256, 128, 64], lr 3.0e-4, entropy_coef 0.002, init_noise_std 0.35
- warm_start_reset_std = False  (key finding: reset_std=True was conclusively worst)

## Training
- warm-started from /root/nepher-subnet/best_policy.pt
- 2048 envs, ~1400 iterations (metrics plateaued by ~iter 600)
- checkpoint: model_1400.pt
