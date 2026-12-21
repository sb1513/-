"""方案六：跨本体策略迁移实验脚本。

实验流程：
  1. 在源本体 wheeled 上训练 DQN 策略；
  2. 零样本迁移：同一策略直接部署到 bike / quadruped / wheeled，评测成功率；
  3. 微调迁移：从源策略初始化，在目标本体上少量步数微调；
  4. 从头训练：在目标本体上从头训练，作为样本效率对照；
  5. 本体差异度量：本体间动作-动力学不一致率矩阵；
  6. 隐藏物理变化测试：slip_scale=1.6 时成功率。
所有结果与权重保存到 results/。
"""
import json
import os
import time

import numpy as np
import torch

from env import EmbodimentEnv, WALLS, SIZE, N_ACTIONS, OBS_DIM
from model import train_dqn, evaluate

torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

EMBODIMENTS = ["wheeled", "bike", "quadruped"]
SOURCE = "wheeled"
TARGETS = ["bike", "quadruped"]

SOURCE_STEPS = 25000
FINETUNE_STEPS = 10000
SCRATCH_STEPS = 25000
EVAL_EVERY = 5000
EVAL_EPISODES = 200


def body_diff_matrix():
    """本体差异度量：随机状态-动作上，两本体下一状态(位移+朝向变化+lean变化)不一致的比例。"""
    rng = np.random.default_rng(42)
    free = [(x, y) for y in range(SIZE) for x in range(SIZE) if WALLS[y, x] < 0.5]
    envs = {e: EmbodimentEnv(e, seed=0, slip_scale=0.0) for e in EMBODIMENTS}
    n = 800
    disagree = {(a, b): 0 for i, a in enumerate(EMBODIMENTS) for b in EMBODIMENTS[i + 1:]}
    for _ in range(n):
        x, y = free[rng.integers(len(free))]
        h = int(rng.integers(4))
        act = int(rng.integers(N_ACTIONS))
        effects = {}
        for e, env in envs.items():
            env.x, env.y, env.heading = x, y, h
            env.lean = 0.0
            env.steps = 0
            env.fell = False
            env.step(act)
            effects[e] = (env.x - x, env.y - y, (env.heading - h) % 4, round(env.lean, 3), bool(env.fell))
        for (a, b) in disagree:
            if effects[a] != effects[b]:
                disagree[(a, b)] += 1
    matrix = np.zeros((len(EMBODIMENTS), len(EMBODIMENTS)))
    for i, a in enumerate(EMBODIMENTS):
        for j, b in enumerate(EMBODIMENTS):
            if i < j:
                matrix[i, j] = matrix[j, i] = disagree[(a, b)] / n
    return matrix, disagree, n


def save_curve(path, curve):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(curve, f, ensure_ascii=False, indent=2)


def main():
    t0 = time.time()
    summary = {
        "source": SOURCE,
        "embodiments": EMBODIMENTS,
        "obs_dim": OBS_DIM,
        "n_actions": N_ACTIONS,
        "training_source_steps": SOURCE_STEPS,
        "training_finetune_steps": FINETUNE_STEPS,
        "training_scratch_steps": SCRATCH_STEPS,
        "success_rate": {},
        "hidden_physics_success": {},
        "curves": {},
        "body_diff": {},
        "eval_episodes": EVAL_EPISODES,
    }

    print("== 1) 训练源本体策略:", SOURCE)
    src, src_hist = train_dqn(SOURCE, total_steps=SOURCE_STEPS, seed=0, eval_every=EVAL_EVERY,
                              eval_episodes=60, verbose=True, random_start=True)
    torch.save(src.state_dict(), os.path.join(RESULTS, "source.pt"))
    summary["curves"]["source"] = src_hist
    print("   source curve:", src_hist)

    policies = {"source": src}
    curves = {"source": src_hist}

    print("== 2) 微调迁移")
    # 按目标本体设微调超参：bike 难（平衡+导航），多步数+慢探索；quadruped 易，少步数防过度特化
    # eval_every 按各自 total_steps 缩放，保证学习曲线至少有 3~4 个评估点
    finetune_cfg = {
        "bike":       dict(total_steps=10000, eps_decay_steps=6000, eval_every=2000),
        "quadruped":  dict(total_steps=3000,  eps_decay_steps=2000, eval_every=750),
    }
    for t in TARGETS:
        cfg = finetune_cfg[t]
        net, hist = train_dqn(t, total_steps=cfg["total_steps"], lr=5e-4, eps_start=0.3,
                              eps_end=0.05, eps_decay_steps=cfg["eps_decay_steps"], init_state=src.state_dict(),
                              seed=1, eval_every=cfg["eval_every"], eval_episodes=60, random_start=True)
        torch.save(net.state_dict(), os.path.join(RESULTS, f"finetune_{t}.pt"))
        policies[f"finetune_{t}"] = net
        curves[f"finetune_{t}"] = hist
        print(f"   finetune_{t} curve:", hist)

    print("== 3) 从头训练对照")
    for t in TARGETS:
        net, hist = train_dqn(t, total_steps=SCRATCH_STEPS, seed=2, eval_every=EVAL_EVERY,
                              eval_episodes=60, verbose=True, random_start=True)
        torch.save(net.state_dict(), os.path.join(RESULTS, f"scratch_{t}.pt"))
        policies[f"scratch_{t}"] = net
        curves[f"scratch_{t}"] = hist
        print(f"   scratch_{t} curve:", hist)

    summary["curves"].update(curves)

    print("== 4) 成功率评测（正常物理 & 隐藏物理变化 slip_scale=1.6）")
    # source 策略：零样本跨本体
    for name, net in policies.items():
        sr = {}
        sr_shift = {}
        for emb in EMBODIMENTS:
            rate, length = evaluate(net, emb, episodes=EVAL_EPISODES, seed=123, slip_scale=1.0)
            rate2, length2 = evaluate(net, emb, episodes=EVAL_EPISODES, seed=123, slip_scale=1.6)
            sr[emb] = rate
            sr_shift[emb] = rate2
            print(f"   {name:16s} on {emb:10s}: normal={rate:.3f} length={length:.1f} | slip1.6={rate2:.3f}")
        summary["success_rate"][name] = sr
        summary["hidden_physics_success"][name] = sr_shift

    print("== 5) 本体差异度量")
    matrix, disagree, n = body_diff_matrix()
    summary["body_diff"] = {
        "matrix": matrix.tolist(),
        "labels": EMBODIMENTS,
        "pairs": {f"{a}-{b}": disagree[(a, b)] / n for (a, b) in disagree},
        "samples": n,
    }
    print("   matrix:\n", np.round(matrix, 3))
    print("   pairs:", summary["body_diff"]["pairs"])

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("== 完成，用时 %.1fs，结果见 results/metrics.json" % summary["elapsed_sec"])


if __name__ == "__main__":
    main()
