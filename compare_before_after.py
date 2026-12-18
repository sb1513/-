"""改前改后对比:用相同 100 条轨迹(seed 500-599)统计各策略×本体的超时分布。

读取 results_backup_before_fix/(改前)和 results/(改后)的权重分别评测。
"""
import os
import numpy as np
import torch

from env import EmbodimentEnv, EMBODIMENTS, N_ACTIONS
from model import QNet

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(2)

POLICIES = ["source", "finetune_bike", "finetune_quadruped",
            "scratch_bike", "scratch_quadruped"]


def load(results_dir, name):
    p = os.path.join(results_dir, f"{name}.pt")
    if not os.path.exists(p):
        return None
    net = QNet()
    net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    net.eval()
    return net


def classify(net, emb, seed):
    env = EmbodimentEnv(emb, seed=seed, slip_scale=1.0, random_start=True)
    obs = env.reset()
    done = False
    info = {}
    wait_n = 0
    while not done:
        with torch.no_grad():
            q = net(torch.as_tensor(obs).unsqueeze(0))
            a = int(q.argmax(dim=1).item())
        obs, r, done, info = env.step(a)
        if a == 4:
            wait_n += 1
    if info.get("success"):
        cat = "success"
    elif info.get("fell"):
        cat = "fell"
    else:
        cat = "timeout"
    return cat, env.steps, wait_n


def bench(results_dir, label):
    print(f"\n========== {label} ==========")
    print(f"{'policy':22s} {'emb':11s} {'succ':>5s} {'fell':>5s} {'time':>5s} {'avg_len':>8s} {'wait%':>6s}")
    print("-" * 68)
    rows = {}
    for pname in POLICIES:
        net = load(results_dir, pname)
        if net is None:
            continue
        for emb in EMBODIMENTS:
            cats = {"success": 0, "fell": 0, "timeout": 0}
            lens = []
            waits = []
            for seed in range(100):
                cat, ln, w = classify(net, emb, seed + 500)
                cats[cat] += 1
                lens.append(ln)
                waits.append(w)
            tot = sum(cats.values())
            wpct = sum(waits) / max(1, sum(lens)) * 100
            print(f"{pname:22s} {emb:11s} {cats['success']:>5d} {cats['fell']:>5d} "
                  f"{cats['timeout']:>5d} {np.mean(lens):>8.1f} {wpct:>5.1f}%")
            rows[(pname, emb)] = (cats, np.mean(lens), wpct)
    return rows


def main():
    before = bench(os.path.join(HERE, "results_backup_before_fix"), "改前 (before)")
    after = bench(os.path.join(HERE, "results"), "改后 (after)")

    print("\n========== 超时变化 (after - before) ==========")
    print(f"{'policy':22s} {'emb':11s} {'timeout_before':>15s} {'timeout_after':>14s} {'delta':>7s}")
    print("-" * 64)
    for key in [(p, e) for p in POLICIES for e in EMBODIMENTS]:
        if key in before and key in after:
            tb = before[key][0]["timeout"]
            ta = after[key][0]["timeout"]
            print(f"{key[0]:22s} {key[1]:11s} {tb:>15d} {ta:>14d} {ta-tb:>+7d}")

    print("\n========== 成功率变化 ==========")
    print(f"{'policy':22s} {'emb':11s} {'succ_before':>12s} {'succ_after':>11s} {'delta':>7s}")
    print("-" * 64)
    for key in [(p, e) for p in POLICIES for e in EMBODIMENTS]:
        if key in before and key in after:
            sb = before[key][0]["success"]
            sa = after[key][0]["success"]
            print(f"{key[0]:22s} {key[1]:11s} {sb:>12d} {sa:>11d} {sa-sb:>+7d}")


if __name__ == "__main__":
    main()
