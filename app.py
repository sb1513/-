"""Flask 后端：加载训练好的策略，提供仿真与可视化 API。

端点：
  GET  /                     → 前端页面
  GET  /api/metrics          → 训练结果汇总（成功率、本体差异等）
  POST /api/rollout          → 指定策略+本体运行一条轨迹，返回逐步状态
  GET  /api/compare          → 同一策略在三种本体上的零样本迁移对比
  GET  /api/body_diff        → 本体差异度量矩阵
  GET  /api/policies         → 列出策略（附带中文备注）
  POST /api/improve          → 摔倒失败后自动训练改进策略
"""
import json
import os
import threading
import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory

from env import EmbodimentEnv, EMBODIMENTS, WALLS, SIZE, START, GOAL, N_ACTIONS, OBS_DIM, DIRS
from model import QNet, evaluate

app = Flask(__name__, static_folder="web", static_url_path="")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
BACKUP_DIR = os.path.join(RESULTS, "backup")

# ---------- 模型缓存 ----------
_policy_cache = {}
_improve_count = {}  # 记录每个策略被自动改进的次数

# ---------- 中文动作标签 ----------
ACTION_LABELS_CN = {
    0: "前进", 1: "后退", 2: "左转/左移", 3: "右转/右移", 4: "等待回正",
}

# ---------- 策略中文备注 ----------
POLICY_LABELS = {
    "source": "源本体策略（四轮小车训练）",
    "finetune_bike": "微调迁移策略 → 两轮平衡车",
    "finetune_quadruped": "微调迁移策略 → 六足机器人",
    "scratch_bike": "从头训练策略 → 两轮平衡车",
    "scratch_quadruped": "从头训练策略 → 六足机器人",
}

POLICY_BEST_EMB = {
    "source": "wheeled",
    "finetune_bike": "bike",
    "finetune_quadruped": "quadruped",
    "scratch_bike": "bike",
    "scratch_quadruped": "quadruped",
}

_improve_lock = threading.Lock()
_improve_busy = False  # 由 _improve_lock 保护，记录是否正有训练任务


def _load_policy(name):
    """按名称加载策略权重，返回 QNet（CPU）。"""
    if name in _policy_cache:
        return _policy_cache[name]
    path = os.path.join(RESULTS, f"{name}.pt")
    if not os.path.exists(path):
        return None
    net = QNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval()
    _policy_cache[name] = net
    return net


def _save_policy(net, name):
    """保存策略并更新缓存。"""
    path = os.path.join(RESULTS, f"{name}.pt")
    torch.save(net.state_dict(), path)
    net.eval()
    _policy_cache[name] = net


def _policy_filename(embodiment, mode):
    """mode: 'source' | 'finetune' | 'scratch'。"""
    if mode == "source":
        return "source"
    return f"{mode}_{embodiment}"


# ---------- API ----------
@app.route("/")
def index():
    return send_from_directory("web", "index.html")


@app.route("/api/metrics")
def api_metrics():
    path = os.path.join(RESULTS, "metrics.json")
    if not os.path.exists(path):
        return jsonify({"error": "metrics.json not found. Run train.py first."}), 404
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(data)


# ---------- 带振荡检测的轨迹推演（rollout / compare 共用） ----------
def _rollout_with_oscillation(net, embodiment, seed, slip_scale, max_steps=200,
                              random_start=False):
    """运行一条轨迹，内置振荡检测：当同一位置在近 8 步内出现超过 3 次且
    只在 ≤2 个位置间跳动时，改选 Q 值次优动作以打破死循环。
    返回 dict: trail, actions, success, fell, steps, info。"""
    env = EmbodimentEnv(embodiment, seed=seed, slip_scale=slip_scale, random_start=random_start)
    obs = env.reset()
    trail = [(env.x, env.y, env.heading, round(env.lean, 3))]
    actions = []
    done = False
    info = {}
    recent_pos = []
    OSC_WIN = 8
    OSC_THR = 3
    for t in range(max_steps):
        with torch.no_grad():
            q = net(torch.as_tensor(obs).unsqueeze(0))
            a = int(q.argmax(dim=1).item())
        cur_pos = (env.x, env.y)
        recent_pos.append(cur_pos)
        if len(recent_pos) > OSC_WIN:
            recent_pos.pop(0)
        if recent_pos.count(cur_pos) > OSC_THR and len(set(recent_pos)) <= 2:
            q_sorted = q[0].sort(descending=True)
            a = int(q_sorted.indices[1].item())
        obs, r, done, info = env.step(a)
        actions.append(a)
        trail.append((env.x, env.y, env.heading, round(env.lean, 3)))
        if done:
            break
    return {
        "trail": trail,
        "actions": actions,
        "success": info.get("success", False),
        "fell": info.get("fell", False),
        "steps": env.steps,
        "info": info,
        "env": env,
    }


@app.route("/api/body_diff")
def api_body_diff():
    path = os.path.join(RESULTS, "metrics.json")
    if not os.path.exists(path):
        return jsonify({"error": "not ready"}), 404
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return jsonify(data.get("body_diff", {}))


@app.route("/api/rollout", methods=["POST"])
def api_rollout():
    """运行一条轨迹。
    body: {"policy": "source"|"finetune_bike"|..., "embodiment": "wheeled"|"bike"|"quadruped",
           "slip_scale": 1.0, "seed": 0}
    返回: {"trail": [...], "success": bool, "fell": bool, "steps": int, "actions": [...]}
    """
    req = request.get_json(force=True)
    policy_name = req.get("policy", "source")
    embodiment = req.get("embodiment", "wheeled")
    slip_scale = float(req.get("slip_scale", 1.0))
    seed = int(req.get("seed", 0))
    max_steps = int(req.get("max_steps", 200))

    net = _load_policy(policy_name)
    if net is None:
        return jsonify({"error": f"policy '{policy_name}' not found"}), 404
    if embodiment not in EMBODIMENTS:
        return jsonify({"error": f"unknown embodiment '{embodiment}'"}), 400

    res = _rollout_with_oscillation(net, embodiment, seed, slip_scale,
                                    max_steps=max_steps, random_start=True)
    env = res["env"]

    return jsonify({
        "trail": res["trail"],
        "actions": res["actions"],
        "success": res["success"],
        "fell": res["fell"],
        "steps": res["steps"],
        "embodiment": embodiment,
        "policy": policy_name,
        "policy_label": POLICY_LABELS.get(policy_name, policy_name),
        "map": [row for row in env.walls.tolist()],
        "start": [res["trail"][0][0], res["trail"][0][1]],
        "goal": list(GOAL),
        "size": SIZE,
        "action_labels": ["前进", "后退", "左转/左移", "右转/右移", "等待回正"],
        "action_labels_en": ["forward", "backward", "left", "right", "wait"],
        "budget": EMBODIMENTS[embodiment]["budget"],
        "improve_count": _improve_count.get(policy_name, 0),
    })


@app.route("/api/compare")
def api_compare():
    """同一策略在三种本体上的零样本迁移对比，返回多条轨迹。"""
    policy_name = request.args.get("policy", "source")
    slip_scale = float(request.args.get("slip_scale", 1.0))
    seed = int(request.args.get("seed", 7))

    net = _load_policy(policy_name)
    if net is None:
        return jsonify({"error": f"policy '{policy_name}' not found"}), 404

    results = {}
    for emb in EMBODIMENTS:
        res = _rollout_with_oscillation(net, emb, seed, slip_scale, max_steps=200,
                                        random_start=False)
        results[emb] = {
            "trail": res["trail"],
            "success": res["success"],
            "fell": res["fell"],
            "steps": res["steps"],
        }

    return jsonify({
        "policy": policy_name,
        "policy_label": POLICY_LABELS.get(policy_name, policy_name),
        "slip_scale": slip_scale,
        "embodiments": list(EMBODIMENTS),
        "results": results,
        "start": list(START),
        "goal": list(GOAL),
        "size": SIZE,
        "map": [row for row in EmbodimentEnv("wheeled").walls.tolist()],
    })


@app.route("/api/policies")
def api_policies():
    """列出所有可用的策略权重文件（附带中文备注）。"""
    policies = []
    if os.path.isdir(RESULTS):
        for f in sorted(os.listdir(RESULTS)):
            if f.endswith(".pt"):
                name = f[:-3]
                policies.append({
                    "id": name,
                    "label": POLICY_LABELS.get(name, name),
                    "best_emb": POLICY_BEST_EMB.get(name, ""),
                })
    return jsonify({"policies": policies})


@app.route("/api/improve", methods=["POST"])
def api_improve():
    """摔倒失败后自动训练改进策略。
    body: {"policy": "source", "embodiment": "bike", "steps": 3000, "slip_scale": 1.0}
    从当前策略权重初始化，在指定本体上用低学习率微调若干步，
    保存更新后的权重并返回改进后的新轨迹。
    """
    global _improve_busy
    if not _improve_lock.acquire(blocking=False):
        return jsonify({"error": "已有训练任务进行中，请稍候"}), 409
    _improve_busy = True
    try:
        from model import train_dqn

        req = request.get_json(force=True)
        policy_name = req.get("policy", "source")
        embodiment = req.get("embodiment", "wheeled")
        improve_steps = int(req.get("steps", 3000))
        slip_scale = float(req.get("slip_scale", 1.0))
        seed = int(req.get("seed", 7))

        net = _load_policy(policy_name)
        if net is None:
            return jsonify({"error": f"policy '{policy_name}' not found"}), 404
        if embodiment not in EMBODIMENTS:
            return jsonify({"error": f"unknown embodiment '{embodiment}'"}), 400

        # 备份原始策略权重（首次改进时备份，后续不覆盖备份）
        os.makedirs(BACKUP_DIR, exist_ok=True)
        backup_path = os.path.join(BACKUP_DIR, f"{policy_name}.pt")
        orig_path = os.path.join(RESULTS, f"{policy_name}.pt")
        if not os.path.exists(backup_path):
            if os.path.exists(orig_path):
                import shutil
                shutil.copy2(orig_path, backup_path)

        # ---- 改进前：评估原始策略在所有本体上的成功率（守卫基线）----
        # 100 个 episode 确保低噪声：对于 94% 成功率的策略，100ep 下结果波动 < 5%
        guard_eps = 100
        old_scores = {}
        for emb_g in EMBODIMENTS:
            sr_old, _ = evaluate(net, emb_g, episodes=guard_eps, seed=777,
                                 slip_scale=1.0, random_start=True)
            old_scores[emb_g] = sr_old

        # 以当前策略为初始化，低学习率微调
        improved_net, _ = train_dqn(
            embodiment,
            total_steps=improve_steps,
            lr=5e-4,
            eps_start=0.3,
            eps_end=0.05,
            eps_decay_steps=2000,
            init_state=net.state_dict(),
            seed=99,
            slip_scale=slip_scale,
            random_start=True,
            eval_every=0,
            verbose=False,
        )

        # ---- 改进后：评估新策略在所有本体上的成功率（守卫验证）----
        new_scores = {}
        for emb_g in EMBODIMENTS:
            sr_new, _ = evaluate(improved_net, emb_g, episodes=guard_eps, seed=777,
                                 slip_scale=1.0, random_start=True)
            new_scores[emb_g] = sr_new

        # ---- 守卫判定：目标本体必须变好，其他本体不允许明显退化 ----
        target_improved = new_scores[embodiment] >= old_scores[embodiment] + 0.05
        guard_ok = target_improved
        guard_details = []
        for emb_g in EMBODIMENTS:
            delta = new_scores[emb_g] - old_scores[emb_g]
            guard_details.append({
                "embodiment": emb_g,
                "before": round(old_scores[emb_g], 3),
                "after": round(new_scores[emb_g], 3),
                "delta": round(delta, 3),
            })
            if emb_g != embodiment and delta < -0.15:
                # 其他本体退化超过 15 个百分点 → 守卫失败
                guard_ok = False

        if not guard_ok:
            # 守卫失败：不保存改进后的权重，保留原始策略
            # （不增加 improve_count，前端会显示守卫拒绝信息）
            return jsonify({
                "improved": False,
                "guard_rejected": True,
                "policy": policy_name,
                "policy_label": POLICY_LABELS.get(policy_name, policy_name),
                "embodiment": embodiment,
                "train_steps": improve_steps,
                "guard_reason": "改进会损害其他本体性能，已撤销" if not target_improved else "目标本体未改善，已撤销",
                "guard_details": guard_details,
                "improve_count": _improve_count.get(policy_name, 0),
            })

        # 守卫通过：保存改进后的策略（覆盖原文件，下次加载即用改进版）
        _save_policy(improved_net, policy_name)
        _improve_count[policy_name] = _improve_count.get(policy_name, 0) + 1

        # 用改进后的策略重新运行一条轨迹
        env = EmbodimentEnv(embodiment, seed=seed, slip_scale=slip_scale, random_start=False)
        obs = env.reset()
        trail = [(env.x, env.y, env.heading, round(env.lean, 3))]
        actions = []
        done = False
        info = {}
        for t in range(200):
            with torch.no_grad():
                q = improved_net(torch.as_tensor(obs).unsqueeze(0))
                a = int(q.argmax(dim=1).item())
            obs, r, done, info = env.step(a)
            actions.append(a)
            trail.append((env.x, env.y, env.heading, round(env.lean, 3)))
            if done:
                break

        return jsonify({
            "improved": True,
            "guard_rejected": False,
            "guard_details": guard_details,
            "policy": policy_name,
            "policy_label": POLICY_LABELS.get(policy_name, policy_name),
            "embodiment": embodiment,
            "train_steps": improve_steps,
            "trail": trail,
            "actions": actions,
            "success": info.get("success", False),
            "fell": info.get("fell", False),
            "steps": env.steps,
            "improve_count": _improve_count.get(policy_name, 0),
            "start": list(START),
            "goal": list(GOAL),
            "size": SIZE,
            "map": [row for row in env.walls.tolist()],
        })
    finally:
        _improve_busy = False
        _improve_lock.release()


@app.route("/api/reset", methods=["POST"])
def api_reset():
    """将策略权重恢复为训练原始版本（从 backup 目录恢复）。
    body: {"policy": "source"}
    """
    req = request.get_json(force=True)
    policy_name = req.get("policy", "source")
    backup_path = os.path.join(BACKUP_DIR, f"{policy_name}.pt")
    orig_path = os.path.join(RESULTS, f"{policy_name}.pt")
    if not os.path.exists(backup_path):
        return jsonify({"error": f"无备份可恢复（策略 '{policy_name}' 从未被自动改进过）"}), 404
    import shutil
    shutil.copy2(backup_path, orig_path)
    _improve_count[policy_name] = 0
    _policy_cache.pop(policy_name, None)
    return jsonify({"restored": True, "policy": policy_name})


if __name__ == "__main__":
    print("Starting embodied-twin server on http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
