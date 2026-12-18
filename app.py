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

_improve_lock = False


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

    env = EmbodimentEnv(embodiment, seed=seed, slip_scale=slip_scale, random_start=False)
    obs = env.reset()
    trajectory = []
    actions = []
    trail = [(env.x, env.y, env.heading, env.lean)]

    done = False
    info = {}
    for t in range(max_steps):
        with torch.no_grad():
            q = net(torch.as_tensor(obs).unsqueeze(0))
            a = int(q.argmax(dim=1).item())
        obs, r, done, info = env.step(a)
        actions.append(a)
        trail.append((env.x, env.y, env.heading, round(env.lean, 3)))
        if done:
            break

    return jsonify({
        "trail": trail,
        "actions": actions,
        "success": info.get("success", False),
        "fell": info.get("fell", False),
        "steps": env.steps,
        "embodiment": embodiment,
        "policy": policy_name,
        "policy_label": POLICY_LABELS.get(policy_name, policy_name),
        "map": [row for row in env.walls.tolist()],
        "start": list(START),
        "goal": list(GOAL),
        "size": SIZE,
        "action_labels": ["前进", "后退", "左转/左移", "右转/右移", "等待回正"],
        "action_labels_en": ["forward", "backward", "left", "right", "wait"],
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
        env = EmbodimentEnv(emb, seed=seed, slip_scale=slip_scale, random_start=False)
        obs = env.reset()
        trail = [(env.x, env.y, env.heading, round(env.lean, 3))]
        done = False
        info = {}
        for t in range(200):
            with torch.no_grad():
                q = net(torch.as_tensor(obs).unsqueeze(0))
                a = int(q.argmax(dim=1).item())
            obs, r, done, info = env.step(a)
            trail.append((env.x, env.y, env.heading, round(env.lean, 3)))
            if done:
                break
        results[emb] = {
            "trail": trail,
            "success": info.get("success", False),
            "fell": info.get("fell", False),
            "steps": env.steps,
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
    global _improve_lock
    if _improve_lock:
        return jsonify({"error": "已有训练任务进行中，请稍候"}), 409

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

    _improve_lock = True
    try:
        from model import train_dqn

        # 备份原始策略权重（首次改进时备份，后续不覆盖备份）
        os.makedirs(BACKUP_DIR, exist_ok=True)
        backup_path = os.path.join(BACKUP_DIR, f"{policy_name}.pt")
        if not os.path.exists(backup_path):
            orig_path = os.path.join(RESULTS, f"{policy_name}.pt")
            if os.path.exists(orig_path):
                import shutil
                shutil.copy2(orig_path, backup_path)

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

        # 保存改进后的策略（覆盖原文件，下次加载即用改进版）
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
        _improve_lock = False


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
