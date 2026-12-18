"""Flask 后端：加载训练好的策略，提供仿真与可视化 API。

端点：
  GET  /                     → 前端页面
  GET  /api/metrics          → 训练结果汇总（成功率、本体差异等）
  POST /api/rollout          → 指定策略+本体运行一条轨迹，返回逐步状态
  GET  /api/compare          → 同一策略在三种本体上的零样本迁移对比
  GET  /api/body_diff        → 本体差异度量矩阵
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

# ---------- 模型缓存 ----------
_policy_cache = {}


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
    返回: {"trajectory": [[x,y,heading,...],...], "success": bool, "steps": int, "actions": [...]}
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
        "map": [row for row in env.walls.tolist()],
        "start": list(START),
        "goal": list(GOAL),
        "size": SIZE,
        "action_labels": ["forward", "backward", "left", "right", "wait"],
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
    """列出所有可用的策略权重文件。"""
    policies = []
    if os.path.isdir(RESULTS):
        for f in sorted(os.listdir(RESULTS)):
            if f.endswith(".pt"):
                policies.append(f[:-3])
    return jsonify({"policies": policies})


if __name__ == "__main__":
    print("Starting embodied-twin server on http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
