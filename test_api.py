"""Quick smoke test for the Flask API.

Run order: start the backend first, then this script.

    python app.py        # in one terminal — serves on 127.0.0.1:5000
    python test_api.py   # in another terminal

If the server is not running, the script exits 1 with a clear message
instead of a raw URLError traceback.
"""
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:5000"
TIMEOUT = 10


def _get(path):
    """Fetch JSON from BASE+path. Return parsed dict. Raise ConnectionError if unreachable."""
    try:
        with urllib.request.urlopen(BASE + path, timeout=TIMEOUT) as resp:
            return json.load(resp)
    except urllib.error.URLError as e:
        raise ConnectionError(
            f"无法连接到后端 {BASE}{path}：{e.reason}。"
            f"\n请先在另一个终端运行 `python app.py` 启动后端，再运行本测试。"
        )


def _post_json(path, payload):
    """POST JSON to BASE+path and return parsed dict."""
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return json.load(resp)
    except urllib.error.URLError as e:
        raise ConnectionError(
            f"无法连接到后端 {BASE}{path}：{e.reason}。"
            f"\n请先在另一个终端运行 `python app.py` 启动后端，再运行本测试。"
        )


def main():
    print("=== API 端点测试 ===")

    # 1. policies
    r = _get("/api/policies")
    print("1. /api/policies:", len(r["policies"]), "policies ->", r["policies"])

    # 2. metrics
    r = _get("/api/metrics")
    sr = r["success_rate"]["source"]
    print(
        "2. /api/metrics: source wheeled =", sr["wheeled"],
        "elapsed =", r["elapsed_sec"], "s",
    )

    # 3. body_diff
    r = _get("/api/body_diff")
    print("3. /api/body_diff: pairs =", r["pairs"])

    # 4. compare
    r = _get("/api/compare?policy=source&slip_scale=1.0&seed=7")
    res = r["results"]
    print(
        "4. /api/compare: wheeled =", res["wheeled"]["success"],
        "bike =", res["bike"]["success"],
        "quad =", res["quadruped"]["success"],
    )

    # 5. rollout
    r = _post_json(
        "/api/rollout",
        {"policy": "finetune_quadruped", "embodiment": "quadruped",
         "slip_scale": 1.0, "seed": 7},
    )
    print(
        "5. /api/rollout (finetune_quad on quad): success =", r["success"],
        "steps =", r["steps"],
    )

    print()
    print("=== 全部 API 测试通过 ===")


if __name__ == "__main__":
    try:
        main()
    except ConnectionError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        sys.exit(1)
    except (KeyError, TypeError) as e:
        print(f"[FAIL] 后端响应结构异常：{e}", file=sys.stderr)
        sys.exit(1)
