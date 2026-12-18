import json, urllib.request

print("=== API 端点测试 ===")

# 1. policies
r = json.load(urllib.request.urlopen("http://127.0.0.1:5000/api/policies"))
print("1. /api/policies:", len(r["policies"]), "policies ->", r["policies"])

# 2. metrics
r = json.load(urllib.request.urlopen("http://127.0.0.1:5000/api/metrics"))
sr = r["success_rate"]["source"]
print("2. /api/metrics: source wheeled =", sr["wheeled"], "elapsed =", r["elapsed_sec"], "s")

# 3. body_diff
r = json.load(urllib.request.urlopen("http://127.0.0.1:5000/api/body_diff"))
print("3. /api/body_diff: pairs =", r["pairs"])

# 4. compare
r = json.load(urllib.request.urlopen("http://127.0.0.1:5000/api/compare?policy=source&slip_scale=1.0&seed=7"))
res = r["results"]
print("4. /api/compare: wheeled =", res["wheeled"]["success"], "bike =", res["bike"]["success"], "quad =", res["quadruped"]["success"])

# 5. rollout
data = json.dumps({"policy": "finetune_quadruped", "embodiment": "quadruped", "slip_scale": 1.0, "seed": 7}).encode()
req = urllib.request.Request("http://127.0.0.1:5000/api/rollout", data=data, headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req))
print("5. /api/rollout (finetune_quad on quad): success =", r["success"], "steps =", r["steps"])

print()
print("=== 全部 API 测试通过 ===")
