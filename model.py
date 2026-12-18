"""DQN 策略网络与训练器（纯 PyTorch，CPU 可跑）。"""
import copy
import numpy as np
import torch
import torch.nn as nn

from env import EmbodimentEnv, OBS_DIM, N_ACTIONS


class QNet(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=N_ACTIONS, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head = nn.Linear(hidden, n_actions)

    def forward(self, x):
        return self.head(self.encoder(x))


class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.cap = capacity
        self.s = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.a = np.zeros((capacity,), dtype=np.int64)
        self.r = np.zeros((capacity,), dtype=np.float32)
        self.s2 = np.zeros((capacity, OBS_DIM), dtype=np.float32)
        self.d = np.zeros((capacity,), dtype=np.float32)
        self.n = 0
        self.ptr = 0

    def push(self, s, a, r, s2, done):
        i = self.ptr
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.s2[i] = s2
        self.d[i] = float(done)
        self.ptr = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.n, size=batch)
        return (
            torch.as_tensor(self.s[idx]),
            torch.as_tensor(self.a[idx]),
            torch.as_tensor(self.r[idx]),
            torch.as_tensor(self.s2[idx]),
            torch.as_tensor(self.d[idx]),
        )


def select_action(net, obs, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(N_ACTIONS))
    with torch.no_grad():
        q = net(torch.as_tensor(obs).unsqueeze(0))
    return int(q.argmax(dim=1).item())


def train_dqn(
    embodiment,
    total_steps=20000,
    lr=1e-3,
    gamma=0.97,
    batch=64,
    eps_start=1.0,
    eps_end=0.05,
    eps_decay_steps=15000,
    target_update=300,
    warmup=1000,
    init_state=None,
    seed=0,
    slip_scale=1.0,
    random_start=True,
    verbose=False,
    eval_every=0,
    eval_episodes=60,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = QNet()
    if init_state is not None:
        net.load_state_dict(init_state)
    target = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    buf = ReplayBuffer()
    env = EmbodimentEnv(embodiment, seed=seed, slip_scale=slip_scale, random_start=random_start)

    obs = env.reset()
    ep_success = 0
    ep_reward = 0.0
    recent_success = []
    history = []
    step = 0
    next_eval = eval_every
    while step < total_steps:
        frac = min(1.0, step / max(1, eps_decay_steps))
        eps = eps_start + (eps_end - eps_start) * frac
        a = select_action(net, obs, eps, rng)
        obs2, r, done, info = env.step(a)
        buf.push(obs, a, r, obs2, done)
        obs = obs2
        ep_reward += r
        step += 1

        if eval_every and step >= next_eval:
            sr, _ = evaluate(net, embodiment, episodes=eval_episodes, seed=999, random_start=random_start)
            history.append({"steps": step, "success": sr})
            next_eval += eval_every

        if done:
            if info["success"]:
                ep_success += 1
            recent_success.append(1.0 if info["success"] else 0.0)
            if len(recent_success) > 200:
                recent_success.pop(0)
            if verbose and step % 5000 < 100 and len(recent_success) >= 50 and len(recent_success) % 100 == 0:
                print(f"[{embodiment}] step={step} eps={eps:.2f} success(200ep)={np.mean(recent_success):.2f}")
            ep_reward = 0.0
            obs = env.reset()

        if step >= warmup and buf.n >= batch:
            s, a_t, r_t, s2, d_t = buf.sample(batch, rng)
            q = net(s).gather(1, a_t.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                q_next = target(s2).max(dim=1)[0]
                y = r_t + gamma * q_next * (1.0 - d_t)
            loss = nn.functional.smooth_l1_loss(q, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if step % target_update == 0:
                target.load_state_dict(net.state_dict())

    return net, history


@torch.no_grad()
def evaluate(net, embodiment, episodes=200, seed=123, slip_scale=1.0, random_start=True):
    rng = np.random.default_rng(seed)
    env = EmbodimentEnv(embodiment, seed=seed, slip_scale=slip_scale, random_start=random_start)
    wins = 0
    lengths = []
    for _ in range(episodes):
        obs = env.reset()
        done = False
        info = {}
        steps = 0
        while not done:
            q = net(torch.as_tensor(obs).unsqueeze(0))
            a = int(q.argmax(dim=1).item())
            obs, r, done, info = env.step(a)
            steps += 1
        wins += 1 if info.get("success") else 0
        lengths.append(steps)
    return wins / episodes, float(np.mean(lengths))
