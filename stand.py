"""TerraWalk phase 1. Simulation only. PPO on a structured leg controller."""

from pathlib import Path
import threading
import argparse, time, math, csv
import numpy as np
import mujoco as mj
import torch
from torch import nn
from torch.distributions import Normal

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "mujoco_menagerie/unitree_go2/scene.xml"
OUT = ROOT / "stand_runs"
PATH = OUT / "latest.pt"
DT = 0.04
HORIZON = 100
BATCH = 256
torch.set_num_threads(1)


class Stand:
    def __init__(self):
        self.m = mj.MjModel.from_xml_path(str(MODEL))
        self.d = mj.MjData(self.m)
        if (self.m.nu, self.m.nq) != (12, 19) or not np.array_equal(
            self.m.actuator_trnid[:, 0], np.arange(1, 13)
        ):
            raise ValueError(
                "Expected the Menagerie Unitree Go2 with 12 ordered motors"
            )
        self.m.opt.timestep = 0.002
        self.body = self.m.body("base").id
        self.low, self.high = self.m.actuator_ctrlrange.T.copy()
        self.lr = np.array([1, -1, 1, -1])
        self.fb = np.array([1, 1, -1, -1])

    def reset(self, rng):
        d = self.d
        mj.mj_resetData(self.m, d)
        angle = rng.uniform(1.135, 1.21)
        d.qpos[:7] = [0, 0, 0.426 * math.cos(angle) + 0.027, 1, 0, 0, 0]
        d.qpos[7:] = np.tile([0, angle, -2 * angle], 4)
        d.qvel[:2] = rng.uniform(-0.05, 0.05, 2)
        self.target = d.qpos[7:].copy()
        self.push = rng.uniform(-32, 32, 2)
        self.n = self.hold = self.best = 0
        self.score = 0.0
        self.prev = np.zeros(3)
        mj.mj_forward(self.m, d)
        return self.obs()

    def obs(self):
        d = self.d
        return np.clip(
            np.r_[
                1.0,
                (d.qpos[2] - 0.25) * 6,
                d.xmat[self.body, 6:9],
                d.qvel[:6] * 0.35,
                d.qpos[7:] - np.tile([0, 1, -2], 4),
                d.qvel[6:] * 0.08,
                self.prev,
            ],
            -4,
            4,
        ).astype("float32")

    def step(self, a):
        # Policy chooses shared extension plus left/right and front/rear corrections.
        d = self.d
        u = np.tanh(a)
        theta = np.clip(
            1.035 - 0.49 * u[0] + 0.16 * (self.lr * u[1] + self.fb * u[2]), 0.47, 1.29
        )
        pose = np.column_stack((np.zeros(4), theta, -2 * theta)).ravel()
        self.target += np.clip(0.40 * (pose - self.target), -0.17, 0.17)
        d.xfrc_applied[self.body, :2] = self.push if 40 <= self.n < 44 else 0.0
        for _ in range(10):
            torque = 85 * (self.target - d.qpos[7:]) - 2.1 * d.qvel[6:]
            d.ctrl[:] = np.clip(torque, self.low, self.high)
            mj.mj_step(self.m, d, nstep=2)
        self.n += 1
        z = d.qpos[2]
        up = d.xmat[self.body, 8]
        speed = np.linalg.norm(d.qvel[:3])
        spin = np.linalg.norm(d.qvel[3:6])
        drift = np.linalg.norm(d.qpos[:2])
        stable = bool(
            0.275 <= z <= 0.355
            and up >= 0.97
            and speed < 0.25
            and spin < 0.8
            and drift < 0.25
        )
        self.hold = self.hold + 1 if stable else 0
        self.best = max(self.hold, self.best)
        fall = bool(z < 0.105 or up < 0.65 or drift > 0.55)
        r = (
            math.exp(-(((z - 0.31) / 0.075) ** 2))
            + 0.5 * stable
            - 0.4 * (1 - up)
            - 0.08 * speed
            - 0.03 * spin
            - 0.025 * np.sum((u - self.prev) ** 2)
            - 4 * fall
        )
        self.prev = u
        self.score += float(r)
        return self.obs(), float(r), fall or self.n >= HORIZON, fall


class Agent(nn.Module):
    def __init__(self):
        super().__init__()

        def net(n):
            return nn.Sequential(
                nn.Linear(38, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, n),
            )

        self.actor = net(3)
        self.critic = net(1)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd = nn.Parameter(torch.tensor([-0.85, -1.35, -1.35]))

    def dist(self, x):
        return Normal(self.actor(x), self.logstd.clamp(-3, -0.6).exp())


def update(agent, opt, rows, obs):
    x, a, lp, r, mask, value = [
        torch.tensor(np.array(c), dtype=torch.float32) for c in zip(*rows)
    ]
    with torch.no_grad():
        future = agent.critic(torch.from_numpy(obs)).item()
        adv = torch.zeros_like(r)
        gae = 0.0
        for t in reversed(range(len(r))):
            gae = r[t] + 0.98 * mask[t] * (future + 0.95 * gae) - value[t]
            adv[t] = gae
            future = value[t]
        ret = adv + value
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(6):
        for j in torch.randperm(len(rows)).split(64):
            pi = agent.dist(x[j])
            ratio = (pi.log_prob(a[j]).sum(1) - lp[j]).exp()
            loss = -torch.minimum(ratio * adv[j], ratio.clamp(0.8, 1.2) * adv[j]).mean()
            loss += 0.5 * (agent.critic(x[j]).flatten() - ret[j]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["train", "resume", "watch", "test"])
    ap.add_argument(
        "--steps", type=int, default=5120, help="Additional steps, rounded up to 256"
    )
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    if args.steps < 1 or args.episodes < 1:
        ap.error("Use positive counts")
    if not MODEL.is_file():
        ap.error("Missing " + str(MODEL) + " (place stand.py in TerraWalkAI)")
    training = args.mode in ("train", "resume")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    env = Stand()
    agent = Agent()
    opt = torch.optim.Adam(agent.parameters(), lr=0.0006)
    total = batches = episodes = 0
    if args.mode in ("resume", "watch"):
        if not PATH.exists():
            ap.error("Run train first. No stand_runs/latest.pt found.")
        state = torch.load(PATH, weights_only=True, map_location="cpu")
        agent.load_state_dict(state["agent"])
        opt.load_state_dict(state["optimizer"])
        total, batches, episodes = state["counts"]
        torch.set_rng_state(state["torch"])
        rng.bit_generator.state = state["numpy"]
    elif args.mode == "test":
        ob = env.reset(rng)
        for _ in range(25):
            with torch.no_grad():
                act = agent.actor(torch.from_numpy(ob)).numpy()
            ob, _, _, _ = env.step(act)
        assert np.isfinite(ob).all() and env.d.time > 0.99
        print("PASS | Go2 model | 12 motors | policy | 1 second of physics")
        return
    OUT.mkdir(exist_ok=True)
    uid = time.strftime("%Y%m%d-%H%M%S") + "-" + str(time.time_ns() % 1000000000)
    log = OUT / (uid + "-" + args.mode + ".csv")
    log.write_text("phase,steps,updates,episode,reward,best_seconds,passed,fall\n")
    archived = False

    def save():
        nonlocal archived
        tmp = OUT / (uid + ".tmp")
        torch.save(
            dict(
                agent=agent.state_dict(),
                optimizer=opt.state_dict(),
                counts=(total, batches, episodes),
                torch=torch.get_rng_state(),
                numpy=rng.bit_generator.state,
            ),
            tmp,
        )
        if args.mode == "train" and PATH.exists() and not archived:
            PATH.replace(OUT / (uid + "-previous.pt"))
        archived = True
        tmp.replace(PATH)
        print("Saved", PATH, flush=True)

    view = None
    fast = args.fast
    paused = quit_now = False
    status = "No check yet"

    def key(k):
        nonlocal fast, paused, quit_now
        if k == ord("P"):
            paused = not paused
        if k == ord("F"):
            fast = not fast
        if k == ord("Q"):
            quit_now = True

    def running():
        return not quit_now and (view is None or view.is_running())

    def display(label, t0):
        if view is None:
            return
        if fast and not paused and env.n % 10 and env.n != 1:
            return
        while running():
            info = (
                ("PAUSED" if paused else label) + "    " + ("FAST" if fast else "LIVE")
            )
            left = "TerraWalk  /  Go2\nTraining steps\nPPO batches\nBody height\nStable hold\nEpisode reward\nLast check\nP pause   F speed   Q quit"
            right = f"{info}\n{total:,}\n{batches}\n{env.d.qpos[2] * 100:.1f} cm\n{DT * env.hold:.2f} / 2.00 s\n{env.score:.1f}\n{status}\n "
            view.set_texts(
                (mj.mjtFont.mjFONT_SHADOW, mj.mjtGridPos.mjGRID_TOPLEFT, left, right)
            )
            view.sync(state_only=True)
            if not paused:
                break
            time.sleep(0.04)
        if not fast:
            time.sleep(max(0.0, DT - (time.perf_counter() - t0)))

    def record(phase, ep, fall):
        passed = env.hold >= 50 and not fall
        with log.open("a", newline="") as f:
            csv.writer(f).writerow(
                [
                    phase,
                    total,
                    batches,
                    ep,
                    round(env.score, 3),
                    round(env.best * DT, 2),
                    int(passed),
                    int(fall),
                ]
            )
        print(
            f"{phase} {ep} | step {total} | reward {env.score:.1f} | longest hold {env.best * DT:.2f}s | final hold {env.hold * DT:.2f}s | {'PASS' if passed else 'FAIL'}",
            flush=True,
        )
        return int(passed)

    def evaluate(n, seed):
        nonlocal status
        wins = 0
        for i in range(n):
            ob = env.reset(np.random.default_rng(seed + i))
            while running():
                t0 = time.perf_counter()
                with torch.no_grad():
                    a = agent.actor(torch.from_numpy(ob)).numpy()
                ob, _, done, fall = env.step(a)
                display(f"CHECK {i + 1}/{n}", t0)
                if done:
                    wins += record("check", i + 1, fall)
                    break
            if not running():
                return
        status = f"{wins}/{n} passed"
        print("Balance check:", status, flush=True)

    try:
        env.reset(np.random.default_rng(0))
        if not args.headless:
            import mujoco.viewer as viewer

            prior_threads = set(threading.enumerate())
            view = viewer.launch_passive(
                env.m, env.d, key_callback=key, show_left_ui=False, show_right_ui=False
            )
            with view.lock():
                view.cam.lookat[:] = [0, 0, 0.21]
                view.cam.distance = 1.65
                view.cam.elevation = -16
                view.cam.azimuth = 125
                view.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                view.user_scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
            view.sync()
        if not training:
            evaluate(args.episodes, 20000)
            return
        goal = total + math.ceil(args.steps / BATCH) * BATCH
        print(f"PPO | {total} -> {goal} | {log}", flush=True)
        if args.mode == "train":
            evaluate(1, 10000)
        while total < goal and running():
            ob = env.reset(rng)
            rows = []
            for i in range(BATCH):
                if not running():
                    break
                t0 = time.perf_counter()
                with torch.no_grad():
                    x = torch.from_numpy(ob)
                    pi = agent.dist(x)
                    a = pi.sample()
                    lp = pi.log_prob(a).sum().item()
                    val = agent.critic(x).item()
                nxt, reward, done, fall = env.step(a.numpy())
                rows.append((ob, a.numpy(), lp, reward, 1.0 - done, val))
                ob = nxt
                total += 1
                display(f"TRAIN {episodes + 1}", t0)
                if done:
                    episodes += 1
                    record("train", episodes, fall)
                    ob = env.reset(rng)
            if len(rows) == BATCH:
                update(agent, opt, rows, ob)
                batches += 1
                # Gradually reduce exploration while preserving a stochastic policy.
                with torch.no_grad():
                    agent.logstd.clamp_(
                        max=max(-2.6, -0.85 - 0.11 * max(0, batches - 5))
                    )
                print(f"PPO batch {batches} complete | {total} steps", flush=True)
                save()
                if (batches % 5 == 0 or total >= goal) and running():
                    evaluate(3, 10000)
            else:
                print("Partial batch discarded. Last completed batch remains saved.")
    except KeyboardInterrupt:
        print("Stopped. Last completed batch remains saved.")
    finally:
        if view is not None:
            view.close()
            # Let MuJoCo finish shutting down GL before interpreter exit.
            for thread in set(threading.enumerate()) - prior_threads:
                if thread.daemon:
                    thread.join(timeout=3.0)


if __name__ == "__main__":
    main()
