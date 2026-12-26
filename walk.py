"""TerraWalk Phase 2: simulated Go2 gait learning using the Phase 1 balance actor."""

import argparse, csv, hashlib, math, threading, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
import mujoco as mj
from stand import Stand, Agent, update, DT, PATH as STANDING

OUT = Path(__file__).resolve().parent / "walk_runs"
LATEST = OUT / "latest.pt"
BATCH = 128
LENGTH = 32
FREQ = 1.8
TARGET = 1.0


class Walker(nn.Module):
    def __init__(self):
        super().__init__()

        def net(n):
            return nn.Sequential(
                nn.Linear(14, 48),
                nn.Tanh(),
                nn.Linear(48, 48),
                nn.Tanh(),
                nn.Linear(48, n),
            )

        self.actor = net(3)
        self.critic = net(1)
        nn.init.orthogonal_(self.actor[-1].weight, 0.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd = nn.Parameter(torch.tensor([-0.45, -1.35, -1.15]))

    def dist(self, x):
        return Normal(self.actor(x), self.logstd.clamp(-2.8, -0.3).exp())


class Course(Stand):
    def __init__(self, base):
        super().__init__()
        self.balance = base.actor.eval().requires_grad_(False)
        self.diag = self.lr * self.fb
        self.draw = lambda label: None
        self.count = 0
        self.dx = self.dy = 0.0
        self.origin = np.zeros(2)

    def stand_action(self):
        return self.balance(torch.from_numpy(self.obs())).detach().numpy()

    def begin(self, rng):
        self.count = 0
        self.dx = self.dy = self.heading = self.t = 0.0
        self.control = np.zeros(3)
        super().reset(rng)
        for _ in range(25):
            _, _, _, fall = super().step(self.stand_action())
            self.draw("RISE")
            if fall:
                break
        if not (0.24 < self.d.qpos[2] < 0.40 and self.d.xmat[self.body, 8] > 0.94):
            raise RuntimeError(
                "Phase 1 could not stand. Check stand.py watch before training."
            )
        self.origin = self.d.qpos[:2].copy()
        self.score = 0.0
        self.maxside = 0.0
        self.fell = False
        return self.features()

    def features(self):
        d = self.d
        phi = 2 * math.pi * FREQ * self.t
        return np.clip(
            np.r_[
                1.0,
                self.dy,
                self.heading,
                d.qvel[:3],
                d.qvel[5],
                d.xmat[self.body, 6:8],
                math.sin(phi),
                math.cos(phi),
                self.control,
            ],
            -3,
            3,
        ).astype("float32")

    def stride(self, action):
        d = self.d
        old = self.dx
        u = np.tanh(action)
        prev = self.control.copy()
        # Each PPO decision lasts four 40 ms balance-control cycles.
        for _ in range(4):
            self.control += 0.4 * (u - self.control)
            length, turn, lift = self.control
            pose = np.tanh(self.stand_action())
            centre = np.clip(
                1.035 - 0.49 * pose[0] + 0.16 * (self.lr * pose[1] + self.fb * pose[2]),
                0.47,
                1.29,
            )
            for _ in range(10):
                phi = 2 * math.pi * FREQ * self.t
                ramp = min(1.0, self.t / 0.35)
                flex = centre + ramp * (0.215 + 0.09 * lift) * np.maximum(
                    0.0, self.diag * math.sin(phi)
                )
                swing = (
                    ramp
                    * (0.31 * length - 0.10 * self.lr * turn)
                    * math.cos(phi + 0.62)
                    * self.diag
                )
                self.target[1::3] = flex + swing
                self.target[2::3] = -2 * flex
                torque = 85 * (self.target - d.qpos[7:]) - 2.1 * d.qvel[6:]
                d.ctrl[:] = np.clip(torque, self.low, self.high)
                mj.mj_step(self.m, d, nstep=2)
                self.t += 0.004
            self.prev = pose
            self.dx, self.dy = d.qpos[:2] - self.origin
            self.maxside = max(self.maxside, abs(self.dy))
            self.heading = math.atan2(d.xmat[self.body, 3], d.xmat[self.body, 0])
            up = d.xmat[self.body, 8]
            self.fell = bool(d.qpos[2] < 0.17 or up < 0.72)
            self.draw("MOVE")
            if self.fell:
                break
        self.count += 1
        speed = (self.dx - old) / 0.16
        reward = (
            3 * speed
            + 0.35 * math.exp(-(((speed - 0.32) / 0.18) ** 2))
            + 0.12
            - 0.55 * abs(self.dy)
            - 0.42 * abs(self.heading)
            - 0.1 * abs(d.qvel[1])
            - 0.7 * (1 - up)
            - 0.03 * np.sum((prev - self.control) ** 2)
            - 6 * self.fell
        )
        self.score += float(reward)
        return self.features(), float(reward), self.fell or self.count >= LENGTH

    def passed(self):
        return bool(
            not self.fell
            and self.dx >= TARGET
            and self.maxside <= 0.40
            and abs(self.heading) < 0.55
            and self.d.qpos[2] > 0.215
            and self.d.xmat[self.body, 8] > 0.92
        )


class Stop(Exception):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["test", "train", "resume", "watch"])
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--fast", action="store_true")
    args = p.parse_args()
    if args.steps < 1 or args.episodes < 1:
        p.error("Use positive counts")
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    base = Agent()
    actor = Walker()
    opt = torch.optim.Adam(actor.parameters(), lr=0.0015)
    steps = batches = episodes = 0
    if args.mode in ("resume", "watch"):
        if not LATEST.is_file():
            p.error("Missing walk_runs/latest.pt. Use train first.")
        ck = torch.load(LATEST, map_location="cpu", weights_only=True)
        base.load_state_dict(ck["base"])
        actor.load_state_dict(ck["walker"])
        opt.load_state_dict(ck["optim"])
        steps, batches, episodes = ck["counts"]
        torch.set_rng_state(ck["torch"])
        rng.bit_generator.state = ck["rng"]
        fingerprint = ck["standing_sha"]
    else:
        if not STANDING.is_file():
            p.error("Missing stand_runs/latest.pt. Complete Phase 1 first.")
        ck = torch.load(STANDING, map_location="cpu", weights_only=True)
        base.load_state_dict(ck["agent"])
        fingerprint = hashlib.sha256(STANDING.read_bytes()).hexdigest()
    env = Course(base)
    print(
        "Loaded standing actor",
        fingerprint[:12],
        "| frozen during walking training",
        flush=True,
    )
    if args.mode == "test":
        env.begin(np.random.default_rng(42))
        print(
            f"PASS | rose to {env.d.qpos[2] * 100:.1f} cm | standing model compatible"
        )
        return
    OUT.mkdir(exist_ok=True)
    stamp = str(time.time_ns())
    log = OUT / (args.mode + "-" + stamp + ".csv")
    log.write_text(
        "mode,steps,episode,forward_m,max_side_m,heading_rad,fall,return,pass\n"
    )

    def save():
        tmp = OUT / (stamp + ".tmp")
        torch.save(
            dict(
                base=base.state_dict(),
                walker=actor.state_dict(),
                optim=opt.state_dict(),
                counts=(steps, batches, episodes),
                rng=rng.bit_generator.state,
                torch=torch.get_rng_state(),
                standing_sha=fingerprint,
            ),
            tmp,
        )
        if args.mode == "train" and batches == 1 and LATEST.exists():
            from shutil import copy2
            copy2(LATEST, OUT / (stamp + "-previous.pt"))
        tmp.replace(LATEST)
        print("Saved", LATEST, flush=True)

    view = None
    phase = "CHECK"
    fast = args.fast
    paused = quit_requested = False
    last = "pending"
    trial = 0

    def key(k):
        nonlocal paused, fast, quit_requested
        if k == ord("Q"):
            quit_requested = True
        if k == ord("P"):
            paused = not paused
        if k == ord("F"):
            fast = not fast

    def draw(label):
        if view is None:
            return
        if quit_requested or not view.is_running():
            raise Stop()
        if fast and not paused and round(env.d.time / DT) % 8:
            return
        start = time.perf_counter()
        while True:
            if quit_requested or not view.is_running():
                raise Stop()
            with view.lock():
                view.cam.lookat[:2] = env.d.qpos[:2]
            mode = "PAUSED" if paused else phase + " " + str(trial) + " / " + label
            text = "TerraWalk  /  Go2\nDecisions / updates\nForward / goal\nSide drift\nHeight\nScore\nLast check\nP pause   F speed   Q quit"
            vals = (
                f"{mode}\n{steps:,} / {batches}\n{env.dx:+.2f} / 1.00 m\n{env.dy:+.2f} m\n{env.d.qpos[2] * 100:.1f} cm\n{env.score:.1f}\n{last}\n"
                + ("FAST" if fast else "LIVE")
            )
            view.set_texts(
                (mj.mjtFont.mjFONT_SHADOW, mj.mjtGridPos.mjGRID_TOPLEFT, text, vals)
            )
            view.sync(state_only=True)
            if not paused:
                break
            time.sleep(0.04)
        if not fast:
            time.sleep(max(0, DT - (time.perf_counter() - start)))

    def report():
        ok = int(env.passed())
        with log.open("a", newline="") as f:
            csv.writer(f).writerow(
                [
                    phase,
                    steps,
                    trial,
                    env.dx,
                    env.maxside,
                    env.heading,
                    int(env.fell),
                    env.score,
                    ok,
                ]
            )
        print(
            f"{phase} {trial} | step {steps} | forward {env.dx:.2f} m | max drift {env.maxside:.2f} m | score {env.score:.1f} | {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        return ok

    def evaluate(n, seed):
        nonlocal phase, trial, last
        phase = "CHECK"
        wins = 0
        for i in range(n):
            trial = i + 1
            obs = env.begin(np.random.default_rng(seed + i))
            while True:
                with torch.no_grad():
                    a = actor.actor(torch.from_numpy(obs)).numpy()
                obs, _, done = env.stride(a)
                if done:
                    break
            wins += report()
        last = f"{wins}/{n} passed"
        print(last, flush=True)

    try:
        if not args.headless:
            import mujoco.viewer as viewer

            env.reset(np.random.default_rng(1))
            threads = set(threading.enumerate())
            view = viewer.launch_passive(
                env.m, env.d, key_callback=key, show_left_ui=False, show_right_ui=False
            )
            with view.lock():
                view.cam.distance = 2.2
                view.cam.lookat[:] = [0, 0, 0.24]
                view.cam.azimuth = 108
                view.cam.elevation = -17
                view.user_scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                view.user_scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
            view.sync()
            env.draw = draw
        if args.mode == "watch":
            evaluate(args.episodes, 30000)
            return
        if args.mode == "train":
            evaluate(1, 12000)
        end = steps + math.ceil(args.steps / BATCH) * BATCH
        while steps < end:
            phase = "TRAIN"
            rows = []
            done = True
            for _ in range(BATCH):
                if done:
                    trial = episodes + 1
                    obs = env.begin(rng)
                with torch.no_grad():
                    x = torch.from_numpy(obs)
                    dist = actor.dist(x)
                    a = dist.sample()
                    lp = dist.log_prob(a).sum().item()
                    val = actor.critic(x).item()
                nxt, r, done = env.stride(a.numpy())
                rows.append((obs, a.numpy(), lp, r, 1.0 - done, val))
                steps += 1
                obs = nxt
                if done:
                    episodes += 1
                    report()
            update(actor, opt, rows, obs)
            batches += 1
            print(f"PPO update {batches} | {steps} decisions", flush=True)
            save()
            if batches % 4 == 0 or steps >= end:
                evaluate(2, 12000)
    except (Stop, KeyboardInterrupt):
        print("Stopped. Only complete batches are saved.")
    finally:
        if view is not None:
            view.close()
            for thread in set(threading.enumerate()) - threads:
                if thread.daemon:
                    thread.join(timeout=3)


if __name__ == "__main__":
    main()
