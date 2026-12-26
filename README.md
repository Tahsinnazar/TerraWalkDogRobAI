# TerraWalkDogRobAI

Standing and forward walking with a simulated Unitree Go2

Muhammad Tahseen Nazar · BS Artificial Intelligence

[Demo](#demo) · [Results](#walking-results) · [Roadmap](#roadmap) · [Run locally](#run-locally) · [Training design](#training-design) · [Credits](#credits-and-licensing)

2 of 8 phases complete. The simulated Go2 can rise from a crouch, balance and walk forward on a flat floor. In ten evaluation trials, it passed the one-metre walking test every time. It travelled 1.88 m with 0.10 m maximum sideways drift in each trial, rounded to two decimal places.

The next goal is to make the dog respond to direction commands. Phases 3–8 are pending.

![TerraWalkDogRobAI walking evaluation](media/TerraWalkDogRobAI-walk-evaluation.png)

## Demo

The Unitree Go2 model in MuJoCo, before standing and walking training.

![TerraWalkDogRobAI Go2 in MuJoCo](media/TerraWalkDogRobAI-go2-mujoco.png)

Early walking training. The robot is learning to step forward while the standing policy keeps providing balance corrections.

![TerraWalkDogRobAI early walking training](media/TerraWalkDogRobAI-walk-training.png)

![TerraWalkDogRobAI walking training demo](media/TerraWalkDogRobAI-walk-training.gif)

[Watch the walking training video](media/TerraWalkDogRobAI-walk-training.mp4)

Saved-policy evaluation. Learning is off. The overlay and terminal show the one-metre walking checks.

![TerraWalkDogRobAI walking evaluation demo](media/TerraWalkDogRobAI-walk-evaluation.gif)

[Watch the walking evaluation video](media/TerraWalkDogRobAI-walk-evaluation.mp4)

## Why I built TerraWalk AI

After working on robotic manipulation in RoboRobust and drone navigation in AeroNav, I wanted to study a movement that looks simple until you try to control it. A four-legged robot has to shift its weight as its feet leave the ground. How much of what it learns while standing can it reuse when it takes its first steps?

I started with Unitree RL Gym as a reference for Go2 locomotion. I already had MuJoCo and PyTorch running on Ubuntu, so I built a smaller experiment around the Go2 model in MuJoCo Menagerie. That let me watch the robot and its training statistics in the same 3D window.

I split the work into two policies. The first learns balance. I keep that policy fixed while a second learns how to adjust the steps. This makes it possible to experiment with walking without overwriting the standing model.

## Roadmap

| Phase | Skill | Status | Completion test or intended outcome |
| --- | --- | --- | --- |
| 1 | Standing and balancing | Complete | Rise from a crouch and remain stable for the final two seconds of a trial. |
| 2 | Forward walking | Complete | Travel at least 1 m on flat ground while staying upright and within the drift and heading limits. |
| 3 | Directional movement | Pending | Follow commands to turn left, turn right, move backward and stop. |
| 4 | Speed control and running | Pending | Track different requested speeds and change pace smoothly. |
| 5 | Fall recovery | Pending | Recover from fallen starting positions without a manual reset. |
| 6 | Uneven terrain | Pending | Maintain balance across slopes and irregular ground. |
| 7 | Stair climbing | Pending | Ascend and descend steps of different heights. |
| 8 | Autonomous obstacle avoidance | Pending | Detect obstacles and reach a destination without collisions. |

## Walking results

I evaluated the saved walking policy using `walk.py watch --episodes 10`. Learning was disabled. The policy used its predicted actions without the random exploration used in training.

| Measurement | Observed result |
| --- | --- |
| Walking decisions in the saved checkpoint | 1,920 |
| Completed PPO updates at 128 decisions each | 15 |
| Successful evaluation trials | 10 / 10 |
| Forward displacement per trial | 1.88 m |
| Required forward displacement | 1.00 m |
| Maximum sideways drift per trial | 0.10 m |
| Mean of the displayed episode scores | 45.41 |

[View the ten recorded trials](results/phase2-watch.csv)

The CSV is a transcription of the rounded terminal output from my Ubuntu laptop. Nine trials showed a score of 45.4 and one showed 45.5. The standing model fingerprint printed during evaluation was `22a7b8b87bef`. The 1,920 decisions refer to walking training alone. The Phase 1 training count is separate.

**What counts as a pass?** The robot first has one simulated second to stand. Forward displacement is measured from the end of that rise. Over the next 5.12 seconds it must avoid a fall, finish at least 1 m forward and keep maximum sideways drift at or below 0.40 m. It must finish with a heading error below 0.55 radians, body height above 0.215 m and an upright alignment score above 0.92.

**What the result establishes.** The saved policy repeated a short forward walk under small changes in initial conditions. All ten trials used the same flat scene, the same robot and a single trained policy. The similar results tell us little about unfamiliar terrain, large disturbances or other training seeds. I have not measured how much reusing the balance policy improves learning compared with training a separate walking controller from scratch.

## Training design

### Phase 1 · Stand and balance

[stand.py](stand.py) starts with randomly initialized policy weights. Each attempt begins in a crouch with a slightly different leg angle and initial velocity. A brief horizontal push during the attempt tests the robot's balance.

- The actor receives 38 values describing body state, joint state and the previous action.
- Three actions control overall leg extension, left–right balance and front–rear balance.
- A proportional–derivative (PD) controller converts the resulting joint targets into bounded torques for the 12 motors.
- The reward favors a body height near 31 cm and stable posture. It penalizes tilt, excessive movement, abrupt action changes and falls.

A successful four-second attempt ends with two continuous seconds of stability. During that hold, the body must remain between 27.5 and 35.5 cm high, with limited tilt, linear speed, angular speed and drift. A robot that briefly stands and then falls fails the test.

### Phase 2 · Walk forward

[walk.py](walk.py) loads the saved standing actor and freezes its weights. It runs that actor throughout the walk to keep producing balance corrections. A second PPO policy learns stride length, a steering correction and foot lift from 14 inputs.

A fixed 1.8 Hz rhythm coordinates diagonal leg pairs. The walking policy adjusts this pattern. The rhythm and the low-level motor controller are engineered parts of the system. The current steering correction helps maintain a straight course. Following a requested turn remains a Phase 3 goal.

The walking reward favors forward progress and speeds near 0.32 m/s. It penalizes sideways motion, heading error, tilt, abrupt command changes and falls. Reward and task success are separate measurements. A trial can earn a positive score and still finish short of the goal.

| Setting | Phase 1 | Phase 2 |
| --- | --- | --- |
| Actor and critic hidden layers | 64, 64 | 48, 48 |
| Decision interval | 0.04 s | 0.16 s |
| Decisions per PPO update | 256 | 128 |
| Learning rate | 0.0006 | 0.0015 |
| Physics timestep | 0.002 s | 0.002 s |

Both trainers use a compact PyTorch implementation of Proximal Policy Optimization. They run on CPU and use MuJoCo for physics. Neither Isaac Gym nor a physical Go2 is required.

## Run locally

### 1. Get the code and Go2 model

These commands assume Ubuntu with Git and uv installed. If you already have this repository, start in its root directory and skip the first two commands.

```bash
git clone https://github.com/Tahsinnazar/TerraWalkDogRobAI.git
cd TerraWalkDogRobAI

git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
git -C mujoco_menagerie sparse-checkout set unitree_go2
```

If the model is already present at `mujoco_menagerie/unitree_go2/scene.xml`, skip the Menagerie download. Record its revision with `git -C mujoco_menagerie rev-parse HEAD` when comparing experiments.

### 2. Prepare an isolated Python environment

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
python stand.py test
```

The original experiment used Python 3.12, MuJoCo 3.10.0, NumPy 2.4.1 and PyTorch 2.9.1. A graphical session is required for the live viewer. Add `--headless` to training or evaluation commands to run without it.

### 3. Train and check standing

```bash
python -u stand.py train --steps 5120
python -u stand.py watch --episodes 10
python walk.py test
```

The first command creates `stand_runs/latest.pt`. The last command loads it and checks that the dog can rise before walking begins. If standing is unreliable, continue with `python -u stand.py resume --steps 2560` and retest.

### 4. Train and evaluate walking

```bash
python -u walk.py train --steps 1920
python -u walk.py watch --episodes 10
```

The walking trainer saves `walk_runs/latest.pt` after every complete PPO batch. For additional practice, run `python -u walk.py resume --steps 1024`. Resume restores the walking policy, its optimizer and the frozen standing actor stored in that checkpoint.

The commands above are a suggested reproduction run. The reported laptop checkpoint may differ because the original standing weights, complete training history and exact Menagerie revision are not included.

## Live controls

| Control or label | Meaning |
| --- | --- |
| P | Pause or continue |
| F | Switch between live and accelerated playback |
| Q | Quit and retain the last fully saved batch |
| TRAIN | Collect exploratory actions for the next PPO update |
| CHECK | Evaluate without learning. The training counter stays fixed. |
| RISE / MOVE | Stand up, then begin the measured walk |

Use `train` to initialize a fresh policy for the selected phase. Use `resume` to continue an existing run. Stopping before the first update leaves no new checkpoint. Only load checkpoints from sources you trust.

## Repository contents

| Path | Purpose |
| --- | --- |
| [stand.py](stand.py) | Standing environment, balance policy, PPO update and live viewer |
| [walk.py](walk.py) | Walking policy, gait controller, transfer from standing and evaluation |
| [requirements.txt](requirements.txt) | Python package versions |
| [phase2-watch.csv](results/phase2-watch.csv) | Ten reported walking evaluations |
| [media/](media/) | TerraWalkDogRobAI screenshots, GIFs and demo videos |
| `stand_runs/` and `walk_runs/` | Locally generated weights and logs, excluded from Git |
| `mujoco_menagerie/` | Separately downloaded Go2 assets, excluded from Git |

## Next experiment

For Phase 3, I plan to start with a short sequence of commands such as forward, stop, turn left and return. I will measure heading error, displacement after a stop, command-tracking error and falls. I also want to repeat the same tests across several training seeds before drawing broader conclusions.

## Credits and licensing

- Unitree RL Gym inspired the choice of robot and the locomotion research direction. Its BSD 3-Clause license covers that upstream project.
- Google DeepMind MuJoCo provides the simulation engine and viewer.
- MuJoCo Menagerie provides the Go2 model derived from Unitree's robot description. The Go2 model license accompanies the separately downloaded assets.
- Schulman et al., Proximal Policy Optimization Algorithms, 2017, describes the learning algorithm.

TerraWalk AI is an independent simulation project. This repository contains the two training scripts and their documentation. The upstream repositories, robot meshes, local environments and trained weights are excluded. The upstream licenses apply to their respective materials.

**Development disclosure.** I chose the research goals, configured my laptop, ran the experiments and recorded the evaluation results.
