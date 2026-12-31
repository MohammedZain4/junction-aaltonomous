# FastSort: a dual-arm sorting policy for a humanoid robot (Junction 2026)

My solo entry to the **Aaltonomous Humanoid** challenge at Junction 2026, Europe's largest hackathon, where I competed
against teams of up to four. The task: make a Unitree G1 humanoid sort cubes, cylinders and triangular prisms into three
bins within 120 seconds, fully autonomously and through the organisers' safety filter.

[![FastSort: a full trial in Isaac Sim at 8× speed](https://img.youtube.com/vi/u5ragQBpwwg/hqdefault.jpg)](https://youtu.be/u5ragQBpwwg)

*A full trial in Isaac Sim at 8× speed (click to watch).*

## What I built

FastSort ships as one CPU-only Docker policy server, with no training and no GPU.

- **Both arms at once.** Before any move is committed, both arms' full future paths are checked against each other,
  giving about twice the throughput of a one-arm sorter.
- **Shape-aware grasping.** Each object's shape comes from the depth camera's view of its top face, as probabilities
  combined over several looks: 93% correct on fresh randomised scenes (57 of 61).
- **Free-form instructions** in English, Finnish, Swedish and German, tested on all 288 official templates plus 50+
  unseen paraphrases.
- **Self-calibration** against the known bin walls, which cut position error by 40%.
- **Built for the real robot.** From the organisers' real-robot depth recordings, I found the G1 leans about 14°
  towards the table. Correcting for it took the grasps that would have pushed the hand into the table from 10 of 13
  to none.
- **Grip checks** after every lift, using the finger joints and the wrist and head cameras, so a missed pick is
  retried at once.

## Results

Measured in Isaac Sim with the organisers' evaluator and randomisation on, over three trials each: 10 of 12 objects
sorted by the fixed rule, 9 of 13 by spoken-style instructions, and 0 safety-filter clips. Nothing was run on the
physical robot. The organisers singled out the dual-arm approach for its creativity.

## What's mine

My code is in [`aaltonomous/fastsort/`](aaltonomous/fastsort/README.md): about 3,500 lines of Python, with unit tests
and benchmarks. Its README explains the design in detail. Apart from small changes to the sim and cloud scripts, the
rest of this repo is the organisers' starter kit from DigiTwin, Aalto University: the simulator task, the robot
interface and safety filter, and a classical baseline whose kinematics and planner FastSort builds on.

**Tech:** Python, NumPy, OpenCV, inverse kinematics (Pinocchio), RGB-D perception, Docker, Isaac Sim

## Run it

```bash
docker run --rm -p 8000:8000 ghcr.io/mohammedzain4/fastsort:v8   # policy server on :8000, CPU only
aalto eval --policy ws://localhost:8000 --task sort_language       # in the organisers' sim container
```

<details>
<summary>Submitted image and evaluation output (for the hackathon judges)</summary>

- **Docker image:** `ghcr.io/mohammedzain4/fastsort:v8` (public)
- **Image digest:** `sha256:c41f65a5d25e3179865f6397ecb18e41fcadee6010c5e555225bdaf061a731e7`
- **Run:** `docker run --rm -p 8000:8000 ghcr.io/mohammedzain4/fastsort:v8` (CPU only), then evaluate against `ws://localhost:8000`
- **aalto eval output** (this image, sort_fixed):

```
  task / variant             sort_fixed / train
  trials                     1
  score mean ± std           +3.00 ± 0.00  (100 % of max)
  objects correct            3/3 (100 %)
  episodes all correct       1/1
  outcomes                   {'correct': 3}
  end reasons                {'done': 1}
  safety clips total / max   0 / 0
  min tick / command rate    30.0 / 29.97 Hz (sim clock)
  min policy real-time rate  63.0 Hz
  sim real-time factor       mean 0.135  min 0.135
  SIM GATE                   PASS
```

Full validation (new code, Isaac Sim, randomisation on): fixed rule 10/12 objects, instructions 9/13, 0 safety clips.

</details>

---

## Organisers' starter-kit documentation

Starter code for the **Aaltonomous Humanoid** challenge: make Väiski, a Unitree G1 with two Dex3 hands, sort
coloured objects into bins fully autonomously. Develop in sim, hand in a Docker policy server, the best teams run on
the real robot in the finals.

| Start here | |
|---|---|
| [Challenge brief](aaltonomous/docs/participants/README.md) | Task, rungs, timeline, what to read next |
| [Quickstart](QUICKSTART.md) | Fresh cloud GPU instance → baseline running in sim (~15 min) |
| [Rules and scoring](aaltonomous/docs/participants/RULES_AND_SCORING.md) | Success rule, points, finalist selection |
| [Interface](aaltonomous/docs/participants/INTERFACE.md) | Observations, actions, joint order, limits, cameras |
| [Submission](aaltonomous/docs/participants/SUBMISSION.md) | Docker policy-server contract (websocket + msgpack, port 8000) |
| [Starter paths](aaltonomous/docs/participants/STARTER_PATHS.md) | Classical, VLM, IL/VLA, RL, real2sim |
| [FAQ](aaltonomous/docs/participants/FAQ.md) | |

## Layout

| Path | What |
|---|---|
| `aaltonomous/interface/` | `AaltoEnv`, joint spec, the safety filter every action goes through |
| `aaltonomous/deploy/`, `aaltonomous/docker/` | Policy-server template and submission Dockerfiles |
| `aaltonomous/sim/` | Isaac Lab task `Aalto-Sort-G129-Dex3-Joint`, evaluator, oracle, training DR config |
| `aaltonomous/scene/` | Scene geometry (`scene.yaml`), success checker, printable assets |
| `aaltonomous/baselines/classical/` | Classical perception + IK baseline |
| `aaltonomous/data/` | Real-demo recorder and LeRobot / GR00T converters |
| `aaltonomous/cloud/` | Instance setup, `aalto` CLI, sim image Dockerfile |

Unit tests (no GPU needed): `python -m unittest aaltonomous/interface/test_safety.py aaltonomous/interface/test_env.py
aaltonomous/scene/test_scene.py`.

Upstream dependencies (`unitree_sim_isaaclab`, `xr_teleoperate` for the G1 URDF, Isaac Lab) are cloned into
`third_party/` by `aaltonomous/cloud/setup_instance.sh`; the sim Docker image already contains them.

Organisers: DigiTwin, Aalto University. This repo is synced from our internal repo; please open issues or ask in the
challenge channel rather than sending PRs during the event.
