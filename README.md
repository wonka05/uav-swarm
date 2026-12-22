<div align="center">

# UAV Swarm Surveillance

**A swarm of drones that learns to search a forest together, then flies complete missions on its own.**

</div>

---

## Overview

### The challenge

When a forest has to be searched from the air, for a wildfire starting, an intruder, or a person who
is lost, every minute counts. Drones are the obvious tool, but they are hard to use well: a battery
lasts only a short flight, trees are easy to hit, and several drones flown by hand get in each other's
way, search the same ground twice and leave gaps. Doing it properly takes one pilot per drone and
someone to coordinate them all.

### The objective

Build a swarm that needs none of that. Five drones should split up a forest they have never seen,
cover all of it, find what is in it, and get home before their batteries run out, without ever
colliding. Once the forest is covered they should keep patrolling it, notice fires and intruders as
they appear, and send someone to deal with each one.

### The solution

- **A shared brain, learned rather than programmed.** One neural network flies all five drones. It is
  trained with multi-agent reinforcement learning (**MADDPG**) in a forest simulation built for this
  project, and learns by trial and error to spread out, explore and cooperate, using only what each
  drone can see around itself.
- **A mission controller around it.** Learning is good at exploring, but a real mission needs rules
  too. The controller staggers take-offs, brings drones home before their batteries run low,
  recharges them or swaps in spare batteries, sends drones that stop finding new ground to the most
  promising unexplored area, and assigns drones to fires and intruders.
- **A safety layer that has the last word.** Every move is checked against trees, the map edge and
  the other drones before it is flown, and anything unsafe is replaced with the nearest safe move.
- **Tools to prove it.** An evaluation suite scores every version on the same 100 forests, and every
  mission can be replayed in a 2D dashboard or in 3D in the browser.

### The impact

On 100 forests it never saw in training, the swarm covers **every single map completely** and finds
**99 % of the targets**, with **no collisions, no near misses and no drones lost**. The learned policy
on its own covers 81 %, and the mission layer closes the gap. On long patrols the swarm detects
**92 % of the fires and intruders** that appear, on average within **46 steps**.

---

## System architecture

<p align="center">
  <img src="docs/architecture.svg" alt="System architecture: simulation, learning, mission layer and tools" width="100%">
</p>

**Every step, in flight:**

1. Each drone sends what it can see to the **shared actor**, the trained policy.
2. The actor proposes a move for every drone.
3. The **mission controller** keeps each move or replaces it: heading home on low battery, steering a
   stalled drone to unexplored ground, or sending a drone to a fire.
4. The **safety check** swaps any unsafe move for the nearest safe one, and the drones fly.

**During training only**, every step's experience goes into a replay buffer. Five critics, which see
the whole swarm, learn from it how good each joint move was, and that feedback improves the shared
actor. This is MADDPG's *centralised training, decentralised execution*: the critics are only needed
to learn, and in flight every drone relies on its own view.

---

## Demo

<p align="center">
  <img src="docs/demo.gif" alt="A full mission in the replay dashboard" width="100%">
</p>

A complete mission on a forest the swarm has never seen, from first take-off to full coverage:

- **Coloured lines** are the routes the planner has given each drone; the shaded circles are what
  each drone's sensor can see.
- **Badges** above the drones show who is flying them: **AI** for the trained policy, **PL** for the
  planner, **RTH** for returning home.
- **On the right**, the coverage ring fills up as new ground is sensed, targets tick off as they are
  found, and the event log narrates launches, detections and milestones.

<p align="center">
  <img src="docs/replay-3d.jpg" alt="The same mission in the 3D browser replay" width="100%">
</p>

The same mission in the **3D browser replay**, built with three.js: orbit the forest, follow a single
drone, or scrub through the timeline.

---

## Results

A swarm controller has no single "accuracy" the way a classifier does. It is judged on how much of the
forest the drones **cover**, how many targets they **find**, and whether they do it **safely**. Every
number below comes from **100 random forests never seen in training**, the same 100 for every version.

| | Trained policy alone | Full system |
|---|:---:|:---:|
| Forest covered | 81 % | **100 %** |
| Targets found | 82 % | **99 %** |
| Maps fully covered | – | **100 / 100** |
| Steps to cover the whole forest | – | **222** on average |
| Collisions, near misses, drones lost | – | **0** |

### What each layer adds

<!-- ABLATION -->

### Patrol mode

1,500-step patrols on 20 forests, with fires and intruders appearing at random, hidden until a drone
flies close enough to see them:

| | With spare batteries | Without |
|---|:---:|:---:|
| Fires and intruders detected | **92 %** | 90 % |
| Time from appearing to detected | **46 steps** | 52 steps |
| Forest seen in the last 100 steps | **70 %** | 63 % |
| Steps flown over a known fire, drones lost | **0** | **0** |

Every result is deterministic: the same command reproduces the same numbers. Per-map data is in
[`evaluation/results/`](evaluation/results/), and `python -m evaluation.build_report` turns it into an
interactive results page.

---

## How the drones learn

**The world.** Each episode generates a new 50 × 50 forest: eight clusters of trees, a base station in
one corner and ten targets to find, three of which wander around. Five drones start at the base. A
drone's sensor sees five cells around it, its radio reaches ten, and a full battery lasts about 400
moves.

**What each drone knows.** Only its own surroundings: the terrain around it, its position, speed and
battery, the drones within radio range, and the direction to each target. It also knows which drone it
is and which part of the forest is its home region. Without that, five drones sharing one brain and
starting from the same spot would make exactly the same moves.

**What it is rewarded for.**

| When a drone... | Reward |
|---|:---:|
| senses ground nobody has seen yet | **+** |
| finds a target for the first time | **+** |
| hits a tree | **−** |
| makes a move that reveals nothing new | **−** |
| hugs the edge of the map | **−** |
| uses a step of battery | small **−** |

When several drones see the same new ground at once they share the credit, and each drone's reward is
partly blended with its neighbours'. Helping the team pays, so drones learn to spread out instead of
crowding each other.

**Training.** The swarm flew 1,500 practice missions, about eight hours on an ordinary CPU. Exploration
noise starts high so the drones try new things and fades as they improve, and every ten missions the
policy is tested with the noise switched off. The version kept is the one that covered the most ground
in those tests.

---

## Inside the mission controller

The controller decides, every step and for every drone, whether the trained policy flies it or a rule
takes over. Each layer fixes one thing learning alone does not handle:

| Layer | What it does |
|---|---|
| **Staggered launch** | Drones take off one after another, so their batteries never all run low at the same time |
| **Return home** | A drone turns back while its battery still covers the trip with a safety margin, and lands on its own pad |
| **Recharge or swap** | It recharges on the pad, or on patrol swaps in a charged spare battery in a few steps |
| **Coverage planner** | A drone that finds nothing new for a few steps is sent to the spot that reveals the most unseen ground for the distance flown, and handed back to the policy once it reaches open territory |
| **Safety layer** | Every move is checked against trees, the map edge and the other drones |
| **Patrol** | No finish line: the swarm keeps revisiting the ground it has not seen for longest |
| **Incident response** | The nearest drone with enough battery confirms each fire or intruder and keeps watch |
| **Fail-safes** | A drone that stops getting closer to home gets right of way, then another landing pad, and as a last resort lands safely where it is |

Over a mission, each drone moves through these states:

```mermaid
stateDiagram-v2
    [*] --> Docked
    Docked --> Exploring: launch
    Exploring --> Returning: battery covers only the trip home
    Exploring --> Tracking: sent to a fire or intruder
    Tracking --> Exploring: watched long enough
    Tracking --> Returning: battery low
    Returning --> Docked: lands, recharges or swaps battery
    Returning --> Landed: cut off from home, lands safely
```

---

## Patrol mode: fires and intruders

Covering the forest once is only half the job. In patrol mode there is no finish line, and the forest
does not stay still:

- **Fires** start at random and spread. **Intruders** walk through the forest and change direction at
  trees. Neither is known to the swarm until a drone's sensor actually sees it.
- **The responder is chosen on purpose.** It is the free drone that can reach the incident soonest and
  has battery for the whole job: fly there, watch, and still get home. If it has to leave early,
  another drone takes over the watch.
- **Fires are watched from a safe distance**, from the upwind side away from the smoke. The burning
  ground and a margin around it become a no-fly zone for every drone, and any drone caught inside is
  steered straight out.
- **Intruders are followed** at a steady distance, and no other drone comes closer than the normal
  spacing.
- **Spare batteries** at the base keep the swarm in the air: a drone that lands swaps batteries in a
  few steps instead of waiting to recharge.

---

## Engineering highlights

Some of the more interesting problems the project had to solve:

| Problem | Solution |
|---|---|
| Five drones sharing one network, starting from the same spot, would make identical moves | Each drone also observes its own identity and home region, so the shared policy can tell them apart |
| The last few percent of the forest hides in pockets enclosed by trees | The planner targets spots from which a drone's sensor can see into those pockets, instead of trying to enter them |
| Drones launched together all run low on battery together | Staggered take-offs spread the return trips out, so some drones are always in the air |
| A drone could slip diagonally between two trees whose corners touch | Routes and moves never cut corners: both cells beside a diagonal step must be clear |
| Real drones only know their position roughly | The controller decides from measured positions, keeps its own estimate of what has been covered, and confirms a low battery twice before turning home |
| A drone on its way home can be blocked by others or by a spreading fire | Escalating fail-safes: right of way, then another pad, then a safe emergency landing |
| Proving that a change really helped | Every version is evaluated on the same 100 forests, and results are fully reproducible |

---

## Tech stack

| Area | Tools |
|---|---|
| Reinforcement learning | PyTorch, MADDPG (actor-critic) |
| Simulation | Gymnasium API, NumPy, SciPy |
| Planning | Dijkstra shortest paths, Voronoi partitioning |
| Visualisation | pygame dashboard, three.js 3D replay, matplotlib |
| Experiment tracking | TensorBoard, pandas |
| Testing | pytest |

---

## Getting started

**Requirements:** Python 3.10.

```bash
git clone https://github.com/wonka05/uav-swarm.git
cd uav-swarm
python -m venv venv
venv\Scripts\activate              # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
```

**Watch a mission.** The trained model is included, so nothing needs training first:

```bash
python visualization/record_episode.py --seed 42 --mission --safety --smart-planner --coverage-target 1.0 --output visualization/mission.npz
python visualization/pygame_dashboard.py --input visualization/mission.npz
```

In the dashboard, Space plays and pauses, the arrow keys step through the mission, and Esc quits.
Change `--seed` to fly a different forest.

**Everything else:**

```bash
# patrol with fires and intruders
python visualization/record_episode.py --seed 42 --patrol --output visualization/patrol.npz
python visualization/pygame_dashboard.py --input visualization/patrol.npz

# 3D replay: export recordings, then open visualization/web3d/index.html
python visualization/export_web.py

# reproduce the results
python -m evaluation.evaluate                                         # trained policy alone
python -m evaluation.evaluate_mission                                 # every layer, one by one
python -m evaluation.evaluate_mission --arms 6 --coverage-target 1.0  # full system, full coverage
python -m evaluation.build_report                                     # interactive results page

# run the tests
python -m pytest tests

# train from scratch (about 8 hours on a CPU)
python main.py --mode train
```

> [!WARNING]
> Training writes to `checkpoints/final1500/` and replaces the included model. Point
> `checkpoint_dir` in [`configs/default.yaml`](configs/default.yaml) somewhere else first.

<details>
<summary><b>Dashboard controls</b></summary>
<br>

| Key | Action |
|---|---|
| Space | Play / pause |
| ← → | Step one frame (hold Shift for 10) |
| ↑ ↓ | Replay speed |
| R · End | Restart · jump to the end |
| C G F V T | Coverage · time since seen · sensor footprints · Voronoi regions · trails |
| P L S B E | Planned routes · radio links · safety layer · who-is-flying badges · fires and intruders |
| F12 | Save a screenshot |
| Esc | Quit |

</details>

<details>
<summary><b>Project structure</b></summary>
<br>

```text
agents/              MADDPG: shared actor, critics, replay buffer, exploration noise
env/                 forest simulation: map, drones, rewards
training/            training loop
planning/
├── mission/         mission controller: coverage planner, return home, incidents
├── routing.py       shortest obstacle-free paths
├── safety.py        safety check on every move
└── surveillance.py  fires and intruders on patrol
evaluation/          evaluation scripts, report builder, saved results
visualization/
├── dashboard/       pygame replay
├── web3d/           3D browser replay
└── record_episode.py
configs/             all settings
checkpoints/         the trained model
tests/               automated tests
docs/                images for this README
```

</details>

---

## Limitations and next steps

- **Simulation only.** The world is flat, sensors see through trees and fires never burn out.
  Realistic terrain and sensing would come before trials on real drones.
- **Known targets.** The policy is told where every target is, which a real drone would not know.
- **Planner-heavy missions.** The policy was trained without the mission rules, so the controller
  steers most moves in a full mission. Training with the controller in the loop is the next step.
- **Operator interface.** A live control screen for people to monitor and command the swarm is planned.

## References

- R. Lowe, Y. Wu, A. Tamar, J. Harb, P. Abbeel, I. Mordatch. *Multi-Agent Actor-Critic for Mixed
  Cooperative-Competitive Environments.* NeurIPS 2017. [arXiv:1706.02275](https://arxiv.org/abs/1706.02275)
