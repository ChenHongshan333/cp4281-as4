# Neural Rigid-Body Simulator

**Course assignment · 100 points**

## Overview

A physics engine such as Box2D moves rigid bodies forward in time with hand-written algorithms: at every step it
detects which objects touch and solves for the forces that stop them from overlapping and keep their joints together.
In this assignment you will train a neural network to do the same job. Given how a few objects have moved over the
last few frames, your network predicts where they will be in the next frame. Feeding each prediction back in as input
and repeating this hundreds of times produces a full simulation, called a *rollout*.

Learned simulators are an active research area. They run fast on GPUs, they are differentiable, and the same approach
carries over to systems for which nobody has written a simulator. Even in 2-D, building one makes you work through
the problems that make this hard:
- how to represent objects of different shapes;
- how to let objects interact only when they touch;
- how to keep jointed objects together;
- how to stop small errors from piling up over hundreds of steps.

The assignment has two parts.

1. **Data generation (40 points).** Use Box2D to simulate 100,000 short scenes: circles, boxes and triangles
   falling, stacking, colliding, swinging on hinges and sliding down ramps. This is your training data.
2. **Learned simulator (60 points).** Design your own neural network that takes the last *N* frames of a scene and
   predicts the next frame. Train it on your data and submit it. We test it on an internal set of scenes generated
   with the same settings.

How the 100 points are split is described in *Grading* at the end. The due date and where to submit are on the
course page.

## The idea: rigid bodies as particles

Circles, boxes and triangles are described by different numbers: a radius, two side lengths, three corners. That
makes them awkward inputs for a single network. So we represent every object the same way, as a set of
**particles** spread over its outline and interior. Each particle carries its share of the object's mass and the ID
of the object it belongs to.

With particles, each part of the physics becomes a relationship between particles:

- **Rigidity:** particles with the same object ID belong to one rigid body and move together.
- **Contact:** two objects touch where particles of different objects come close to each other.
- **Attachments:** a hinge joins one particle of an object to one particle of another object; a pin fixes one
  particle to a point in the world.

The network takes the particles as its inputs. It lets them exchange
information along these three relationships and predicts how each particle moves in the next frame. The objects are
rigid, so each object's predicted particle positions are then fitted with a single rotation and translation. That
gives the object's new position and angle, and keeps it exactly rigid.

```
poses at frames t-K..t → particles → neural network → particle motion → rigid fit per object → poses at frame t+1
```

This is why the dataset defines exactly how objects are turned into particles (section 1.4), and why your model's
accuracy is measured on particle positions (section 2.3).

## Conventions

- **Units and gravity:** SI units throughout (metres, seconds, kilograms, radians). The world is 2-D with *y*
  pointing up, and gravity is (0, −10) m/s².
- **Pose:** a body's pose is (*x*, *y*, *θ*), the position of its centre of mass and its angle. Angles are unwrapped
  over time: they change continuously and are never wrapped into (−π, π].
- **Body coordinates:** every shape is defined with its centroid at the origin, so the body's position is its centre
  of mass.
- **Episode:** an episode is 300 frames recorded at 60 Hz. Frame 0 is the initial state and frame 299 is at 4.98 s.
- **Density:** density is per unit area (kg/m²), so a body's mass is its density times its area.

---

## Part 1 · Data generation (40 points)

A learned simulator only knows the physics it has seen. If the training data never shows a stack toppling, or a
light box being hit by a heavy one, the network cannot predict it. In Part 1 you produce a dataset that covers the
situations your network will be tested on, simulated accurately and stored in a fixed format.

### What you will produce

You will produce 100,000 **episodes**: 90,000 for training, 5,000 for validation and 5,000 for testing. Each episode
is a 5-second simulation. It contains a scene of 1–4 objects, plus the ground, the walls and sometimes a ramp, with
the objects possibly connected by hinges and pins. It also records every moving object's position and angle in all
300 frames.

**Files.** Episodes are stored 1,000 per file in NumPy's `.npz` format, as `<root>/<split>/shard_00000.npz`,
`shard_00001.npz` and so on. A `<root>/meta.json` file lists the settings you used.

**Reproducibility.** Every episode must be reproducible. It is generated from a random-number generator seeded with
(seed, split, episode index, attempt), and the index and attempt are stored with it.

The code below is the format specification:
- **`Episode`** lists what one episode contains.
- **`read_shard`** reads one file. Inside a file, the arrays of all its episodes are concatenated: all bodies one
  after another, then all hinges, and so on. The `ep_*` offset arrays record which rows belong to which episode.

Your files must be readable by this code. The internal test set in Part 2 uses the same format. Save this code
together with the PyTorch dataset in section 1.7 as one Python file, for example `rigid_data.py`.

```python
from dataclasses import dataclass

import numpy as np

SCENE_TYPES = ("drop", "stack", "chain", "articulated", "pinned", "ramp", "collide")   # section 1.3
CIRCLE, BOX, TRIANGLE = 0, 1, 2
QA_KEYS = ("max_hinge_gap", "max_pin_drift", "max_penetration", "max_speed", "rest_frac")  # section 1.6


@dataclass
class Episode:
    scene_type: str          # one of SCENE_TYPES
    seed: tuple              # (episode index, attempt): regenerates this episode exactly

    # Bodies: the static ground, walls and optional ramp, plus the 1-4 dynamic objects. B bodies in total.
    kind: np.ndarray         # (B,) CIRCLE, BOX or TRIANGLE
    static: np.ndarray       # (B,) True for the ground, walls and ramp
    radius: np.ndarray       # (B,) circle radius; 0 for boxes and triangles
    verts: list              # B arrays of shape (n, 2): corners in body coordinates, counter-clockwise
                             # (4 for a box, 3 for a triangle, none for a circle)
    pose0: np.ndarray        # (B, 3) x, y, angle at frame 0
    vel0: np.ndarray         # (B, 3) x velocity, y velocity, angular velocity at frame 0
    density: np.ndarray      # (B,) kg/m^2
    friction: np.ndarray     # (B,)
    restitution: np.ndarray  # (B,) bounciness
    mass: np.ndarray         # (B,) as computed by Box2D; 0 for static bodies
    inertia: np.ndarray      # (B,) moment of inertia about the centre of mass; 0 for static bodies

    # Hinges: H pairs of particles on two different objects
    hinge_body: np.ndarray      # (H, 2) the two bodies, as indices into this episode's bodies
    hinge_particle: np.ndarray  # (H, 2) the hinged particle of each body (section 1.4)
    hinge_local: np.ndarray     # (H, 2, 2) the hinge point in each body's coordinates

    # Pins: P particles fixed to a point in the world
    pin_body: np.ndarray        # (P,) the pinned body
    pin_particle: np.ndarray    # (P,) the pinned particle (section 1.4)
    pin_local: np.ndarray       # (P, 2) the pin point in body coordinates
    pin_world: np.ndarray       # (P, 2) the pin point in the world

    # The motion: what the network learns to predict
    dynamic: np.ndarray      # (D,) indices of the dynamic bodies, in body order
    traj: np.ndarray         # (D, 300, 3) x, y, angle of each dynamic body in every frame
    qa: dict                 # quality values, one per QA_KEYS entry (section 1.6)


def read_shard(path):
    """Read one .npz file and return its episodes as a list of Episode.

    The file holds these arrays, where E, B, H, P and D count the episodes, bodies, hinges, pins and dynamic
    bodies in the whole file:
        ep_template [E] int8 (index into SCENE_TYPES), ep_seed [E, 2] int64
        ep_body, ep_hinge, ep_pin, ep_dyn [E+1] int32    offsets: episode e owns bodies ep_body[e] to ep_body[e+1]-1, ...
        body_kind [B] int8, body_static [B] bool, body_radius [B] float32
        body_nverts [B] int8, body_verts [B, 4, 2] float32    unused corner rows are zero
        body_pose0, body_vel0 [B, 3] float32
        body_density, body_friction, body_restitution, body_mass, body_inertia [B] float32
        hinge_body, hinge_particle [H, 2] int32, hinge_local [H, 2, 2] float32
        pin_body, pin_particle [P] int32, pin_local, pin_world [P, 2] float32
        traj [D, 300, 3] float32
        qa_<key> [E] float32 for every key in QA_KEYS
    """
    with np.load(path) as f:
        z = dict(f)
    episodes = []
    for e in range(len(z["ep_template"])):
        b = slice(z["ep_body"][e], z["ep_body"][e + 1])     # this episode's bodies
        h = slice(z["ep_hinge"][e], z["ep_hinge"][e + 1])   # its hinges
        p = slice(z["ep_pin"][e], z["ep_pin"][e + 1])       # its pins
        d = slice(z["ep_dyn"][e], z["ep_dyn"][e + 1])       # its trajectories
        static = z["body_static"][b]
        episodes.append(Episode(
            scene_type=SCENE_TYPES[z["ep_template"][e]],
            seed=tuple(int(x) for x in z["ep_seed"][e]),
            kind=z["body_kind"][b], static=static, radius=z["body_radius"][b],
            verts=[v[:n] for v, n in zip(z["body_verts"][b], z["body_nverts"][b])],
            pose0=z["body_pose0"][b], vel0=z["body_vel0"][b],
            density=z["body_density"][b], friction=z["body_friction"][b],
            restitution=z["body_restitution"][b], mass=z["body_mass"][b], inertia=z["body_inertia"][b],
            hinge_body=z["hinge_body"][h], hinge_particle=z["hinge_particle"][h], hinge_local=z["hinge_local"][h],
            pin_body=z["pin_body"][p], pin_particle=z["pin_particle"][p],
            pin_local=z["pin_local"][p], pin_world=z["pin_world"][p],
            dynamic=np.flatnonzero(~static), traj=z["traj"][d],
            qa={k: float(z[f"qa_{k}"][e]) for k in QA_KEYS},
        ))
    return episodes
```

### 1.1 The physical system

Each episode simulates a small 2-D world inside a closed box. It has three ingredients.

- **Objects.** One to four rigid objects, each a circle, a box (rectangle) or a triangle of any shape. Each object
  has a size, a density, a friction coefficient and a bounciness (restitution). Objects fall under gravity, collide
  with each other and with the arena, slide, roll and come to rest. They never bend or break.
- **Constraints.** Contact is the most common constraint: objects push each other apart instead of passing through
  each other. Objects can also be attached:
  - A **hinge** joins a point on one object to a point on another object. The two stay together but rotate freely
    about that point, like the links of a chain.
  - A **pin** fixes a point on an object to the world. The object can then only rotate about that point, like a
    pendulum or a seesaw.

  Hinges and pins are always placed at particles (section 1.4).
- **Arena.** A flat ground and two walls 8 m apart keep everything in view. Some scenes add a fixed ramp. These static
  bodies never move.

The arena is not a recommendation; it is fixed for everyone. Together with gravity and the 60 Hz frame rate, it sets
the scale of the world, and the rollout error in Part 2 is measured against its width (section 2.3).

| | |
|---|---|
| Ground | A static box 12 m wide and 1 m tall with its top face at *y* = 0 (centre at (0, −0.5)). |
| Walls | Two static boxes 1 m wide and 8 m tall with their inner faces at *x* = ±4 m (centres at (±4.5, 3.5)). |
| Surface | Ground, walls and any ramp share one friction value per episode, uniform 0.3–1.0, with restitution 0. |
| Ramp | Ramp scenes add a static triangle standing on the ground (1.3). |

### 1.2 Recommended settings

These are the settings used to generate the internal test set in Part 2. Data that follows them trains a model that
does well on that test set. Your report (section 1.8) explains how you sampled each of them.

**Objects**

| | |
|---|---|
| Kinds | Circle, box (rectangle) and triangle. Every object is rigid and convex, with one shape. |
| Circle | Radius 0.1–0.5 m, drawn log-uniformly. |
| Box | Half-width 0.1–0.5 m on each axis, each drawn log-uniformly. The long side is at most 4× the short side. |
| Triangle | Three corners on a circle of radius 0.18–0.6 m (log-uniform) at uniformly random angles. Every interior angle is at least 20°. Corners are counter-clockwise, with the centroid at the origin. |
| Minimum size | Every object is at least 0.2 m thick in its thinnest direction (circle: diameter; box: short side; triangle: smallest height) and has an area of at least π·0.1² ≈ 0.0314 m². Redraw shapes that fail. |
| Kind mix | Each new object is a circle, box or triangle with equal probability, unless its scene type says otherwise (1.3). |
| Density | 0.5–4 kg/m², log-uniform. |
| Friction | 0.1–1.0, uniform. |
| Restitution | 0 with probability 0.3, otherwise uniform 0–0.6. |
| Mass ratio | In each scene, the heaviest object is at most 50× the lightest. If a draw breaks this, multiply the lightest object's density by 1.5 until it holds; once the lightest is at 4 kg/m², divide the heaviest object's density by 1.5 instead. Stay within 0.5–4 kg/m². |
| Count | 1–4 dynamic objects per scene. |

**Attachments**

| | |
|---|---|
| Hinge | Joins one boundary particle of an object to one boundary particle of another object. At frame 0 the two particles are at the same point. It is simulated as a revolute joint that rotates freely (no limits, motor or spring). |
| No overlap | Place the second object so that it touches the first at the hinge point without overlapping it (tolerance 0.1 mm). Discard placements that overlap. |
| Contact | Hinged objects still collide with each other (Box2D `collideConnected = true`). |
| Pin | Fixes one particle of an object (boundary or interior) to its position at frame 0. It is a revolute joint to a static anchor body that has no shape, so the pinned object still collides with the ground and walls. |
| Structure | Hinges form a tree, never a closed loop. A scene has at most one pin. Hinges and pins attach only to dynamic objects. |
| Clearance | At frame 0, objects that are not hinged together do not overlap. Stacked objects start 5 mm above the one below; every other placement keeps at least 2 cm of clearance. |

### 1.3 Scene types

If you drop random objects into a box, most of them simply end up lying on the ground. A dataset built only that way
teaches the network little about stacks, joints or hard impacts, yet those are where learned simulators usually fail.
So build every episode from one of the seven scene types below. Each type sets up a situation that exercises a
different part of the physics. Together they cover:
- free flight;
- objects resting on each other;
- impacts;
- friction on slopes;
- attached objects.

Pick the scene type at random for every episode, so that all seven are well represented in every split.

Each animation below plays one episode of that type in real time, with the whole arena in view. A white circle (○)
marks a hinge and a black triangle (▲) marks a pin.

| Scene | What happens, and why it is included |
|:---:|---|
| **drop**<br><img src="figures/scene_drop.gif" width="320" alt="drop scene"> | **What happens:** 1–4 objects start in the air at random positions (*x* within ±2.5 m, up to 3.5 m high), with random velocities (up to ±2 m/s on each axis) and spins (up to ±3 rad/s). They fall, bounce and settle.<br><br>**Why:** the basic case: flight under gravity, bouncing, and coming to rest on the ground. |
| **stack**<br><img src="figures/scene_stack.gif" width="320" alt="stack scene"> | **What happens:** 2–4 objects, mostly boxes tilted at most 0.1 rad, are stacked in a column. Each starts 5 mm above the one below, shifted sideways by up to 35% of the lower object's width. In half of the stacks with 3–4 objects, the last object is thrown at the stack (3–6 m/s) instead, as in this example.<br><br>**Why:** several objects resting on each other at once. A stack must stand still, or topple only when it really should. Learned models find this hard: their stacks tend to drift, jitter or sink. |
| **chain**<br><img src="figures/scene_chain.gif" width="320" alt="chain scene"> | **What happens:** 1–4 objects hang in a chain. The first is pinned to the world 2.5–4 m above the ground and each further object is hinged to the one before. The chain starts swinging about the pin at up to ±3 rad/s.<br><br>**Why:** hinges and a pin working together. The chain must stay connected while it swings and hits the ground or walls. |
| **articulated**<br><img src="figures/scene_articulated.gif" width="320" alt="articulated scene"> | **What happens:** 2–4 objects joined by hinges into a tree (each new object hinged to a random earlier one) are thrown as one body (up to ±2 m/s and ±2 rad/s) and land.<br><br>**Why:** attached objects in flight that hit the ground and each other, with no pin holding them. |
| **pinned**<br><img src="figures/scene_pinned.gif" width="320" alt="pinned scene"> | **What happens:** a lever is pinned to the world; 70% of the time it is a long box, 0.7–1.0 m long with aspect ratio 3–4. 1–3 objects drop onto it or are thrown at it (2–5 m/s).<br><br>**Why:** a seesaw. It tests rotation about a fixed point, and momentum passed from free objects to a pinned one. |
| **ramp**<br><img src="figures/scene_ramp.gif" width="320" alt="ramp scene"> | **What happens:** a fixed triangular ramp, 2–3.5 m long with a 10–40° slope, stands on the ground. 1–3 objects rest on the slope, with boxes aligned to it. Half of them start sliding down at up to 1.5 m/s.<br><br>**Why:** friction. Depending on the slope and the friction coefficients, an object stays put, slides or rolls. |
| **collide**<br><img src="figures/scene_collide.gif" width="320" alt="collide scene"> | **What happens:** either 2–4 objects are thrown at each other from both sides (2–6 m/s), as in this example, or one fast object (3–7 m/s) is thrown into 1–3 objects resting near the ground.<br><br>**Why:** fast impacts between moving objects, with large and sudden changes in velocity. |

### 1.4 Particles

Every dynamic object must be converted into particles (see *The idea* above). This conversion is part of the dataset:
- hinges and pins are stored as particle indices;
- your network works on particles;
- Part 2 measures errors on particles.

It must therefore follow the rules below exactly and always give the same particles for the same shape.

The particles have two jobs:
- **Boundary particles** describe the shape, which is what matters for contact.
- **Interior particles** describe how the mass is spread, which is what matters for rotation.

Together, their masses must reproduce the object's mass, centre of mass and moment of inertia. A set of particles
moving together then behaves exactly like the rigid body it stands for.

![A triangle and a circle converted to particles](figures/particles.png)

*Two objects converted to particles.*
- *The triangle is small enough for the full 5 cm interior grid.*
- *The circle (radius 0.45 m) would get 282 particles at 5 cm spacing. Its grid is therefore enlarged to 5.3 cm, which
  brings it to 250 particles, within the 256 limit.*
- *In both, boundary particles come first and corners are always included.*

| | |
|---|---|
| Boundary | Points along the outline, at most 5 cm apart, corners included. Split each polygon edge into ⌈length / 0.05⌉ equal segments. A circle gets max(8, ⌈2π*r* / 0.05⌉) evenly spaced points. |
| Interior | A square grid centred on the centre of mass with 5 cm spacing. Keep the points that are at least half a spacing inside the outline. If boundary and interior points together would exceed 256, enlarge the grid spacing just enough to fit. |
| Limit | At most 256 particles per object, which keeps large objects affordable for the network. |
| Masses | Positive particle masses that add up to the body's mass and reproduce its centre of mass and moment of inertia, to a relative error below 10⁻⁶. |
| Order | Boundary particles first, then interior particles, in a fixed order: the same shape always gives the same particles in the same order. Stored hinge and pin particle indices refer to this order. |

### 1.5 Simulation settings

Your network can only be as accurate as its training data, and every student's data must follow the same physics as
the internal test set. The settings below fix that physics.

Box2D's default settings are tuned for games, where speed matters more than accuracy. With them, two things happen
that are not real physics:
- **Deep overlap.** With one simulation step per frame, a fast object can sink centimetres into another one before
  the contact pushes back.
- **Sleeping.** Box2D freezes objects that move slowly ("puts them to sleep"), which stops them abruptly.

A network trained on such data would have to learn these glitches. So we take 8 smaller steps per frame, use stiffer
contacts and turn sleeping off.

The other settings serve the assignment:
- **Recording rate.** Frames are recorded at 60 Hz, which sets the time step your network predicts.
- **Creation order.** A fixed creation order lets anyone replay an episode exactly from its stored data.

| | |
|---|---|
| Engine | Box2D v3.1 through the Python package `pyb2d3`, version 0.11.1. |
| Frames | 300 per episode at 60 Hz (Δ*t* = 1/60 s). Frame 0 is the initial state. |
| Steps | 8 Box2D steps of 1/480 s between recorded frames, with 2 sub-steps each. |
| Contacts | Contact stiffness 120 Hz, damping ratio 10, push-out speed 3 m/s: `world.set_contact_tuning(120, 10, 3)`. |
| Sleeping | Off, for the world and for every body. |
| Joints | Revolute joints with Box2D's defaults. |
| Creation order | Bodies in stored order, each with its one shape; then the hinges in stored order; then one static anchor body at the origin and the pins in stored order. |
| Recorded | For every dynamic body and frame: *x* and *y* of the centre of mass and the angle, unwrapped over time. |

### 1.6 Quality checks

Even with these settings, Box2D occasionally produces a bad episode: a joint stretched apart in a violent impact,
objects pushed deep into each other, or an object launched out of the arena. Training on such episodes would teach
your network the glitches. So reject an episode, and draw a new scene from a new random state, if any of these happen
during its 300 frames:

| | |
|---|---|
| Hinge gap | Two hinged particles more than 2 cm apart. |
| Pin drift | A pinned particle more than 2 cm from its anchor point. |
| Penetration | Any two objects, static ones included, overlapping by more than 2 cm (checked every 4th frame). |
| Speed | Any object moving faster than 20 m/s. |
| Bounds | Any centre of mass outside *x* ∈ [−4.2, 4.2] m or *y* ∈ [−0.2, 12] m. |
| Invalid | Any value that is not a finite number. |

For each episode you keep, store these quality values:
- the largest hinge gap, pin drift, penetration and speed;
- the fraction of frames in which every object is at rest (speed below 0.02 m/s and spin below 0.05 rad/s).

Box2D's joints are slightly soft, so hinge gaps of a few millimetres during impacts are normal.

### 1.7 Loading the data in PyTorch

Everyone loads data with the same PyTorch dataset, below. Use it for training, validation and testing. The grader
uses it to load the internal test set in Part 2, so your model sees data in exactly the form it was trained on.

**History length.** How many past frames your model sees is your decision. One frame gives only positions. Two give
velocities. More frames show how the velocities are changing, but make the inputs larger and leave more room for
errors to build up in a rollout. `RigidBodyDataset` takes this number as `history`. Use the same value in Part 2 (2.1).

`RigidBodyDataset` serves one split in one of two modes:
- **`mode="window"`** (the default) is for training. Each item is a short window from one episode: the true poses of
  the `history` frames up to frame *t* (the input) and of the next `horizon` frames (the target). Every frame of
  every episode ends one window, so a shuffled `DataLoader` samples uniformly over episodes and frames.
- **`mode="episode"`** is for rollouts. Each item is a whole episode: the `history` frames before frame `start` are
  the input, and every frame from `start` to 299 is the target.

`collate` turns a list of items into a batch. Scenes have 1–4 objects, so it pads every scene to 4 objects and
returns a `mask` that marks the real ones. It also passes the `Episode` objects along, because your model needs their
shapes, masses, hinges and pins to build particles.

```python
from pathlib import Path

import torch

MAX_OBJECTS = 4   # dynamic objects per scene
FRAMES = 300      # frames per episode


class RigidBodyDataset(torch.utils.data.Dataset):
    """One split of a dataset (train, val or test), served as training windows or as whole episodes.

    history  how many past frames the model sees as input: frames t-history+1 .. t. You choose it (1 or more).
    horizon  how many future frames a window holds as the target (window mode).
    start    the first frame to predict in episode mode. It defaults to history: the rollout starts right after
             the first input frames.

    All files in <root>/<split>/ are read into memory when the dataset is created (about 1 GB for 90,000 episodes).

    mode="window"   Item i is a window: an episode e and a frame t. It holds the true poses of frames
                    t-history+1 .. t (the input) and t+1 .. t+horizon (the target). Every frame t from history-1
                    to 299-horizon of every episode is one window, so a shuffled DataLoader samples uniformly over
                    episodes and frames.
    mode="episode"  Item i is episode i: the `history` frames before `start` as the input, and frames start .. 299
                    as the target, for rollouts.
    """

    def __init__(self, root, split, history, mode="window", horizon=1, start=None):
        assert mode in ("window", "episode") and history >= 1
        paths = sorted(Path(root, split).glob("shard_*.npz"))
        if not paths:
            raise FileNotFoundError(f"no shard_*.npz files in {Path(root, split)}")
        self.episodes = [ep for path in paths for ep in read_shard(path)]
        self.mode, self.history, self.horizon = mode, history, horizon
        self.start = history if start is None else start
        assert history <= self.start < FRAMES
        self.windows_per_episode = FRAMES - history - horizon + 1

    def __len__(self):
        if self.mode == "episode":
            return len(self.episodes)
        return len(self.episodes) * self.windows_per_episode

    def __getitem__(self, i):
        if self.mode == "episode":
            e, t, end = i, self.start - 1, FRAMES
        else:
            e, k = divmod(i, self.windows_per_episode)
            t = k + self.history - 1
            end = t + self.horizon + 1
        ep = self.episodes[e]
        poses = torch.from_numpy(ep.traj[:, t - self.history + 1:end])   # (n objects, input + target frames, 3)
        return {"scene": ep, "episode": e, "t": t, "n_history": self.history, "poses": poses}


def collate(items):
    """Batch items from one RigidBodyDataset, padding every scene to MAX_OBJECTS dynamic objects.

    Returns a dict with (H = history; K = horizon in window mode, 300 - start in episode mode):
        history  (B, 4, H, 3) float32   poses (x, y, angle) at frames t-H+1 .. t
        target   (B, 4, K, 3) float32   poses at frames t+1 .. t+K
        mask     (B, 4) bool            True for real objects, False for padding rows (which are all zero)
        episode  (B,) int64             index of the episode in the dataset
        t        (B,) int64             the last input frame
        scenes   list of B Episode      shapes, materials, hinges and pins, for building particles and features.
                                        Objects follow the order of Episode.dynamic, like the rows above.
    """
    H = items[0]["n_history"]
    frames = max(x["poses"].shape[1] for x in items)
    poses = torch.zeros(len(items), MAX_OBJECTS, frames, 3)
    mask = torch.zeros(len(items), MAX_OBJECTS, dtype=torch.bool)
    for b, x in enumerate(items):
        n = x["poses"].shape[0]
        poses[b, :n] = x["poses"]
        mask[b, :n] = True
    return {
        "history": poses[:, :, :H],
        "target": poses[:, :, H:],
        "mask": mask,
        "episode": torch.tensor([x["episode"] for x in items]),
        "t": torch.tensor([x["t"] for x in items]),
        "scenes": [x["scene"] for x in items],
    }
```

A typical use, here with a history of 4 frames:

```python
H = 4                                                                # your choice
train = RigidBodyDataset("data", "train", history=H)                 # one-step training windows
loader = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True, collate_fn=collate)
for batch in loader:
    history, target, mask = batch["history"], batch["target"], batch["mask"]   # (64, 4, H, 3), (64, 4, 1, 3), (64, 4)
    ...

val = RigidBodyDataset("data", "val", history=H, mode="episode")     # whole episodes, for rollouts
```

The whole training split loads in a few seconds. Batches are cheap to build, so `num_workers=0` is fine.

### 1.8 What to submit

Submit only a **report** of at most 3 pages. You do not submit your code or your dataset for Part 1. The report
covers three things.

1. **How your generator is implemented.** For each step in 1.1–1.6, describe how your code does it:
   - building each scene type;
   - placing hinges and pins without overlap;
   - converting objects to particles;
   - setting up and running Box2D;
   - rejecting bad episodes.

   Give enough detail that another student could re-implement it.
2. **What your data contains, in percentages.** Report the percentage of episodes:
   - in each split and of each scene type;
   - with 1, 2, 3 and 4 objects;
   - with hinges, and with pins.

   Also report the percentage of objects that are circles, boxes and triangles, and the percentage of attempts
   rejected for each reason in 1.6.
3. **How you sample the parameter space.** Cover every parameter in 1.2 and 1.3: sizes, density, friction,
   restitution, and initial positions and velocities. For each, give the distribution and range you draw it from,
   and show histograms from your data that confirm the ranges are covered.

---

## Part 2 · Learned simulator (60 points)

**Your goal: propose your own neural network that takes the last *N* frames of a scene and predicts the next
frame.**
- **Inputs:** the poses of every object in the last *N* frames, plus the scene description (shapes, masses,
  materials, hinges and pins).
- **Output:** the pose of every object in the next frame.
- **History length:** you choose *N*, from 1 to 10. It is the `history` in section 1.7.

The model is yours to design: its inputs and features, its architecture, its loss, how you train it, and how you keep
it stable over long rollouts. The particle representation in *The idea* is a good starting point, but you may change it
or replace it. Explain your choices, including *N*, in your report.

A good model predicts a single frame accurately. Above all, it stays accurate when its own predictions are fed back in
as inputs for hundreds of frames.

That is harder than it sounds, because small errors compound. A box that sinks 0.1 mm into the ground per frame has
sunk 3 cm after 5 seconds. A slightly wrong bounce sends an object somewhere else entirely. The two metrics below
measure both sides: the one-frame error measures accuracy, and the rollout error measures how well that accuracy holds
up over time.

Your model is tested on an internal set of episodes generated with the Part 1 settings. You do not get these
episodes.

### 2.1 Interface

Package your trained model in a folder `submission/` containing `predict.py`, your weight files and
`requirements.txt`. `predict.py` defines one class, which the grader uses to run your model:

```python
import torch


class Simulator:
    history = 4   # how many past frames step() needs, from 1 to 10. Set it to your model's choice (1.7).

    def __init__(self, weights_dir: str, device: str = "cuda"):
        """Load your trained weights. Called once."""

    def step(self, batch: dict) -> torch.Tensor:
        """Predict one frame ahead for a batch of up to 256 scenes.

        batch    a batch made by collate (section 1.7), without "target":
                     batch["history"]  (B, 4, H, 3) poses (x, y, angle) at frames t-H+1 .. t, H = self.history
                     batch["mask"]     (B, 4) True for real objects; padding rows are zero
                     batch["scenes"]   B Episode objects with traj set to None
        returns  a (B, 4, 3) tensor, on any device: the poses at frame t+1. Padding rows are ignored.
        """
```

The grader reads `Simulator.history` and builds batches with `RigidBodyDataset(..., history=Simulator.history)`, so
`step()` receives exactly the kind of batch your training loop gets. A batch can mix scenes from different episodes
and frames.

### 2.2 Rules

| | |
|---|---|
| Model | The prediction must come from a neural network you trained. Non-learned steps around it are allowed: computing velocities from past poses, converting objects to particles, finding nearby shapes and their distances, fitting a rigid motion to predicted particles, integration, and correcting hinge and pin positions. |
| No engine | `step()` must not call Box2D or any other physics engine or simulator. |
| Training data | Train only on data from your own Part 1 generator. |
| No hidden state | Each `step()` call must depend only on the batch it receives. You may cache values computed from the scene description, such as particles and masses. Do not carry poses, predictions or other information from one call to the next: the windows used for E1 contain true poses from the same episodes as the rollouts, and carrying them over would leak the answers into ER. |
| History | 1 to 10 past frames, declared in `Simulator.history`. |
| Limits | One GPU with 24 GB of memory. `step()` must average under 1 second per call with 256 scenes. |
| Environment | List the packages your code needs in `requirements.txt`. |

### 2.3 Metrics

Your model gets two scores: the **one-frame error E1**, which checks single predictions, and the **rollout error ER**,
which checks whole simulations. Both are built from the same measure of how wrong one object is.

#### Error of one object

Your model predicts each object's pose: its position and its angle. To turn a pose into one error number, place the
object's particles (section 1.4) once at the predicted pose and once at the true pose. Then measure how far apart each
pair of matching particles is, and average:

- **Shifted, not rotated:** if a box is predicted 1 mm too far left, every particle is 1 mm off, so the error is 1 mm.
- **Rotated:** if the box is predicted slightly rotated, particles near its centre barely move and particles at its
  edges move more. The average says how far the object's material is from where it should be.

So a single distance, in metres, captures both the position error and the angle error. As a formula: for a dynamic
body *b* with particles *p* (in body coordinates), predicted pose (*x̂*, *θ̂*) and true pose (*x*, *θ*) at frame *t*,

$$
e_b(t) = \frac{1}{|P_b|} \sum_{p \in P_b} \left\lVert R(\hat\theta)\,p + \hat x - R(\theta)\,p - x \right\rVert
$$

where *R*(*θ*) is the rotation by *θ*. Angles that differ by a full turn (2π) therefore give the same error.

The **scene error** *e*(*t*) is the average of *e_b*(*t*) over the scene's dynamic objects, so every object counts
equally whatever its size.

#### The baseline

Is an error of 1 mm good? That depends on how much happens in one frame, so a raw distance is hard to judge. E1
therefore compares your model with a deliberately simple prediction, the **baseline**. It assumes every object keeps
moving exactly as it did over the last two frames, plus the effect of gravity:

$$
\tilde x(t+1) = 2x(t) - x(t-1) + g\,\Delta t^2, \qquad \tilde\theta(t+1) = 2\theta(t) - \theta(t-1)
$$

Here is how the baseline does in three typical situations:

| Situation | What the baseline predicts | Baseline error |
|---|---|---:|
| A ball flying through the air | Exactly the right motion: this is free flight | about 0 |
| A ball hitting the floor | The ball carries on into the floor | large, e.g. 8 mm |
| A box resting on the ground | The box starts to fall, by *g*·Δ*t*² | 2.8 mm |

The baseline is only wrong when something other than gravity acts on an object: contacts, hinges and pins. That is
exactly the physics your network has to learn, so the baseline's error measures how much of that physics happened in
the frames being scored. The grader computes the baseline from the true frames, whatever history length you choose.

#### One-frame error E1 (a ratio, no unit)

The grader draws 20,000 windows (episode, *t*) uniformly from the internal set, with *t* from 9 to 298. Every
submission gets the same windows. For each window, `step()` gets the last `history` true frames up to *t* and
predicts frame *t*+1. E1 divides your total error by the baseline's total error over the same windows, resting
objects included:

$$
E_1 = \frac{\text{your total error}}{\text{baseline's total error}} = \frac{\sum_{w} e_w^{\text{model}}(t_w+1)}{\sum_{w} e_w^{\text{baseline}}(t_w+1)}
$$

**Example.** Suppose the windows were just the three situations above, and your model's errors were 0.1 mm, 1.0 mm
and 0.2 mm:

| | Flying ball | Ball hitting the floor | Resting box | Total |
|---|---:|---:|---:|---:|
| Your model | 0.1 mm | 1.0 mm | 0.2 mm | 1.3 mm |
| Baseline | 0.0 mm | 8.0 mm | 2.8 mm | 10.8 mm |

E1 = 1.3 / 10.8 = 0.12: your model gets wrong only 12% of what the naive prediction gets wrong.

How to read E1:
- **E1 = 1:** your model is no better than the baseline. It has learned nothing beyond free flight.
- **E1 = 0:** your model is perfect.
- **Thresholds:** the points thresholds are E1 below 1/3 and below 1/6 (see *Grading*). With the recommended
  settings, the baseline's error averages about 3 mm per frame, so these thresholds correspond to roughly 1 mm and
  0.5 mm.

Three reasons for this definition:
- **It has no units.** If the whole world were twice as big, your error and the baseline's error would both double,
  and E1 would not change.
- **It is fair to objects of every size.** Translation errors, which dominate a single frame, do not depend on an
  object's size. When we tested a reference model, its E1 came out the same for small and large objects.
- **It adjusts to how hard the frames are.** Frames with more violent impacts raise the baseline's error along with
  yours, so the bar moves with the difficulty.

E1 is a ratio of totals, not an average of per-window ratios. In a free-flight window like the flying ball, the
baseline's error is close to zero, and dividing by it would make that one window dominate.

#### Rollout error ER (% of the arena width)

Every internal episode is rolled out from frame 10. `step()` gets the last `history` true frames before frame 10 and
predicts frame 10. From then on, the grader passes the `history` most recent frames, using your predictions as soon as
they exist, up to frame 299 (290 calls). Each episode scores the average of *e*(*t*) over frames 10–299, divided by
the 8 m arena width. ER is the median of the episode scores.

In a rollout, small errors build up until objects end up in different places. After a few seconds the error is a
distance across the arena, so ER expresses it as a fraction of the arena: an ER of 2% means objects are, typically,
16 cm away from where Box2D puts them. ER is only used to rank submissions, so the choice of unit cannot change who
ranks higher.

ER is not divided by each object's size. If it were, a small ball that ends up 50 cm from its true position would
count several times more than a large box that is just as far off, and small objects would dominate the ranking.

#### What the grader passes to `step()`

The grader loads the internal set with `RigidBodyDataset` (section 1.7), using your `history`: window mode for E1
and episode mode for ER. Both scores use the same frames for every submission, whatever history length you choose.
The first 10 frames of every episode are only ever used as input, never scored. In an example with `history = 4`:

```
            [ ] true frame from Box2D      ( ) your prediction

One-frame   [t-3][t-2][t-1][ t ]( t+1 )                      error measured at t+1

Rollout     [ 0 ] ... [ 6 ][ 7 ][ 8 ][ 9 ]( 10 )( 11 )( 12 ) ... ( 299 )
                                |____________________|  ^
                                 frames 8-11 are the input when predicting frame 12:
                                 two true frames and two of your predictions

                                 error averaged over frames 10-299
```

### 2.4 What to submit

Submit:
- **Your trained weights**, packaged as described in 2.1.
- **A report** of at most 4 pages covering:
  - your model and how you trained it;
  - E1 and ER on your own test split, computed as in 2.3;
  - a plot of rollout error against time.

---

## Grading

Each part is graded partly on an oral examination and partly on what you submit.

- **Part 1 (40 points):** 15 points for the oral examination and 25 points for the report (section 1.8).
- **Part 2 (60 points):** 15 points for the oral examination, plus three scores from the grader:
  - 10 points if the one-frame error E1 is below 1/3, that is, if your errors are less than a third of the baseline's;
  - another 15 points if E1 is below 1/6, so E1 below 1/6 earns 25 points in total;
  - up to 20 points for the rollout ranking.

**Rollout ranking.** All working submissions are sorted by their rollout error ER, lowest first. With *M* working
submissions, rank *r* earns 20 × (*M* − *r*) / (*M* − 1) points: the lowest ER earns 20 and the highest earns 0.
Submissions with equal ER share the average of their ranks' points, and a sole working submission earns 20. 

**Working submissions.** A submission works if the grader finishes: every call returns finite poses of the right shape,
within the limits in 2.2. A submission that does not work earns none of the 45 grader points, but still earns its oral
examination points.
