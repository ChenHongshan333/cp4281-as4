"""Assignment-provided Episode reader and PyTorch dataset, copied unchanged."""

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
