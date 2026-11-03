"""Position-only hinge/pin correction permitted by assignment section 2.2.

Keep neural angles unchanged and minimize mass-weighted squared COM shifts
subject to chosen anchor offsets. A positive tolerance preserves small gaps
and caps larger gaps at that radius. The assignment's hinge forest and at most
one pin give independent linear constraints at fixed angles. This is a small
position projection, with no collision response, forces or motion state.
"""

import math

import numpy as np
import torch


def validate_tolerance(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('Attachment tolerance must be finite and nonnegative, in metres.')
    return value


def correct_attachments(prediction, mask, scenes, tolerance_m=0.0):
    """Return corrected (B, 4, 3) poses without mutating predictions or scenes.

    At zero tolerance, solve A M^-1 A^T lambda = A x - d, then
    x_corrected = x - M^-1 A^T lambda. Missing rows get a unit diagonal.
    Float64 solves limit cancellation; the returned dtype/device are unchanged.
    Only geometry, attachment anchors and dynamic masses are read from scenes.
    Positive tolerance uses the excess-gap vectors as the solve's right side.
    It clamps each original anchor-gap vector to that radius,
    retaining its direction. Solve for the chosen gap vectors simultaneously;
    this is not a nearest-point solution over all possible gap directions.
    """
    tolerance_m = validate_tolerance(tolerance_m)
    size = len(scenes)
    matrix = np.zeros((size, 4, 4), dtype=np.float64)
    active = np.zeros((size, 4), dtype=bool)
    bodies = np.zeros((size, 4, 2), dtype=np.int64)
    local = np.zeros((size, 4, 2, 2), dtype=np.float64)
    world = np.zeros((size, 4, 2), dtype=np.float64)
    pinned = np.zeros((size, 4), dtype=bool)
    inverse_mass = np.ones((size, 4), dtype=np.float64)
    for b, scene in enumerate(scenes):
        slots = {int(body): slot for slot, body in enumerate(scene.dynamic)}
        mass = np.asarray(scene.mass, dtype=np.float64)[list(slots)]
        if not np.isfinite(mass).all() or (mass <= 0).any():
            raise ValueError('Attachment correction needs positive finite dynamic masses.')
        inverse_mass[b, :len(slots)] = 1 / mass
        if len(scene.hinge_body) > 3 or len(scene.pin_body) > 1:
            raise ValueError('Expected a hinge forest and at most one pin.')
        parents = list(range(len(slots)))

        def root(a):
            while parents[a] != a:
                a = parents[a]
            return a

        row = 0
        for pair, anchors in zip(scene.hinge_body, scene.hinge_local):
            a, c = (slots[int(body)] for body in pair)
            ra, rc = root(a), root(c)
            if ra == rc:
                raise ValueError('Hinges must form a forest, with no repeated edge or loop.')
            parents[ra] = rc
            matrix[b, row, a], matrix[b, row, c] = 1, -1
            bodies[b, row] = [a, c]
            local[b, row] = anchors
            active[b, row] = True
            row += 1
        for body, anchor, target in zip(scene.pin_body, scene.pin_local, scene.pin_world):
            a = slots[int(body)]
            matrix[b, row, a] = 1
            bodies[b, row, 0] = a
            local[b, row, 0] = anchor
            world[b, row] = target
            pinned[b, row] = active[b, row] = True
    if not active.any():
        return torch.where(mask[:, :, None], prediction, 0.0)

    def tensor(array):
        return torch.as_tensor(array, device=prediction.device)

    a, inv_mass = tensor(matrix), tensor(inverse_mass)
    pose = prediction.to(torch.float64)
    angles = pose[:, :, 2].gather(1, tensor(bodies).flatten(1)).reshape(size, 4, 2)
    anchors = tensor(local)
    c, s = angles.cos(), angles.sin()
    rotated = torch.stack((c * anchors[..., 0] - s * anchors[..., 1],
                           s * anchors[..., 0] + c * anchors[..., 1]), dim=-1)
    desired = rotated[:, :, 1] - rotated[:, :, 0]
    desired = torch.where(tensor(pinned)[:, :, None], tensor(world) - rotated[:, :, 0], desired)
    residual = a @ pose[:, :, :2] - desired
    if tolerance_m > 0:
        lengths = torch.linalg.vector_norm(residual, dim=-1, keepdim=True)
        # Keep the old exact-projection path bit-for-bit when tolerance is zero.
        residual = residual * (1 - tolerance_m / lengths.clamp_min(1e-12)).clamp_min(0)
    weighted = a * inv_mass[:, None]
    gram = weighted @ a.transpose(1, 2) + torch.diag_embed(tensor(~active).to(torch.float64))
    multipliers = torch.linalg.solve(gram, residual)
    xy = pose[:, :, :2] - weighted.transpose(1, 2) @ multipliers
    result = torch.cat((xy.to(prediction.dtype), prediction[:, :, 2:]), dim=-1)
    return torch.where(mask[:, :, None], result, 0.0)
