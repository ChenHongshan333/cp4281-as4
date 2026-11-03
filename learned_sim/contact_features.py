"""Batched contact descriptors from poses and encoded convex shapes, torch only.

The signed separating-axis gap is a contact feature, not a general exact
Euclidean distance for separated polygons. Circle-polygon pairs include the
closest-vertex axis. Normals point from the neighbour toward the query body.
No impulses, projections, engines, targets or cross-call caches are used.
"""

import torch

CONTACT_WIDTH = 8
CONTACT_DIM = 4 * 8 * CONTACT_WIDTH


def _unit(vector):
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    fallback = torch.zeros_like(vector)
    fallback[..., 0] = 1
    return torch.where(norm > 1e-8, vector / norm.clamp_min(1e-8), fallback)


def contact_geometry(history, mask, scene_features):
    """Return gap (B,4,8), normal (B,4,8,2), valid-pair mask (B,4,8).

    Body slots 0..3 are dynamic; 4..7 are static. Self-pairs and absent slots
    are invalid. Polygon axes come from all valid edges of both shapes.
    """
    history = torch.where(mask[:, :, None, None], history, 0.0)
    batch = history.shape[0]
    bodies = scene_features[:, :8*22].reshape(batch, 8, 22)
    poses = torch.cat((history[:, :, -1], bodies[:, 4:, 19:22]), dim=1)
    local = bodies[:, :, 6:14].reshape(batch, 8, 4, 2)
    circles = bodies[:, :, 1] > .5
    counts = (bodies[:, :, 2] > .5).long() * 4 + (bodies[:, :, 3] > .5).long() * 3
    vertex_index = torch.arange(4, device=history.device)
    vertex_valid = vertex_index < counts[:, :, None]
    c, s = poses[:, :, 2:3].cos(), poses[:, :, 2:3].sin()
    vertices = torch.stack((c*local[..., 0] - s*local[..., 1],
                            s*local[..., 0] + c*local[..., 1]), dim=-1) + poses[:, :, None, :2]
    next_index = (vertex_index + 1) % counts[:, :, None].clamp_min(1)
    following = vertices.gather(2, next_index[..., None].expand(batch, 8, 4, 2))
    edges = following - vertices
    normals = _unit(torch.stack((edges[..., 1], -edges[..., 0]), dim=-1))
    axes_a = normals[:, :4, None].expand(batch, 4, 8, 4, 2)
    axes_b = normals[:, None].expand(batch, 4, 8, 4, 2)
    a_vertices = vertices[:, :4, None].expand(batch, 4, 8, 4, 2)
    b_vertices = vertices[:, None].expand(batch, 4, 8, 4, 2)
    center_a, center_b = poses[:, :4, None, :2], poses[:, None, :, :2]
    distance_b = (b_vertices-center_a[..., None, :]).square().sum(dim=-1)
    distance_b = distance_b.masked_fill(~vertex_valid[:, None], 1e12)
    nearest_b = b_vertices.gather(3, distance_b.argmin(dim=-1)[..., None, None].expand(batch, 4, 8, 1, 2)).squeeze(3)
    distance_a = (a_vertices-center_b[..., None, :]).square().sum(dim=-1)
    distance_a = distance_a.masked_fill(~vertex_valid[:, :4, None], 1e12)
    nearest_a = a_vertices.gather(3, distance_a.argmin(dim=-1)[..., None, None].expand(batch, 4, 8, 1, 2)).squeeze(3)
    circle_a, circle_b = circles[:, :4, None], circles[:, None]
    extra = torch.where((circle_a & ~circle_b)[..., None], center_a-nearest_b,
                        torch.where((~circle_a & circle_b)[..., None], nearest_a-center_b,
                                    center_a-center_b))
    axes = torch.cat((axes_a, axes_b, _unit(extra)[..., None, :]), dim=3)
    axis_valid = torch.cat((vertex_valid[:, :4, None].expand(batch, 4, 8, 4),
                            vertex_valid[:, None].expand(batch, 4, 8, 4),
                            (circle_a | circle_b)[..., None]), dim=-1)
    projection_a = torch.einsum('bijad,bipd->bijap', axes, vertices[:, :4])
    projection_b = torch.einsum('bijad,bjpd->bijap', axes, vertices)
    min_a = projection_a.masked_fill(~vertex_valid[:, :4, None, None], 1e6).amin(dim=-1)
    max_a = projection_a.masked_fill(~vertex_valid[:, :4, None, None], -1e6).amax(dim=-1)
    min_b = projection_b.masked_fill(~vertex_valid[:, None, :, None], 1e6).amin(dim=-1)
    max_b = projection_b.masked_fill(~vertex_valid[:, None, :, None], -1e6).amax(dim=-1)
    center_projection_a = (axes * center_a[..., None, :]).sum(dim=-1)
    center_projection_b = (axes * center_b[..., None, :]).sum(dim=-1)
    radius_a, radius_b = bodies[:, :4, None, 5:6], bodies[:, None, :, 5:6]
    min_a = torch.where(circle_a[..., None], center_projection_a-radius_a, min_a)
    max_a = torch.where(circle_a[..., None], center_projection_a+radius_a, max_a)
    min_b = torch.where(circle_b[..., None], center_projection_b-radius_b, min_b)
    max_b = torch.where(circle_b[..., None], center_projection_b+radius_b, max_b)
    plus, minus = min_a-max_b, min_b-max_a
    gaps = torch.maximum(plus, minus).masked_fill(~axis_valid, -1e6)
    gap, index = gaps.max(dim=-1)
    direction = torch.where(plus >= minus, 1., -1.).gather(-1, index[..., None])
    normal = axes.gather(3, index[..., None, None].expand(batch, 4, 8, 1, 2)).squeeze(3) * direction
    present = bodies[:, :, 0] > .5
    valid = mask[:, :, None] & present[:, None]
    self_pair = torch.arange(4, device=history.device)[:, None] == torch.arange(8, device=history.device)[None]
    valid = valid & ~self_pair[None]
    return torch.where(valid, gap, 0.), torch.where(valid[..., None], normal, 0.), valid


def contact_features(history, mask, scene_features):
    """(B,4,8,8): presence, tanh(gap/0.1m), proximity, nx, ny,
    relative COM normal/tangent speed / 5m/s, relative angular speed / 10rad/s.
    """
    history = torch.where(mask[:, :, None, None], history, 0.)
    gap, normal, valid = contact_geometry(history, mask, scene_features)
    velocity = ((history[:, :, -1] - history[:, :, -2]) * 60
                if history.shape[2] >= 2 else torch.zeros_like(history[:, :, -1]))
    all_velocity = torch.cat((velocity, torch.zeros_like(velocity)), dim=1)
    relative = velocity[:, :, None] - all_velocity[:, None]
    normal_speed = (relative[..., :2] * normal).sum(dim=-1)
    tangent = torch.stack((-normal[..., 1], normal[..., 0]), dim=-1)
    tangent_speed = (relative[..., :2] * tangent).sum(dim=-1)
    result = torch.cat((valid[..., None].to(history.dtype), (gap/.1).tanh()[..., None],
                        torch.exp(-gap.clamp_min(0)/.05)[..., None], normal,
                        (normal_speed/5).clamp(-4, 4)[..., None],
                        (tangent_speed/5).clamp(-4, 4)[..., None],
                        (relative[..., 2]/10).clamp(-4, 4)[..., None]), dim=-1)
    return torch.where(valid[..., None], result, 0.)
