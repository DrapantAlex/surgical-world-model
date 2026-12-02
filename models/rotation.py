"""NEW (Phase A1): rotation representations for the 6D orientation (Zhou et al. 2019).

Conventions:
- quaternions are [x, y, z, w] (the Open-H order, e.g. "kuka_pose.ori.x/y/z/w");
- R is (..., 3, 3) and acts on column vectors; its columns are the rotated x, y, z axes;
- 6D = the first two columns of R, laid out [c1x c1y c1z | c2x c2y c2z].
6D is continuous and has no double cover (q and -q give the same R, so the same 6D);
Gram-Schmidt maps ANY 6 numbers (e.g. a network output) back to a valid rotation.
NumPy only, float64: used by the data layer and the evaluation (D3: GS never in the loss).
"""
import numpy as np


# --- A: quaternion <-> rotation matrix ---
def quat_to_matrix(q):
    """(..., 4) [x y z w] -> (..., 3, 3). q is scaled to unit length first."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)

def matrix_to_quat(R):
    """(..., 3, 3) -> (..., 4) [x y z w], unit length (Shepperd's method: divide by the
    largest of 4|w|, 4|x|, 4|y|, 4|z|, so it is stable near 180 deg, where our data are).
    The sign is arbitrary (q and -q are the same rotation): compare with an angle."""
    R = np.asarray(R, np.float64)
    m = lambda i, j: R[..., i, j]
    tr = m(0, 0) + m(1, 1) + m(2, 2)
    # four candidates; the one whose "big" component is largest is used
    big = np.stack([tr, m(0, 0), m(1, 1), m(2, 2)], -1)             # w, x, y, z cases
    s = 2 * np.sqrt(np.maximum(1 + np.stack([tr, 2 * m(0, 0) - tr,
                                             2 * m(1, 1) - tr, 2 * m(2, 2) - tr], -1), 1e-300))
    cand = np.stack([   # [x, y, z, w] per case; s = 4 * (the case's big component)
        np.stack([m(2, 1) - m(1, 2), m(0, 2) - m(2, 0), m(1, 0) - m(0, 1), s[..., 0] ** 2 / 4], -1),
        np.stack([s[..., 1] ** 2 / 4, m(0, 1) + m(1, 0), m(0, 2) + m(2, 0), m(2, 1) - m(1, 2)], -1),
        np.stack([m(0, 1) + m(1, 0), s[..., 2] ** 2 / 4, m(1, 2) + m(2, 1), m(0, 2) - m(2, 0)], -1),
        np.stack([m(0, 2) + m(2, 0), m(1, 2) + m(2, 1), s[..., 3] ** 2 / 4, m(1, 0) - m(0, 1)], -1),
    ], -2) / s[..., None]
    q = np.take_along_axis(cand, np.argmax(big, -1)[..., None, None], -2)[..., 0, :]
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


# --- B: rotation matrix <-> 6D ---
def matrix_to_6d(R):
    """(..., 3, 3) -> (..., 6): the first two columns, [c1 | c2]."""
    R = np.asarray(R, np.float64)
    return np.concatenate([R[..., :, 0], R[..., :, 1]], -1)

def gram_schmidt_6d(r6):
    """(..., 6) -> (..., 3, 3): a valid rotation from any 6 numbers (|a1| > 0, a2 not parallel).
    b1 = a1 / |a1|; b2 = a2 minus its part along b1, normalised (so b2 is perpendicular to b1);
    b3 = b1 x b2 (unit, perpendicular to both, det = +1: a rotation, never a reflection).
    For a 6D that comes from a rotation, b1 = c1 and b2 = c2: GS(6D(R)) = R."""
    r6 = np.asarray(r6, np.float64)
    a1, a2 = r6[..., :3], r6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], -1)                          # columns

def quat_to_6d(q):
    """(..., 4) [x y z w] -> (..., 6). Sign-free: quat_to_6d(q) == quat_to_6d(-q)."""
    return matrix_to_6d(quat_to_matrix(q))


# --- C: angle between two rotations ---
def rotation_angle_deg(R1, R2):
    """Angle (degrees) of the rotation R1^T R2, from atan2(sin, cos): accurate also for the
    tiny per-frame angles (arccos alone loses precision near 0)."""
    M = np.swapaxes(np.asarray(R1, np.float64), -1, -2) @ np.asarray(R2, np.float64)
    cos = (M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2] - 1) / 2
    axis = np.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0],
                     M[..., 1, 0] - M[..., 0, 1]], -1)
    sin = np.linalg.norm(axis, axis=-1) / 2
    return np.degrees(np.arctan2(sin, cos))
