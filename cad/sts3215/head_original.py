"""The head's outside: the original head parts scaled 1.3x and cut to fit the STS3215 build.

The original parts (cad/baseline_hd1910/parts, meshes only) are scaled about the same point as the joint layout, so
they land on this robot's head joints. Inside they were shaped for smaller servos, so this script cuts away what
is in the way of:

  - our mount and servo in the head (parts.py: ``head``, the head roll servo);
  - the head yaw servo, its bracket and the neck's top bracket, wherever they are as the head rolls and turns;

and drills the holes for the mount's screws. The original motor frame is left out (our mounts replace it).

The shells' skin is also thinned from the inside, from 2.2 mm (the original 1.7 mm, scaled) to SKIN: the head sits
at the top of the robot, where weight costs the most balance. Ribs, rims, bosses and the screw seats keep their
thickness.

Run after fusion_build.py has exported the parts:
    cd cad/sts3215 && uv run --with manifold3d --with scipy --with scikit-image --with rtree --with networkx python head_original.py
"""

import json
import pathlib

import manifold3d
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

import parts as P

HERE = pathlib.Path(__file__).parent
SRC = HERE.parent / "baseline_hd1910" / "parts"
STL = HERE / "stl"
LAYOUT = json.loads((HERE / "layout.json").read_text())

SCALE = LAYOUT["scale"] if isinstance(LAYOUT.get("scale"), (int, float)) else 1.3
# original assembly coordinates (x forward, y up, z right; mm) -> this robot's world (x forward, y left, z up)
T = np.array([[SCALE, 0, 0, -26.0 * SCALE], [0, 0, -SCALE, 0], [0, SCALE, 0, -107.5 * SCALE + 156.0], [0, 0, 0, 1]])
NAMES = {"head_top_shell": "top_head_shell", "head_bottom_shell": "bottom_head_shell", "head_face": "face_part",
         "head_eye": "noenoeil", "head_lip": "soft_mouth_top", "jaw": "jaw", "jaw_pad": "jaw_soft"}
ROLL = np.arange(-25.0, 25.01, 2.5)
YAW = np.arange(-90.0, 90.01, 7.5)
MOVING_GAP, SERVO_GAP = 2.5, 0.4
MAX_FACES = 150000
CRUMB = 300.0     # mm^3: loose pieces smaller than this are dropped
THIN = ("head_top_shell", "head_bottom_shell", "jaw")   # skin 2.2 mm as scaled; the face is 1.7 mm already
SKIN = 1.6        # mm: skin thickness after thinning
SKIN_ORIG = 2.2   # mm
PITCH = 0.5       # mm: grid the thinning is worked out on
SEAT_R = 5.0      # mm: around each mount screw the floor keeps its thickness


def grow(mesh, gap):
    """Convex hull of ``mesh``, pushed out from its centre by about ``gap``."""
    h = mesh.convex_hull
    c = h.centroid
    v = h.vertices - c
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return trimesh.Trimesh(c + v * (1 + gap / np.maximum(n, 1e-9)), h.faces).convex_hull


def about(point, axis, deg):
    return trimesh.transformations.rotation_matrix(np.radians(deg), axis, point)


def prim_mesh(q):
    if q["t"] == "box":
        m = trimesh.creation.box(2 * np.array(q["h"]))
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = np.array(q["R"]), q["c"]
    else:
        m = trimesh.creation.cylinder(q["r"], 2 * q["h"], sections=32)
        M = trimesh.geometry.align_vectors([0, 0, 1], q["a"])
        M[:3, 3] = q["c"]
    m.apply_transform(M)
    return m


def cutters():
    servo = trimesh.load(STL / "sts3215_check.stl")

    def servo_at(joint):
        m = servo.copy()
        m.apply_transform(np.array(LAYOUT["servos"][joint]["transform_mm"]))
        return m

    cut = []
    # our mount (as built) and the servo it holds
    cut += [trimesh.load(STL / "head.stl").convex_hull, grow(servo_at("head_roll"), SERVO_GAP)]
    # what the head rolls and turns around
    links = LAYOUT["links"]
    roll_a, yaw_a = np.array(links["head"]["anchor"]), np.array(links["head_yaw_link"]["anchor"])
    yaw_parts = [trimesh.load(STL / "head_yaw_link.stl"), servo_at("head_yaw")]
    neck_top = trimesh.load(STL / "neck_top.stl")
    # one smooth cutter per swept thing (the hull of all its poses): hundreds of small cuts would leave the shells
    # with more triangles than MuJoCo reads
    for m in yaw_parts:
        poses = []
        for r in ROLL:
            c = m.copy()
            c.apply_transform(about(roll_a, links["head"]["axis"], r))
            poses.append(c)
        cut.append(grow(trimesh.util.concatenate(poses), MOVING_GAP))
    for r in ROLL[::2]:
        Rr = about(roll_a, links["head"]["axis"], r)
        poses = []
        for y in YAW:
            c = neck_top.copy()
            c.apply_transform(Rr @ about(yaw_a, links["head_yaw_link"]["axis"], y))
            poses.append(c)
        cut.append(grow(trimesh.util.concatenate(poses), MOVING_GAP))
    return cut


def as_solid(mesh):
    solid = manifold3d.Manifold(manifold3d.Mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)))
    assert solid.status() == manifold3d.Error.NoError, solid.status()
    return solid


def as_mesh(solid):
    m = solid.to_mesh()
    return trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts, process=False)


def inside_skin(orig):
    """The material to take off the inside of the skin, as one solid: everything deeper than SKIN below the head's
    outer surface, except what is thicker than the skin as scaled (ribs, rims, bosses) and the skin under it.

    Worked out on a grid: the head's parts are filled in and the seams between them closed. Its openings (the neck
    opening in the floor, the camera hole in the face) are plugged wherever a flat section through the head shows
    them ringed by material, and what the air outside then cannot reach is the head. Where that goes wrong (a
    pocket taken for the inside, or the inside for the outside) the skin is left as it is, never cut through.
    """
    lo = np.min([m.bounds[0] for m in orig.values()], axis=0) - 4.0
    hi = np.max([m.bounds[1] for m in orig.values()], axis=0) + 4.0
    shape = np.ceil((hi - lo) / PITCH).astype(int) + 1

    def grid(mesh):
        g = np.zeros(shape, bool)
        i = np.round((mesh.voxelized(PITCH).fill().points - lo) / PITCH).astype(int)
        g[tuple(i.T)] = True
        return g

    solid = {n: grid(m) for n, m in orig.items()}
    head = np.any(list(solid.values()), axis=0)
    r = 3.0 / PITCH
    closed = ndimage.distance_transform_edt(ndimage.distance_transform_edt(~head) <= r) > r
    plugged = closed.copy()
    for axis in range(3):
        for k in range(shape[axis]):
            section = tuple(k if i == axis else slice(None) for i in range(3))
            if closed[section].any():
                plugged[section] |= ndimage.binary_fill_holes(closed[section])
    air, _ = ndimage.label(~plugged)
    outside = air == air[0, 0, 0]
    # depth below the outer surface: exact near the skin (distance to points on the faces that look out into the
    # outside air), from the grid further in
    seen = []
    for m in orig.values():
        pts, face = trimesh.sample.sample_surface(m, int(m.area / 0.04), seed=0)
        i = np.clip(np.round((pts + m.face_normals[face] - lo) / PITCH).astype(int), 0, shape - 1)
        seen.append(pts[outside[tuple(i.T)]])
    depth = ndimage.distance_transform_edt(~outside) * PITCH
    near = np.argwhere((depth > 0) & (depth < 6.0))
    depth[tuple(near.T)] = cKDTree(np.vstack(seen)).query(lo + near * PITCH, workers=-1)[0]
    skin = np.any([solid[n] for n in THIN], axis=0)
    thick = skin & (depth > SKIN_ORIG + 0.5)
    g = np.minimum(depth - SKIN, ndimage.distance_transform_edt(~thick) * PITCH - 1.2)
    # the mount's screw seats in the floor
    x, y, z = (lo[i] + PITCH * np.arange(shape[i]) for i in range(3))
    for sx, sy in P.ROLL_MOUNT_SCREWS:
        rr = np.hypot(x[:, None] - sx, y[None, :] - sy)
        g[:, :, z < P.HEAD_FLOOR + 1.0] = np.minimum(g[:, :, z < P.HEAD_FLOOR + 1.0], (rr - SEAT_R)[:, :, None])
    # leave specks alone: only pieces of at least 0.5 cm3 are worth cutting
    pieces, n = ndimage.label(g > 0)
    small = np.flatnonzero(ndimage.sum_labels(g > 0, pieces, np.arange(1, n + 1)) * PITCH ** 3 < 500.0) + 1
    g[np.isin(pieces, small)] = -PITCH
    g[[0, -1]], g[:, [0, -1]], g[:, :, [0, -1]] = -1.0, -1.0, -1.0
    v, f, _, _ = measure.marching_cubes(g, 0.0, spacing=(PITCH,) * 3)
    cut = trimesh.Trimesh(v + lo, f)
    if cut.volume < 0:
        cut.invert()
    assert cut.is_volume, "the thinning cutter is not a closed solid"
    # fewer triangles, within 0.05 mm of the surface: keeps the shells within what MuJoCo reads
    cut = as_solid(cut).simplify(0.05)
    inner = ~outside & ~head
    print(f"thinning: {inner.sum() * PITCH ** 3 / 1000:.0f} cm3 of air inside the head, "
          f"{thick.sum() * PITCH ** 3 / 1000:.1f} cm3 of the thinned parts kept thick, cutter {cut.num_tri()} triangles")
    return cut


def subtract(solid, tools):
    lo, hi = np.array(solid.bounding_box()).reshape(2, 3)
    for t in tools:
        if (lo > t.bounds[1]).any() or (hi < t.bounds[0]).any():
            continue
        solid = solid - as_solid(t)
    return solid


def main():
    orig = {}
    for name, src in NAMES.items():
        m = trimesh.load(SRC / (src + ".stl"))
        m.apply_transform(T)
        m.fix_normals()
        orig[name] = m
    cut = cutters()
    skin_cut = inside_skin(orig)
    holes = [prim_mesh(P.cyl((x, y, 0), (0, 0, 1), P.M2_CLEAR / 2, P.HEAD_FLOOR - 6, P.HEAD_FLOOR + 1))
             for x, y in P.ROLL_MOUNT_SCREWS]
    tools = {"head_top_shell": cut, "head_bottom_shell": cut + holes, "head_face": cut}
    for name, m in orig.items():
        v0 = abs(m.volume)
        out = as_solid(m)
        if name in THIN:
            out = out - skin_cut
        out = subtract(out, tools.get(name, []))
        # the cuts leave loose crumbs of the old inner ribs: keep the pieces big enough to be part of the shell
        pieces = sorted(out.decompose(), key=lambda q: -q.volume())
        keep = [q for q in pieces if q.volume() > CRUMB]
        out = trimesh.util.concatenate([as_mesh(q) for q in keep])
        assert len(out.faces) < MAX_FACES, f"{name}: {len(out.faces)} faces, MuJoCo reads at most 200 000"
        out.export(STL / (name + ".stl"))
        sizes = ", ".join(f"{q.volume() / 1000:.1f}" for q in keep)
        print(f"{name:18s} {v0 / 1000:6.1f} -> {abs(out.volume) / 1000:6.1f} cm3 in {len(keep)} piece(s) [{sizes}], {len(out.faces)} faces, "
              f"{len(pieces) - len(keep)} crumbs dropped")


if __name__ == "__main__":
    main()
