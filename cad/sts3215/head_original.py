"""The head's outside: the original head parts scaled 1.3x and cut to fit the STS3215 build.

The original parts (cad/baseline_hd1910/parts, meshes only) are scaled about the same point as the joint layout, so
they land on this robot's head joints. Inside they were shaped for smaller servos, so this script cuts away what
is in the way of:

  - our mounts and servos in the head (parts.py: ``head``, ``mouth_mount``, the head roll and mouth servos);
  - the head yaw servo, its bracket and the neck's top bracket, wherever they are as the head rolls and turns;
  - the jaw drive (crank, rod, lug) over the jaw's travel;

and drills the holes for the mounts' screws. The original motor frame is left out (our mounts replace it).

Run after fusion_build.py has exported the parts:
    cd cad/sts3215 && uv run --with manifold3d --with scipy --with rtree --with networkx python head_original.py
"""

import json
import pathlib

import numpy as np
import trimesh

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
MOVING_GAP, DRIVE_GAP, SERVO_GAP = 2.5, 1.0, 0.4
MAX_FACES = 150000
CRUMB = 300.0     # mm^3: loose pieces smaller than this are dropped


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
    # our mounts (as built) and the servos they hold
    cut += [trimesh.load(STL / "head.stl").convex_hull, trimesh.load(STL / "mouth_mount.stl").convex_hull]
    cut += [grow(servo_at("head_roll"), SERVO_GAP), grow(servo_at("mouth"), SERVO_GAP)]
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
    drive = jaw_drive_sweep()
    return cut, drive


def jaw_drive_sweep():
    """Crank arm, rod and lug at steps over the jaw's travel (the crank's disc and the servo are cut elsewhere)."""
    M = P.Servo("mouth")
    s = M.p(*P.SHAFT, 0)
    yh = M.p(*P.SHAFT, P.HORN_FACE)[1]
    arms, bars, lugs = [], [], []
    for th in np.arange(0.0, P.JAW_OPEN + 0.01, 2.5):
        (c, _), l, _ = P.jaw_drive(th)
        pts = lambda a, b, w, y0, y1: np.array([[p[0] + dx, y, p[1] + dz] for p in (a, b) for dx in (-w, w)
                                                for dz in (-w, w) for y in (y0, y1)])
        arms.append(pts(s[[0, 2]], c, 4.5, yh, yh + P.ARM_T))
        bars.append(pts(c, l, 4.0, yh + P.ARM_T + 0.5, yh + P.ARM_T + 3.5))
        lugs.append(pts(l + [0, -7.0], l + [0, 4.0], 5.0, yh, yh + P.ARM_T))
    out = [grow(trimesh.convex.convex_hull(np.vstack(g)), DRIVE_GAP) for g in (arms, bars, lugs)]
    disc = prim_mesh(M.cyl(*P.SHAFT, P.ARM_R + 1.0, P.HORN_FACE - 0.5, P.HORN_FACE + P.ARM_T + 4.5))
    return out + [disc]


def subtract(mesh, tools):
    for t in tools:
        if (mesh.bounds[0] > t.bounds[1]).any() or (mesh.bounds[1] < t.bounds[0]).any():
            continue
        mesh = trimesh.boolean.difference([mesh, t], engine="manifold")
    return mesh


def main():
    orig = {}
    for name, src in NAMES.items():
        m = trimesh.load(SRC / (src + ".stl"))
        m.apply_transform(T)
        m.fix_normals()
        orig[name] = m
    fixed_cut, drive_cut = cutters()
    holes = [prim_mesh(P.cyl((x, y, 0), (0, 0, 1), P.M2_CLEAR / 2, P.HEAD_FLOOR - 6, P.HEAD_FLOOR + 1))
             for x, y in P.ROLL_MOUNT_SCREWS]
    holes += [prim_mesh(P.cyl((x, y, 0), (0, 0, 1), P.PILOT / 2, P.HEAD_DECK - 5, P.HEAD_DECK + 1))
              for x, y in P.MOUTH_MOUNT_SCREWS]
    tools = {"head_top_shell": fixed_cut + drive_cut, "head_bottom_shell": fixed_cut + drive_cut + holes,
             "head_face": fixed_cut + drive_cut, "head_eye": [], "head_lip": drive_cut, "jaw": [], "jaw_pad": drive_cut}
    for name, m in orig.items():
        v0 = abs(m.volume)
        out = subtract(m, tools[name])
        # the cuts leave loose crumbs of the old inner ribs: keep the pieces big enough to be part of the shell
        pieces = sorted(out.split(only_watertight=False), key=lambda q: -abs(q.volume))
        keep = [q for q in pieces if abs(q.volume) > CRUMB]
        out = trimesh.util.concatenate(keep)
        assert len(out.faces) < MAX_FACES, f"{name}: {len(out.faces)} faces, MuJoCo reads at most 200 000"
        out.export(STL / (name + ".stl"))
        sizes = ", ".join(f"{abs(q.volume) / 1000:.1f}" for q in keep)
        print(f"{name:18s} {v0 / 1000:6.1f} -> {abs(out.volume) / 1000:6.1f} cm3 in {len(keep)} piece(s) [{sizes}], {len(out.faces)} faces, "
              f"{len(pieces) - len(keep)} crumbs dropped")
    (c, a1), _, rod = P.jaw_drive(P.JAW_OPEN)
    print(f"jaw drive: rod {rod:.1f} mm between pins; the servo turns {P.CRANK[1] - a1:.0f} deg for {P.JAW_OPEN:.0f} deg of jaw")


if __name__ == "__main__":
    main()
