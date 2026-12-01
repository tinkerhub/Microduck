"""Skeleton parts for the STS3215 Microduck, v0 (fit-test geometry): legs, trunk, neck and head brackets.

Every part is a union of boxes and cylinders minus cuts (holes, servo keep-outs), written in world mm at the zero
joint pose of ``layout.json``. ``fusion_build.py`` turns ``build/parts.json`` into Fusion bodies and STLs, and
``check_rom.py`` checks the STLs for collisions over the joint ranges.

Joint style: the child link is a clevis screwed to both the horn and the idler disc; the parent holds the servo
in a cradle around the back of the case, screwed through the 2 + 2 rear cover holes. Left leg is designed here;
the right leg is its mirror in y.

Run: uv run python cad/sts3215/parts.py
"""

import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent
LAYOUT = json.loads((HERE / "layout.json").read_text())

# ---- STS3215 geometry, servo frame (mm): output shaft along +Z at (12.5, 0), horn on +Z -------------------------------
SHAFT = np.array([12.5, 0.0])
CASE_X, CASE_Y = 22.7, 12.4          # case half-length / half-width
COVER_Z = 15.9                        # top and bottom covers
HORN_FACE, IDLER_FACE = 18.7, -17.7   # outer faces of the horn and the idler disc
TOP_PAD = ((-22.0, 3.6), 7.0, 17.0)   # raised pad on the horn side: x range, half-width, top z
BOT_PAD = ((-17.4, -4.1), 9.2, -17.7)  # raised pad on the idler side
PLUG = ((-3.6, 0.4), 9.6, -24.0)      # cable plugs on the idler side (pins at x -1.6; plug size assumed)
HORN_HOLES = [(12.5 + sx * 4.9, sy * 4.9) for sx in (-1, 1) for sy in (-1, 1)]
TOP_SCREWS = [(-16.5, 10.3), (-16.5, -10.3)]
BOT_SCREWS = [(-20.3, 10.3), (-20.3, -10.3)]

# ---- parameters -------------------------------------------------------------------------------------------------------
CLR = 0.3          # servo-to-part clearance
WALL = 3.0         # cradle wall
ARM_T = 3.5        # clevis arm thickness
ARM_R = 11.0       # clevis disc radius (keep < 12 to clear the cable plugs)
M2_CLEAR = 2.2     # M2 clearance hole (cradle screws into the case)
HORN_HOLE = 3.2    # M3 clearance: the horn's holes are 2.5 mm in the servo model, the M3 tap-drill size
YAW_WALL = 4.5     # hip yaw link walls (thicker: they take the cap screws)
PILOT = 1.7        # pilot hole for an M2 self-tapping screw
RELIEF_D = 7.0     # centre relief for the horn screw head and the idler hub
ROTOR_R = 13.0     # nothing of the holding link inside this radius beyond the covers
CRADLE_FRONT = -5.0  # cradle side walls reach this far forward (servo x); the shaft is at 12.5
YAW_CLIP_R = 22.0   # inner side of the hip yaw link stays inside this radius (yaw axes are 45.6 apart)
PILOT_M25 = 2.0    # pilot hole for an M2.5 self-tapping screw (Pi Zero mounting holes)
SHIN_TOP_R = 21.0   # shin stays inside this radius of the knee axis above the ankle cradle


def box(lo, hi, R=np.eye(3), T=None):
    """Box from corners lo/hi given in the frame (R, T) -- world if T is None."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    c = (lo + hi) / 2
    if T is not None:
        R, c = T[:3, :3], T[:3, :3] @ c + T[:3, 3]
    return dict(t="box", c=c.tolist(), R=np.asarray(R).tolist(), h=((hi - lo) / 2).tolist())


def cyl(c, axis, r, z0, z1, T=None):
    """Cylinder along ``axis`` through point c, from z0 to z1 along the axis (frame T, or world)."""
    c, axis = np.asarray(c, float), np.asarray(axis, float)
    mid = c + axis * (z0 + z1) / 2
    if T is not None:
        mid, axis = T[:3, :3] @ mid + T[:3, 3], T[:3, :3] @ axis
    return dict(t="cyl", c=mid.tolist(), a=(axis / np.linalg.norm(axis)).tolist(), r=r, h=abs(z1 - z0) / 2)


def sph(c, r):
    """Sphere at c (world)."""
    return dict(t="sph", c=list(map(float, c)), r=r)


def ell(c, radii, R=np.eye(3)):
    """Ellipsoid at c with semi-axes ``radii`` along the columns of R (world)."""
    return dict(t="ell", c=list(map(float, c)), r=list(map(float, radii)), R=np.asarray(R).tolist())


def rounded_box(lo, hi, r):
    """Box with every edge rounded to radius r, as boxes + edge cylinders + corner spheres (world)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    a, b = lo + r, hi - r
    out = []
    for i in range(3):                                   # three slabs, each full-size along one axis
        l, h = a.copy(), b.copy()
        l[i], h[i] = lo[i], hi[i]
        out.append(box(l, h))
    for i in range(3):                                   # four edge cylinders along each axis
        j, k = (i + 1) % 3, (i + 2) % 3
        axis = np.eye(3)[i]
        for cj in (a[j], b[j]):
            for ck in (a[k], b[k]):
                c = np.zeros(3)
                c[j], c[k] = cj, ck
                out.append(cyl(c, axis, r, a[i], b[i]))
    out += [sph((x, y, z), r) for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]
    return out


class Servo:
    def __init__(self, joint):
        self.T = np.array(LAYOUT["servos"][joint]["transform_mm"])

    def p(self, x, y, z):
        """Servo-frame point -> world."""
        return self.T[:3, :3] @ np.array([x, y, z], float) + self.T[:3, 3]

    def box(self, lo, hi):
        return box(lo, hi, T=self.T)

    def cyl(self, x, y, r, z0, z1):
        return cyl((x, y, 0.0), (0, 0, 1), r, z0, z1, T=self.T)

    # -- features ---------------------------------------------------------------------------------------------------
    def keepout(self):
        """Case envelope + clearance; every part touching this servo subtracts it."""
        c = CLR
        (px0, px1), pw, pz = TOP_PAD
        (bx0, bx1), bw, bz = BOT_PAD
        (gx0, gx1), gw, gz = PLUG
        return [self.box((-CASE_X - c, -CASE_Y - c, -COVER_Z - c), (CASE_X + c, CASE_Y + c, COVER_Z + c)),
                self.box((px0 - c, -pw - c, COVER_Z), (px1 + c, pw + c, pz + c)),
                self.box((bx0 - c, -bw - c, bz - c), (bx1 + c, bw + c, -COVER_Z)),
                self.box((gx0 - c, -gw - c, gz), (gx1 + c, gw + c, -COVER_Z))]

    def rotor_keepout(self, r=ROTOR_R, horn=True, idler=True):
        """Space the child's clevis arms turn in; the link holding this servo stays out of it."""
        out = []
        if horn:
            out.append(self.cyl(*SHAFT, r, COVER_Z, HORN_FACE + 20))
        if idler:
            out.append(self.cyl(*SHAFT, r, IDLER_FACE - 20, -COVER_Z))
        return out

    def cradle(self, top=True):
        """Pocket around the back of the case, screwed through the rear cover holes. Returns (solids, cuts).
        top=False leaves out the horn-side plate (and its 2 screws)."""
        c, t = CLR, WALL
        xb, xbi = -CASE_X - c - t, -CASE_X - c
        w, wo = CASE_Y + c, CASE_Y + c + t
        zt0, zt1 = TOP_PAD[2] + c, TOP_PAD[2] + c + t
        zs = zt1 if top else COVER_Z                 # how far the walls reach on the horn side
        zb0, zb1 = BOT_PAD[2] - c - t, BOT_PAD[2] - c
        xp = -11.5
        solids = []
        for s in (1, -1):
            solids.append(self.box((xb, s * w, -COVER_Z), (CRADLE_FRONT, s * wo, COVER_Z)))   # side wall
            solids.append(self.box((xb, s * w, zb0), (xp, s * wo, zs)))                       # side wall, full height
        solids += [self.box((xb, -wo, zb0), (xbi, wo, zs)),                                    # back wall
                   self.box((xb, -wo, zb0), (xp, wo, zb1))]                                    # bottom plate
        cuts = [self.cyl(x, y, M2_CLEAR / 2, zb0 - 1, -COVER_Z + 1) for x, y in BOT_SCREWS]
        if top:
            solids.append(self.box((xb, -wo, zt0), (xp, wo, zt1)))                             # top plate
            cuts += [self.cyl(x, y, M2_CLEAR / 2, COVER_Z - 1, zt1 + 1) for x, y in TOP_SCREWS]
        return solids, cuts

    def clevis(self):
        """Arm discs on the horn and the idler disc, with screw holes. Returns (solids, cuts)."""
        solids = [self.cyl(*SHAFT, ARM_R, HORN_FACE, HORN_FACE + ARM_T),
                  self.cyl(*SHAFT, ARM_R, IDLER_FACE - ARM_T, IDLER_FACE)]
        cuts = []
        for z0, z1 in ((HORN_FACE - 1, HORN_FACE + ARM_T + 1), (IDLER_FACE - ARM_T - 1, IDLER_FACE + 1)):
            cuts += [self.cyl(x, y, HORN_HOLE / 2, z0, z1) for x, y in HORN_HOLES]
            cuts.append(self.cyl(*SHAFT, RELIEF_D / 2, z0, z1))
        return solids, cuts

    def horn_cuts(self):
        """Only the horn-side holes (for a plate screwed to the horn)."""
        z0, z1 = HORN_FACE - 1, HORN_FACE + 10
        return [self.cyl(x, y, HORN_HOLE / 2, z0, z1) for x, y in HORN_HOLES] + [self.cyl(*SHAFT, RELIEF_D / 2, z0, z1)]


def chamfer_y(x, z, y0, y1, leg):
    """Cut a 45 deg chamfer with legs ``leg`` on an edge along y at (x, z)."""
    c, h = np.sqrt(0.5), leg / np.sqrt(2)
    q = box((-h, y0, -h), (h, y1, h), R=np.array([[c, 0, c], [0, 1, 0], [-c, 0, c]]))
    q["c"] = [x, (y0 + y1) / 2, z]
    return q


def part(name, link, *groups, cuts=(), clip=(), add=(), post=()):
    """(union of solids - cuts), intersected with the union of ``clip`` if given; then joined with the sub-parts
    in ``add`` (each built the same way), and last the ``post`` cuts are made through the whole thing."""
    solids, cc = [], list(cuts)
    for s, c in groups:
        solids += s
        cc += c
    out = dict(name=name, link=link, solids=solids, cuts=cc, clip=list(clip))
    if add:
        out["add"] = list(add)
    if post:
        out["post"] = list(post)
    return out


def left_leg():
    Y, R, P, K, A = (Servo("left_" + j) for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))
    parts = []

    # hip yaw link, two pieces so the roll servo can go in: a bracket (cradle for the roll servo, body hanging
    # down, + walls) and a cap on the yaw horn, held to the walls by 4 M2 screws with sunk heads
    yaw_horn_z = Y.p(*SHAFT, HORN_FACE)[2]
    cap_z0 = yaw_horn_z - 6.0
    rx0, rx1 = sorted([R.p(*SHAFT, -COVER_Z)[0], R.p(*SHAFT, COVER_Z)[0]])
    ry = R.p(*SHAFT, 0)[1]
    wi = CASE_Y + CLR                                  # inner face of the walls
    wy0, wy1 = ry - wi - YAW_WALL, ry + wi + YAW_WALL
    wall_z0 = R.p(CRADLE_FRONT, 0, 0)[2]
    walls = [box((rx0, wy0, wall_z0), (rx1, ry - wi, cap_z0)), box((rx0, ry + wi, wall_z0), (rx1, wy1, cap_z0))]
    cap = [box((rx0, wy0, cap_z0), (rx1, wy1, yaw_horn_z))]
    ys = Y.p(*SHAFT, 0)
    # the two yaw links turn next to each other: on the inner side stay inside YAW_CLIP_R of the yaw axis
    clip = [cyl(ys, (0, 0, 1), YAW_CLIP_R, -200, 200), box((ys[0] - 60, ys[1], 0), (ys[0] + 60, ys[1] + 60, 300))]
    # 45 deg chamfer on the bottom outer edge: the ankle comes up here in a deep sit
    bottom = R.p(-CASE_X - CLR - WALL, 0, 0)[2]
    c45 = np.sqrt(0.5)
    chamfer = [box((-25, -9, -9), (25, 9, 9), R=np.array([[1, 0, 0], [0, c45, -c45], [0, c45, c45]]))]
    chamfer[0]["c"] = [ys[0], ry + wi + WALL, bottom]
    spots = [(ys[0] + dx, y) for dx in (-9.0, 9.0) for y in ((wy0 + ry - wi) / 2, (wy1 + ry + wi) / 2)]
    Z = (0, 0, 1)
    cap_cuts = [cyl((x, y, 0), Z, M2_CLEAR / 2, cap_z0 - 1, yaw_horn_z + 1) for x, y in spots]
    cap_cuts += [cyl((x, y, 0), Z, 2.1, yaw_horn_z - 1.8, yaw_horn_z + 1) for x, y in spots]
    pilots = [cyl((x, y, 0), Z, PILOT / 2, cap_z0 - 9, cap_z0 + 1) for x, y in spots]
    parts.append(part("left_hip_yaw_bracket", "left_hip_yaw_link", R.cradle(), (walls, []),
                      cuts=R.keepout() + R.rotor_keepout() + chamfer + pilots, clip=clip))
    parts.append(part("left_hip_yaw_cap", "left_hip_yaw_link", (cap, []),
                      cuts=Y.horn_cuts() + Y.keepout() + cap_cuts, clip=clip))

    # hip cross: clevis on the roll servo + clevis on the pitch servo, joined in front of the pitch servo
    rs, ps = R.p(*SHAFT, 0), P.p(*SHAFT, 0)
    r_horn_x, r_idl_x = R.p(*SHAFT, HORN_FACE)[0], R.p(*SHAFT, IDLER_FACE)[0]
    p_horn_y, p_idl_y = P.p(*SHAFT, HORN_FACE)[1], P.p(*SHAFT, IDLER_FACE)[1]
    zc = ps[2]
    bridge_x0 = ps[0] + 20.0                      # stays clear of the pitch servo's front corners over its range
    bridge_x1 = r_horn_x + ARM_T
    s = [box((r_horn_x, rs[1], rs[2] - 10), (r_horn_x + ARM_T, p_horn_y, rs[2] + 10)),          # roll horn arm -> +y
         box((r_idl_x - ARM_T, rs[1] + 8, rs[2] - 4), (r_idl_x, p_horn_y, rs[2] + 9)),          # roll idler arm -> +y, above the plugs
         box((r_idl_x - ARM_T, p_horn_y - ARM_T, zc - ARM_R), (bridge_x1, p_horn_y, zc + ARM_R)),  # pitch horn plate
         box((ps[0], p_idl_y, zc - ARM_R), (bridge_x1, p_idl_y + ARM_T, zc + ARM_R)),           # pitch idler arm
         box((bridge_x0, p_horn_y - ARM_T, zc - ARM_R), (bridge_x1, p_idl_y + ARM_T, zc + ARM_R))]  # front bridge
    # upper-back corner chamfer: rises toward the hip yaw servo when the hip rolls out
    cc = [chamfer_y(r_idl_x - ARM_T, zc + ARM_R, rs[1], p_horn_y + 1, 9.0)]
    parts.append(part("left_hip_cross", "left_hip_cross", R.clevis(), P.clevis(), (s, []),
                      cuts=R.keepout() + P.keepout() + cc))

    # thigh: cradles for the pitch and knee servos + a web between them in the case layer
    y0, y1 = P.p(*SHAFT, COVER_Z)[1], P.p(*SHAFT, -COVER_Z)[1]
    y0, y1 = min(y0, y1) + CLR, max(y0, y1) - CLR
    web = [box((-42.0, y0, 113.0), (-28.0, y1, 149.0))]
    # upper-back edge chamfer on the inner (horn-side) layer: same reason as the hip cross
    p_back = P.p(-CASE_X - CLR - WALL, 0, 0)[0]
    p_top = P.p(*SHAFT, 0)[2] + CASE_Y + CLR + WALL
    cc = [chamfer_y(p_back, p_top, P.p(*SHAFT, HORN_FACE + 2)[1], y0, 10.0)]
    parts.append(part("left_thigh", "left_thigh", P.cradle(), K.cradle(), (web, []),
                      cuts=P.keepout() + K.keepout() + P.rotor_keepout() + K.rotor_keepout() + cc))

    # shin: clevis on the knee servo, arms down to a cradle for the ankle servo (body pointing up)
    ks, as_ = K.p(*SHAFT, 0), A.p(*SHAFT, 0)
    k_horn_y, k_idl_y = K.p(*SHAFT, HORN_FACE)[1], K.p(*SHAFT, IDLER_FACE)[1]
    a_horn_y = A.p(*SHAFT, HORN_FACE)[1]
    a_top = A.p(-CASE_X - CLR - WALL, 0, 0)[2]          # top of the ankle cradle's back wall
    hx = 10.0
    lo_y, hi_y = sorted([k_horn_y, k_idl_y])
    s = [box((ks[0] - hx, lo_y - ARM_T, a_top - 3), (ks[0] + hx, lo_y, ks[2])),                 # knee arm (-y side)
         box((ks[0] - hx, hi_y, as_[2] + 14), (ks[0] + hx, hi_y + ARM_T, ks[2])),                # knee arm (+y side)
         box((ks[0] - hx, a_horn_y - 1.4, as_[2] + 14), (ks[0] + hx, hi_y + ARM_T, a_top))]       # block to the cradle
    # round the top of the ankle cradle about the knee axis so it clears the thigh at both ends of the knee range
    kax = K.T[:3, 2]
    clip = [cyl(ks, kax, SHIN_TOP_R, -60, 60), box((ks[0] - 60, ks[1] - 60, 0), (ks[0] + 60, ks[1] + 60, ks[2] - SHIN_TOP_R + 2))]
    parts.append(part("left_shin", "left_shin", K.clevis(), A.cradle(), (s, []),
                      cuts=K.keepout() + A.keepout() + A.rotor_keepout(), clip=clip))

    # foot: clevis on the ankle servo + sole plate (footprint and sole height of the baseline foot, scaled)
    a_idl_y = A.p(*SHAFT, IDLER_FACE)[1]
    plate = (np.array([-67.3, 38.0, 17.5]), np.array([2.9, 91.5, 23.5]))
    s = [box((as_[0] - hx, a_horn_y, plate[1][2]), (as_[0] + hx, a_horn_y + ARM_T, as_[2])),
         box((as_[0] - hx, a_idl_y - ARM_T, plate[1][2]), (as_[0] + hx, a_idl_y, as_[2])),
         box(*plate)]
    parts.append(part("left_foot", "left_foot", A.clevis(), (s, []), cuts=A.keepout()))
    return parts


# ---- rear mount and body shell (fixed to the trunk) -------------------------------------------------------------------
# Where these can go is set by what swings past the trunk: behind the hips the thighs leave only a strip about 26 mm
# wide below the deck (they turn inward with the hip yaw), and above the deck the head comes down when the neck leans
# back. So the battery hangs in a narrow open frame on the centre line and everything else lies flat on a tray above it.
BATT = (77.3, 21.0, 41.1)       # battery space, x y z: a 2 x 18650 holder (77 x 41 x 21) standing on its long edge
FRAME_T = 2.5                   # frame and tray thickness
TRAY_Y = 32.5                   # tray half-width: a Pi Zero (65 x 30) lies across it
TRAY_BACK = -116.0              # tray rear edge, x
PI_X, PI_HOLES = -48.0, (11.5, 29.0)   # Pi Zero centre x; its mounting holes are 23 x 58 apart
PI_BOSS = 3.0                   # standoff height under the Pi
SHELL_T, SHELL_R = 2.0, 12.0    # body shell wall and outer edge radius
SHELL = ((-121.0, -37.0), (-11.0, 37.0), 216.0)   # body shell outer: (x, y) rear-right corner, front-left corner, top z
TAIL = ((26.0, 16.0, 7.0), 14.0, 25.0)            # tail: semi-axes, centre height above the tray, tilt up [deg]
SHELL_POSTS = [(-67.5, 22.0), (-67.5, -22.0)]     # posts the shell is screwed to, between the Pi and the rear boards
MOUNT_SCREWS_H = [(5.5, 160.0), (-5.5, 160.0)]    # (y, z) of the screws through the frame into the trunk's back
MOUNT_SCREWS_V = [(-22.0, 6.0), (-22.0, -6.0)]    # (x, y) of the screws through the tray into the trunk's deck


def rear_mount_screws(back_x, deck_top, r, trunk):
    """Holes for the 4 M2 screws holding the rear mount: pilots in the trunk, or clearance in the mount."""
    if trunk:
        return [cyl((0, y, z), (1, 0, 0), r, back_x - 0.1, back_x + 9.0) for y, z in MOUNT_SCREWS_H] + \
               [cyl((x, y, 0), (0, 0, 1), r, deck_top - 11.0, deck_top + 0.1) for x, y in MOUNT_SCREWS_V]
    return [cyl((0, y, z), (1, 0, 0), r, back_x - FRAME_T - 1, back_x + 1) for y, z in MOUNT_SCREWS_H] + \
           [cyl((x, y, 0), (0, 0, 1), r, deck_top - 1, deck_top + FRAME_T + 1) for x, y in MOUNT_SCREWS_V]


def rear_mount(back_x, deck_top):
    """Battery frame + electronics tray (one print), and the body shell over the tray."""
    bx, by, bz = BATT
    z1 = deck_top + 0.05                       # tray underside: just above the trunk's deck
    z2 = z1 + FRAME_T                          # tray top
    z0 = z1 - bz                               # battery space floor
    x1 = back_x - FRAME_T                      # battery space front
    x0 = x1 - bx                               # battery space rear
    hy = by / 2
    s = [box((x1, -hy, z0 - FRAME_T), (back_x, hy, z1)),                 # flange on the trunk's back
         box((x0 - FRAME_T, -hy, z0 - FRAME_T), (back_x, hy, z0)),      # floor
         box((x0 - FRAME_T, -hy, z0 - FRAME_T), (x0, hy, z1)),          # rear post
         box((TRAY_BACK, -TRAY_Y, z1), (back_x, TRAY_Y, z2)),           # tray (its middle is the frame's top beam)
         box((back_x, -13.0, z1), (-13.0, 13.0, z2))]                   # tongue over the deck: screws, and the IMU
    cuts = rear_mount_screws(back_x, deck_top, M2_CLEAR / 2, trunk=False)
    # screwdriver access through the rear post to the two screws in the flange
    cuts += [cyl((0, y, z), (1, 0, 0), 2.5, x0 - FRAME_T - 1, x0 + 1) for y, z in MOUNT_SCREWS_H]
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (PI_X + sx * PI_HOLES[0], sy * PI_HOLES[1], 0)
            s.append(cyl(c, (0, 0, 1), 2.75, z2, z2 + PI_BOSS))
            cuts.append(cyl(c, (0, 0, 1), PILOT_M25 / 2, z1 - 1, z2 + PI_BOSS + 1))
    (sx0, sy0), (sx1, sy1), top = SHELL
    post_top = top - SHELL_T
    for x, y in SHELL_POSTS:
        s.append(cyl((x, y, 0), (0, 0, 1), 3.2, z2, post_top))
        cuts.append(cyl((x, y, 0), (0, 0, 1), PILOT / 2, post_top - 10.0, post_top + 1))
    mount = part("rear_mount", "trunk", (s, cuts))

    # body shell: a rounded box over the tray, open underneath, resting on the tray's level. Its front upper edge is
    # cut back at 45 deg where the neck servo swings when the neck leans back; the opening it leaves passes the cables.
    low = z1 - 30.0
    outer = rounded_box((sx0, sy0, low), (sx1, sy1, top), SHELL_R)
    t = SHELL_T
    inner = rounded_box((sx0 + t, sy0 + t, low - 1), (sx1 - t, sy1 - t, top - t), SHELL_R - t)
    front = chamfer_y(sx1, top, sy0 - 1, sy1 + 1, 18.0)
    holes = [cyl((x, y, 0), (0, 0, 1), M2_CLEAR / 2, top - t - 1, top + 1) for x, y in SHELL_POSTS]
    # tail: a flat ellipsoid on the back wall, tipped up
    ta = np.radians(TAIL[2])
    Rt = np.array([[np.cos(ta), 0, np.sin(ta)], [0, 1, 0], [-np.sin(ta), 0, np.cos(ta)]])
    tail = dict(solids=[ell((sx0 + 1.0, 0, z1 + TAIL[1]), TAIL[0], Rt)], cuts=[],
                clip=[box((sx0 - 100, -100, z1), (sx0 + t, 100, top + 100))])
    shell = part("body_shell", "trunk", (outer, inner + [front] + holes),
                 clip=[box((sx0 - 1, sy0 - 1, z1), (sx1 + 1, sy1 + 1, top + 1))], add=[tail])
    return [mount, shell]


# ---- head (rolls on the head yaw link) ---------------------------------------------------------------------------------
# The head's outside is the original design scaled 1.3x: head_original.py cuts the original shells to fit and writes
# them as meshes. What is designed here is what goes inside: the mount for the head roll servo on the shell's rear
# floor, the mount for the mouth servo on the front deck, and the jaw drive. The original turns the jaw with a servo
# beside the head yaw servo; an STS3215 there hits the yaw servo when the head rolls, so the mouth servo stands in
# the front of the head (where the original has its computer and camera) and works the jaw through a crank and a rod.
HEAD_FLOOR = 287.0              # top of the original shell's rear floor (world z)
HEAD_DECK = 300.9               # top of the original shell's front deck, over the mouth
JAW_PIVOT = (33.93, 310.19)     # jaw axis (x, z): the original's, scaled
JAW_PLATE = 286.0               # top of the jaw's front plate
JAW_OPEN = 25.0                 # jaw travel [deg]
CRANK = (18.0, 40.0)            # crank radius, and its angle above forward with the mouth closed [deg]
LUG_PIN = (90.0, 292.0)         # rod pin on the jaw with the mouth closed (x, z)
ROLL_MOUNT_SCREWS = [(-22.0, -30.0), (-22.0, 8.0), (4.0, -30.0)]     # up through the shell floor, (x, y)
MOUTH_MOUNT_SCREWS = [(68.5, -25.0), (99.0, 9.0), (99.0, -9.0)]      # down into the deck, (x, y)
MESH_PARTS = {"head_top_shell": "head", "head_bottom_shell": "head", "head_face": "head", "head_eye": "head",
              "head_lip": "head", "jaw": "head", "jaw_pad": "head"}   # written by head_original.py


def jaw_drive(theta=0.0):
    """Crank pin and jaw pin (x, z) with the jaw opened by theta deg, and the rod length."""
    M = Servo("mouth")
    s = M.p(*SHAFT, 0)[[0, 2]]
    r, a0 = CRANK
    j = np.array(JAW_PIVOT)
    c0 = s + r * np.array([np.cos(np.radians(a0)), np.sin(np.radians(a0))])
    l0 = np.array(LUG_PIN)
    rod = np.linalg.norm(c0 - l0)
    t = np.radians(-theta)
    lug = j + np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ (l0 - j)
    # crank angle: the solution of |c - lug| = rod that continues from the closed pose
    best = None
    for a in np.radians(np.arange(a0, a0 - 181, -0.25)):
        c = s + r * np.array([np.cos(a), np.sin(a)])
        if abs(np.linalg.norm(c - lug) - rod) < 0.05:
            best = (c, np.degrees(a))
            break
    return best, lug, rod


def head_parts(HR):
    M = Servo("mouth")
    # head roll servo mount: the cradle on a base plate standing on the shell's rear floor
    rc_s, rc_c = HR.cradle(top=False)
    x0, x1 = HR.p(0, 0, BOT_PAD[2] - CLR - WALL)[0], HR.p(0, 0, COVER_Z)[0]
    y0, y1 = HR.p(-CASE_X - CLR - WALL, 0, 0)[1], HR.p(CRADLE_FRONT, 0, 0)[1]
    wall_z = HR.p(0, -CASE_Y - CLR - WALL, 0)[2]                 # underside of the cradle's lower wall
    rc_s.append(box((x0, y0, HEAD_FLOOR), (x1, y1, wall_z + 0.3)))
    rc_c += [cyl((x, y, 0), (0, 0, 1), PILOT / 2, HEAD_FLOOR - 1, wall_z + 0.3) for x, y in ROLL_MOUNT_SCREWS]
    # the shell curves in at its upper rear right: the cradle's corner there would stand 7 mm out of the head
    trim = [box((x0 - 10.0, y0 - 6.0, wall_z + 23.0), (x0 + 15.0, y0 + 7.5, wall_z + 40.0))]
    roll_mount = part("head", "head", (rc_s, rc_c), cuts=HR.keepout() + HR.rotor_keepout(idler=False) + trim)

    # mouth servo mount: the servo stands shaft-down on two legs, in a cradle around its upper end
    mc_s, mc_c = M.cradle()
    leg_top = M.p(CRADLE_FRONT - 6.0, 0, 0)[2]
    xa, xb = M.p(0, CASE_Y + CLR, 0)[0], M.p(0, CASE_Y + CLR + WALL, 0)[0]       # rear leg (smaller x)
    xc, xd = M.p(0, -CASE_Y - CLR, 0)[0], M.p(0, -CASE_Y - CLR - WALL, 0)[0]     # front leg
    mc_s += [box((xb, -COVER_Z, HEAD_DECK), (xa, COVER_Z, leg_top)), box((xc, -COVER_Z, HEAD_DECK), (xd, COVER_Z, leg_top)),
             box((xb, -30.0, HEAD_DECK), (xb + 8.0, -COVER_Z + 1, HEAD_DECK + 3.5)),      # rear foot, to the right
             box((xc, -COVER_Z, HEAD_DECK), (xd + 7.5, COVER_Z, HEAD_DECK + 3.5))]        # front foot, forward
    mc_c += [cyl((x, y, 0), (0, 0, 1), M2_CLEAR / 2, HEAD_DECK - 1, HEAD_DECK + 5) for x, y in MOUTH_MOUNT_SCREWS]
    mouth_mount = part("mouth_mount", "head", (mc_s, mc_c), cuts=M.keepout() + M.rotor_keepout())

    # jaw drive, drawn with the mouth closed: crank on the horn, rod down through the deck, lug on the jaw plate
    (c0, _), l0, rod = jaw_drive(0.0)
    s = M.p(*SHAFT, 0)
    yh = M.p(*SHAFT, HORN_FACE)[1]
    r, a0 = CRANK
    a = np.radians(a0)
    Ra = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])   # first axis along the crank
    arm = box((0.0, 0.0, -4.0), (r + 4.0, ARM_T, 4.0), R=Ra)
    arm["c"] = (np.array([s[0], yh, s[2]]) + Ra @ np.array([(r + 4.0) / 2, ARM_T / 2, 0.0])).tolist()
    crank = part("mouth_crank", "head",
                 ([M.cyl(*SHAFT, ARM_R, HORN_FACE, HORN_FACE + ARM_T), arm],
                  M.horn_cuts() + [cyl((c0[0], 0, c0[1]), (0, 1, 0), PILOT / 2, yh - 1, yh + ARM_T + 1)]))
    d = l0 - c0
    b = np.arctan2(d[1], d[0])
    Rb = np.array([[np.cos(b), 0, -np.sin(b)], [0, 1, 0], [np.sin(b), 0, np.cos(b)]])
    y_rod = yh + ARM_T + 0.5
    bar = box((0.0, 0.0, -3.5), (rod + 7.0, 3.0, 3.5), R=Rb)
    bar["c"] = (np.array([c0[0], y_rod, c0[1]]) + Rb @ np.array([rod / 2, 1.5, 0.0])).tolist()
    rod_part = part("mouth_rod", "head", ([bar], [cyl((p[0], 0, p[1]), (0, 1, 0), M2_CLEAR / 2, y_rod - 1, y_rod + 4)
                                                  for p in (c0, l0)]))
    lug = part("jaw_lug", "head", ([box((l0[0] - 5.0, yh, JAW_PLATE), (l0[0] + 5.0, yh + ARM_T, l0[1] + 4.0))],
                                   [cyl((l0[0], 0, l0[1]), (0, 1, 0), PILOT / 2, yh - 1, yh + ARM_T + 1)]))
    return [roll_mount, mouth_mount, crank, rod_part, lug]


def body():
    YL, YR, N = Servo("left_hip_yaw"), Servo("right_hip_yaw"), Servo("neck_pitch")
    HP, HY, HR = Servo("head_pitch"), Servo("head_yaw"), Servo("head_roll")
    parts = []

    # trunk: cradles for both hip yaw servos, a bridge between them, a deck over their idler side and a clevis
    # for the neck pitch servo standing on the deck
    back_x, front_x = YL.p(-CASE_X - CLR - WALL, 0, 0)[0], YL.p(CRADLE_FRONT, 0, 0)[0]
    z0, z1 = sorted([YL.p(0, 0, -COVER_Z)[2], YL.p(0, 0, COVER_Z)[2]])
    yl = YL.p(*SHAFT, 0)[1]
    inner, outer = yl - CASE_Y - CLR, yl + CASE_Y + CLR + WALL
    deck_z0 = YL.p(*SHAFT, IDLER_FACE)[2] + 0.4
    deck_z1 = deck_z0 + ARM_T
    ns = N.p(*SHAFT, 0)
    s = [box((back_x, -inner - 0.5, z0), (front_x, inner + 0.5, z1)),                                # bridge
         box((back_x, -outer, deck_z0), (YL.p(CASE_X, 0, 0)[0] - 2.0, outer, deck_z1))]              # deck
    for ya, yb in ((N.p(*SHAFT, HORN_FACE)[1], N.p(*SHAFT, HORN_FACE + ARM_T)[1]),
                   (N.p(*SHAFT, IDLER_FACE - ARM_T)[1], N.p(*SHAFT, IDLER_FACE)[1])):
        s.append(box((8.0, ya, deck_z0), (ns[0], yb, ns[2] - 2.0)))     # neck arms, kept low: the neck swings over them
    cuts = YL.keepout() + YR.keepout() + N.keepout()
    cuts += YL.rotor_keepout(r=24.5, idler=False) + YR.rotor_keepout(r=24.5, idler=False)
    # no horn-side plates on these cradles: the thighs come up there when the hips roll
    # ... and no outer side walls either, for the same reason
    lim = yl + CASE_Y + CLR
    clip = [box((-200, -lim, 0), (200, lim, 400))]
    # 45 deg chamfers on the back outer vertical edges: a thigh corner reaches there in fall recovery
    c45, h = np.sqrt(0.5), 8.0 / np.sqrt(2)
    for sy in (1, -1):
        q = box((-h, -h, z0 - 1), (h, h, deck_z1 + 1), R=np.array([[c45, -c45, 0], [c45, c45, 0], [0, 0, 1]]))
        q["c"] = [back_x, sy * lim, (z0 + deck_z1) / 2]
        cuts.append(q)
    cuts += rear_mount_screws(back_x, deck_z1, PILOT / 2, trunk=True)
    parts.append(part("trunk", "trunk", YL.cradle(top=False), YR.cradle(top=False), N.clevis(), (s, []), cuts=cuts,
                      clip=clip))
    parts += rear_mount(back_x, deck_z1)

    # neck: cradles for the neck pitch servo (body forward-up) and the head pitch servo (body down), joined by a web
    yc = COVER_Z - CLR
    web = [box((38.0, -yc, 216.0), (52.0, yc, 230.0))]
    parts.append(part("neck", "neck", N.cradle(), HP.cradle(), (web, []),
                      cuts=N.keepout() + HP.keepout() + N.rotor_keepout() + HP.rotor_keepout()))

    # neck top: clevis on the head pitch servo, arms up to a plate screwed to the head yaw horn
    hp, hyf = HP.p(*SHAFT, 0), HY.p(*SHAFT, HORN_FACE)
    hx = 10.0
    y_h, y_i = HP.p(*SHAFT, HORN_FACE)[1], HP.p(*SHAFT, IDLER_FACE)[1]
    s = [box((hp[0] - hx, y_h, hp[2]), (hp[0] + hx, y_h + ARM_T, hyf[2])),
         box((hp[0] - hx, y_i - ARM_T, hp[2]), (hp[0] + hx, y_i, hyf[2])),
         box((hp[0] - hx, y_i - ARM_T, hyf[2] - ARM_T), (hp[0] + hx, y_h + ARM_T, hyf[2]))]
    parts.append(part("neck_top", "neck_top", HP.clevis(), (s, []),
                      cuts=HY.horn_cuts() + HP.keepout() + HY.keepout()))

    # head yaw link: cradle for the head yaw servo + a plate on the head roll horn (screw it on before the
    # yaw servo goes in: the servo covers the screw heads)
    rf = HR.p(*SHAFT, HORN_FACE)
    wall_x = HY.p(0, CASE_Y + CLR, 0)[0]                 # inner face of the cradle side wall facing the roll servo
    wall_x = min(wall_x, HY.p(0, -CASE_Y - CLR, 0)[0])
    y_back = HY.p(-CASE_X - CLR - WALL, 0, 0)[1]
    zc = rf[2]
    s = [box((rf[0], y_back, zc - ARM_R), (rf[0] + ARM_T, ARM_R, zc + ARM_R)),                        # horn plate
         box((rf[0] + ARM_T, y_back, zc - ARM_R), (wall_x - WALL, -9.0, zc + ARM_R)),                 # spacer
         box((wall_x - WALL, y_back, HY.p(0, 0, COVER_Z)[2]), (wall_x, 5.0, HY.p(0, 0, -COVER_Z)[2]))]  # long side wall
    parts.append(part("head_yaw_link", "head_yaw_link", HY.cradle(), (s, []),
                      cuts=HR.horn_cuts() + HY.keepout() + HR.keepout() + HY.rotor_keepout(r=25.5, idler=False)))

    parts += head_parts(HR)
    return parts


def mirror(prim):
    M = np.diag([1.0, -1.0, 1.0])
    q = dict(prim)
    q["c"] = (M @ np.array(prim["c"])).tolist()
    if prim["t"] == "box":
        q["R"] = (M @ np.array(prim["R"]) @ M).tolist()
    else:
        q["a"] = (M @ np.array(prim["a"])).tolist()
    return q


def main():
    left = left_leg()
    right = [dict(name=p["name"].replace("left", "right"), link=p["link"].replace("left", "right"),
                  solids=[mirror(x) for x in p["solids"]], cuts=[mirror(x) for x in p["cuts"]],
                  clip=[mirror(x) for x in p["clip"]]) for p in left]
    parts = body() + left + right
    out = HERE / "build"
    out.mkdir(exist_ok=True)
    (out / "parts.json").write_text(json.dumps(dict(version="v0", parts=parts), indent=1))
    (HERE / "stl").mkdir(exist_ok=True)
    manifest = {p["name"]: p["link"] for p in parts}
    manifest.update(MESH_PARTS)
    (HERE / "stl" / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(parts)} parts -> {out / 'parts.json'}")


if __name__ == "__main__":
    main()
