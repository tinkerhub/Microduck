# STS3215 build: skeleton v0

Fit-test skeleton for the whole robot, built around the 1.3× joint layout, plus the MuJoCo model generated from it.
The trunk also carries a rear mount for the battery and electronics and a body shell over it. The head's outside is
the original head scaled 1.3×, cut to fit, around our own servo mounts and jaw drive.
The parts are blocky on purpose: they exist to check servo fit, screw positions, range of motion and mass before
any shaping. The body cover is a plain rounded box with a tail.

| File | What it is |
|---|---|
| `layout.json` | Joint frames, design ranges, servo poses, payload estimates (mm, Z up, +X forward) |
| `parts.py` | Defines each part as boxes and cylinders minus holes and servo keep-outs. Edit parameters here |
| `fusion_build.py` | Fusion script: builds the parts into the open design (component `parts_v0`) and exports `stl/` |
| `check_rom.py` | Collision check of all parts and servos over the joint ranges (exact mesh collision) |
| `build_mjcf.py` | Generates the MuJoCo model in `sim/sts3215/` from `layout.json` and `stl/` |
| `head_original.py` | Scales the original head parts 1.3×, cuts them to fit our servos and mounts, writes them to `stl/` |
| `stl/` | Exported parts at the zero pose, in world coordinates (re-orient for printing), the servo, `manifest.json` |

## Regenerate

```bash
uv run python cad/sts3215/parts.py
```

Run `fusion_build.py` in Fusion with `microduck_sts3215` open. It replaces `parts_v0`, so hand edits to those bodies
are lost. Then cut the head shells around the parts it exported:

```bash
cd cad/sts3215 && uv run --with manifold3d --with scipy --with rtree --with networkx python head_original.py
```

Then:

```bash
uv run --with python-fcl python cad/sts3215/check_rom.py
```

```bash
uv run python cad/sts3215/build_mjcf.py --servo 19kg
```

That writes `robot.xml` (viewer and smoke test) and `robot_walk.xml` (training: soles-only collisions, no
actuators). For training, also convert it to USD; see [`rl/README.md`](../../rl/README.md).

```bash
uv run python sim/sts3215/smoke_test.py
```

To look at the model, open the MuJoCo viewer. Use plain `python`, not `mjpython`, which crashes here on MuJoCo 4.0.1:

```bash
uv run python -m mujoco.viewer --mjcf=sim/sts3215/scene.xml
```

In the viewer's Simulation panel, set Key to 1 (`stand`), click Load key, then press Space to run.

## Parts (23 generated + 7 head meshes)

| Link | Parts | Holds |
|---|---|---|
| trunk | `trunk` | both hip yaw servos; clevis for the neck pitch servo |
| trunk | `rear_mount` (4 × M2 into the trunk) | 2 × 18650 holder in an open frame behind the hips; tray above it for a Pi Zero 2 W (4 standoffs), the servo bus adapter, the 5 V converter and the IMU |
| trunk | `body_shell` (2 × M2 into posts on the tray) | — (cover over the tray) |
| hip yaw link ×2 | `*_hip_yaw_bracket` + `*_hip_yaw_cap` (4 × M2) | hip roll servo |
| hip cross ×2 | `*_hip_cross` | — (clevis on roll and pitch) |
| thigh ×2 | `*_thigh` | hip pitch and knee servos |
| shin ×2 | `*_shin` | ankle servo |
| foot ×2 | `*_foot` | — (plus a 3 mm sole pad) |
| neck | `neck` | neck pitch and head pitch servos |
| neck top | `neck_top` | — (clevis on head pitch, plate on the head yaw horn) |
| head yaw link | `head_yaw_link` | head yaw servo; plate on the head roll horn |
| head | `head` (3 × M2 up through the shell floor) | head roll servo, on a base plate on the shell's rear floor |
| head | `mouth_mount` (3 × M2 into the shell's front deck) | mouth servo, standing shaft-down in the front of the head |
| head | `mouth_crank`, `mouth_rod`, `jaw_lug` | — (jaw drive: crank on the mouth servo, rod through the deck, lug on the jaw) |
| head | `head_top_shell`, `head_bottom_shell`, `head_face`, `head_eye`, `head_lip` (meshes) | — (the original head's shells, face, eye ring and upper lip) |
| head | `jaw`, `jaw_pad` (meshes) | — (the original jaw and its soft pad; fixed in the simulation) |

Joints are clevises screwed to both the horn and the idler disc (4 × M3 each, no separate bearings), except the
hip yaw, head yaw and head roll, which are horn-only. Servos sit in cradles around the back of the case, screwed
through the cover holes (M2 self-tapping). The cable connectors on the idler side are left clear.

Where the rear mount and shell can go is set by what swings past the trunk. Behind the hips the thighs turn inward
with the hip yaw and leave a strip about 26 mm wide, so the battery holder stands on edge on the centre line. Above
the deck the head comes down when the neck leans back, so everything else lies flat and the neck's backward range is
45° (the original design's 60° would put the head into the shell).

The head is the original design scaled 1.3× (160 mm long, 119 mm wide, 77 mm tall), under its CC BY-NC-SA licence
(see [`../README.md`](../README.md)). Its shells are meshes, so fitting them means cutting: `head_original.py` removes
the inner ribs that are in the way of our servos and mounts and of the head yaw servo and neck bracket as the head
rolls and turns, widens the neck opening underneath for the same reason, and drills the mounts' screw holes. The
original's inner motor frame is not used.

The original turns the jaw with a servo beside the head yaw servo. An STS3215 there hits the yaw servo once the head
rolls about 10°, so the mouth servo stands in the front of the head, where the original has its computer and camera,
and works the jaw through an 18 mm crank and a 31.6 mm rod: 90° of servo travel opens the jaw 25°. The mouth servo's
feet sit where the head comes down on the neck, so the head pitch range is ±45°, and the neck leans back 40°.

Printed volume is 559 cm³ in total. At ~0.75 g/cm³ (PLA, ~60 % fill) that is about 420 g; the thin shells print
solid, which the model allows for with 75 g extra on the head. The head is the heaviest link, 364 g with its two
servos: the scaled shells are 2.6 mm thick.

## Status

`check_rom.py` passes. That covers every joint swept alone over its design range, plus recorded walking, turning,
sidestepping, sit-stand and fall-recovery motions, with at least 0.7 mm between parts. The neighbouring-joint grids
still collide at full-range corners that no motion uses.

The rear mount, body shell and head were checked against the single-joint sweeps and the trained policies' walking
(forward, backward, sideways, turning), not yet against the sit-stand and fall-recovery motions.

| Joint | Design range (left; right is negated) |
|---|---|
| hip yaw | ±30° |
| hip roll | ±25° |
| hip pitch | −90° to +40° |
| knee | −75° to +80° |
| ankle | −40° to +90° |
| neck pitch | −90° to +40° |
| head pitch | −45° to +45° |
| head yaw | ±90° |
| head roll | ±25° |

The model weighs 1.50 kg (15 servos 825 g, printed parts ~420 g, payload estimates 260 g). `smoke_test.py` passes for
both servo versions. It holds the stand pose, survives a 10 mm drop, and crouches 45 mm and rises again under
position control. Peak torque in a 2 s crouch is 56 % of stall at the knees (19 kg servo) and 50 % (30 kg).

## Still open

- **Untested on hardware.** Horn screw holes (M3 clearance) and the cable-plug zone are unverified. Print one
  clevis and one cradle and check them on a real servo before printing the set.
- **Upper body unfinished.** Cable routing is not designed, and the head has no camera or speaker mounts. In the
  head, the jaw drive is checked for travel and for room inside the shells, not for strength or play; the lug is
  only placed on the jaw, with no fixing designed; the roll servo mount's rear right corner stands 4 mm out through
  the shell; and the mounts' screws go into 2.6 mm of shell. On the
  rear mount only the Pi Zero has its own fixing; the servo bus adapter, converter and IMU have space on the tray but
  no holes yet (their boards aren't chosen).
- **Sim servo constants are starting values in `robot.xml`.** The training model uses Rhoban BAM's identified
  STS3215 (one servo on a pendulum bench); a step-response measurement on our own servos would confirm it.
- **Unfinished geometry.** No fillets or lightening; the foot plate is solid 6 mm.
