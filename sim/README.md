# Simulated demonstrations for weight sorting (Isaac Sim)

Generates pick and place demonstrations of the stacked-box task, to be mixed with real
recordings. Scene, robot, lightbox and cameras come from NVIDIA's
[Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop)
(Apache-2.0). The motions are scripted (IK plus straight-line approaches), not teleoperated.

## Task modelled

- Four transparent round boxes stacked on a 3 cm riser. Each box is a body (diameter 5.8 cm,
  height 1.9 cm) with a lid on top (diameter 6.5 cm, height 1.1 cm); not measured, see `layout.BoxSpec`. Two boxes weigh 30 g and two
  weigh 50 g; the stack order is random per session.
- The stack centre is 20 cm in front of the front edge of the robot base, straight ahead. The
  place zones are shifted 10 cm to each side (left is the robot's left).
- Per box:
  - Pick: rest, then a side approach tilted about 17 deg down with wrist roll about 90 deg (as
    in the E033 teleoperated demos), grip the body, lift.
  - Program move to the real weighing pose. This move is not recorded, and the weighing itself
    is not simulated.
  - Place: heavy boxes go right, light boxes left, two high, then back to rest.
- Dataset: LeRobot v3.0 at 30 fps.
  - `action` and `observation.state`: the 6 joints in real units (deg, gripper 0-100).
  - Cameras: `observation.images.front` (the workshop's top-left external camera) and
    `observation.images.wrist`, both 640x480.
  - Tasks: `Pick up the object`, `Place the object in the left bin`,
    `Place the object in the right bin`, the same strings as the real data.

## Layout

| Path | What |
| --- | --- |
| `weight_sort_sim/layout.py` | Task geometry in the URDF `base_link` frame |
| `weight_sort_sim/kinematics.py` | FK/IK from the repo URDF, the USD-model variant, real/sim unit conversion |
| `weight_sort_sim/planner.py` | Pick / place joint trajectories |
| `weight_sort_sim/box_usda.py` | Box asset (rigid body, two cylinders, clear material) |
| `weight_sort_sim/isaac_env.py` | Isaac Lab env cfg on top of the workshop task env, scene helpers |
| `scripts/generate_demos.py` | Runs sessions in Isaac Sim and writes the dataset |
| `scripts/preview_plan.py` | Stick-figure MP4 of one session, no Isaac Sim needed |
| `tests/` | Tests of everything that runs without Isaac Sim |

## Without a GPU

```bash
uv run --no-config --no-project --python 3.12 --with numpy --with pytest \
  python -m pytest sim/tests --noconftest --rootdir sim
uv run --no-config --no-project --python 3.12 --with numpy --with matplotlib \
  python sim/scripts/preview_plan.py --out outputs/sim_preview/session.mp4 --seed 0
```

## On Brev (Isaac Sim)

Isaac Sim needs an RTX GPU with RT cores. A100 and H100 do not work. The workshop was tested on
RTX 6000 Pro, RTX 5090 and RTX 6000 Ada.

1. On your machine, run `brev login`, then create an instance with an RTX GPU and open a shell.
2. Clone the workshop and this repo, then start the workshop's Isaac Lab container
   (`nvcr.io/nvidia/isaac-lab:2.3.2`). Follow the workshop README. The USD files are in Git LFS,
   so run `git lfs pull` there. Mount this repo into the container.
3. Inside the container, install the workshop package (as its README does), then put this repo
   on the path for the LeRobot dataset writer:
   `pip install -e /path/to/Lerobot --no-deps` and install any dependency that is missing.
4. Do a short check run first:

   ```bash
   ./isaaclab.sh -p /path/to/Lerobot/sim/scripts/generate_demos.py --headless --enable_cameras \
       --sessions 1 --seed 0 --out_dir /path/to/Lerobot/outputs/sim_weight_sort
   ```

   Then look at the videos in `<run>/dataset/videos/` and at `<run>/generation.json`.

## Check before generating many sessions

The planning code is tested. The Isaac Sim part has not run yet: it was written without access
to an RTX machine. Check these on the first run:

1. **Gripper mapping.** Real gripper 0-100 is mapped to the USD jaw range -10..100 deg linearly,
   as the workshop does. `generation.json` logs `jaw_holding_real` after each pick. On the real
   robot, the E033 demos held at about 28-32. If sim differs a lot, the mapping or the box width
   is off.
2. **Table height.** The real rest pose puts the TCP 1.6 cm below the base bottom, and the real
   release points come out slightly below zero. Either the table under the boxes is not at the
   base bottom, or the calibration is offset by a few cm. Measure the stack height relative to
   the base on the real setup.
3. **Weighing pose next to the left stack.** At the weighing pose (orange_robot), the TCP is at
   x 0.26, y 0.165, z 0.067 m in the base frame. The left zone is centred at y 0.10.
   - Footprints: the held box (radius 3.5 cm) and a box on the left stack overlap by about 5 mm.
   - Height: when the left stack is two high, the held box's bottom is level with that stack's
     top.
   - Result: any box weighed after both light boxes are placed can hit the left stack. Fix it by
     moving the weighing pose, or by moving the zones further out or forward.
4. **Riser footprint.** The riser is assumed to be 8 x 8 cm.
5. **Camera.** The external camera is the workshop's mount. Compare a frame with the real camera
   on the day.

## Mixing with real data

The real datasets store 124 columns in `observation.state`, including the force and telemetry
values; the simulated data has only the 6 joint positions. Before training on both, reduce the
real state to the 6 `*.pos` columns, or add the same columns to the simulated data.
