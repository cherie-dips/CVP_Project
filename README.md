# Fin-ray gripper: pick the fingers, plan the grasp, read the force

Our gripper has four soft TPU fin-ray fingers in a cross, closed together by one screw-driven rack.
Removing two opposite fingers turns it into a 2-finger gripper. The project answers three questions
for it, one stage each, and every stage is one notebook.

| stage | notebook | question | result |
|---|---|---|---|
| 1 | [`stage1_gripper/stage1_pick_gripper.ipynb`](stage1_gripper/stage1_pick_gripper.ipynb) | 2 or 4 fingers for this object? | a fine-tuned vision-language model (Qwen3-VL-2B + LoRA) picks right **94.6%** of the time (balanced accuracy, 362 test objects) and finds **16 of 16** objects that need 4 fingers among 50 real scans |
| 2.1 | [`stage2_grasp/stage2_1_get_grasps.ipynb`](stage2_grasp/stage2_1_get_grasps.ipynb) | where should the gripper grasp? | 4-finger grasps built from two GraspGenX 2-finger pinches at 90° and a width check: **46%** of the top-10 grasps close validly on the gripper's CAD (0% before), and 15 of 16 objects get a valid grasp. With stage 1's picks, **88%** of the 50 real scans get a valid grasp |
| 2.2 | [`stage2_grasp/stage2_2_check_in_simulation.ipynb`](stage2_grasp/stage2_2_check_in_simulation.ipynb) | will the grasp hold? | PyBullet with a bending finger (base held in the clamp, contact side bends and wraps like the beam model of the TPU finger), squeezing 2× the bench force, friction fitted to the bench pull-out tests (9% error): on six light objects **58%** of 4-finger and **23%** of 2-finger grasps survive a 15 cm lift and a shake. Two fingers pinch with the soft fingertips and lose the object |
| 3 | [`stage3_force/stage3_force_model.ipynb`](stage3_force/stage3_force_model.ipynb) | how hard is it squeezing? | a two-part ResNet-18 (three training runs averaged) reads the grip force from a camera image of the finger: **0.94 N** mean error on unseen objects (1.74 N for always guessing the average, 1.56 N for frozen DINOv2 + ridge), 70% of frames within 1 N |

The full write-up is [`report/report.pdf`](report/report.pdf), 10 pages.

**Stage 3 data.** One highlighter recording (clip 6) is left out: its sensor read 0 N throughout although the finger clearly squeezed the object.

## Layout

```
stage1_gripper/   stage1_pick_gripper.ipynb      results/  adapter/ (the fine-tuned LoRA weights)
stage2_grasp/     stage2_1_get_grasps.ipynb      results/  (videos/ holds the simulation videos)
                  stage2_2_check_in_simulation.ipynb
stage3_force/     stage3_force_model.ipynb       results/
report/           report.pdf, report.html, figures/
data/             inputs and saved intermediate files (not in git, see below)
GraspGenX/        NVIDIA's grasp planner, an upstream clone (not in git)
```

Each notebook explains each step in plain words, then runs the code and shows its plots right
after it. With `RECOMPUTE = False` (the default) it loads the saved results from `data/` and the
`results/` folders and finishes in under a minute. With `RECOMPUTE = True` it redoes everything
from the raw data:

| stage | recompute time |
|---|---|
| stage 1 | ~2 h (rendering, VLM scoring, LoRA training) |
| stage 2.1 | ~15 min |
| stage 2.2 | ~1 h (beam model, friction fit, grasp tests, videos) |
| stage 3 | ~2.5 h (three training runs per held-out object) |

## Running

| notebook | Jupyter kernel / conda env | main packages |
|---|---|---|
| stage 1 | `mlxvlm` | mlx-vlm (Qwen3-VL-2B-Instruct-4bit), trimesh, usd-core |
| stage 2.1, 2.2 | `graspgenx` | GraspGenX (CPU only: MPS gives wrong numbers), pybullet, trimesh, python-fcl, usd-core, scikit-image |
| stage 3 | `python3` (base) | torch + torchvision (MPS), opencv, scikit-learn |

GraspGenX and MLX cannot share an environment, because GraspGenX pins numpy 1.26.4. To set up
GraspGenX:

```bash
git clone https://github.com/NVlabs/GraspGenX.git
cd GraspGenX && git apply ../data/gripper/graspgenx-mac-device.patch && pip install -e .
```

## Data (`data/`, kept locally)

| folder | what | used by |
|---|---|---|
| `gripper/` | the CAD (`body.stl`, `clamp.stl`, `finger.stl`), GraspGenX's gripper boxes (`params_*.json`), the bench tests (`bench_tests.json`), the finger's beam model (`finray_stiffness.json`) and the bending finger fitted to it (`finray_chain.json`) | 2.1, 2.2 |
| `objaverse/` | Objaverse meshes with real-world scales and names (1,446 used in stage 1, 8 in stage 2.2) | 1, 2.2 |
| `object_views/` | the three grey views of each object that the stage-1 model sees | 1 |
| `ycb/`, `gso/` | the 50 real scanned objects: 26 YCB meshes and 24 Google Scanned Objects (USD) | 1, 2.1 |
| `grasp_eval/` | every planned grasp and its check, per object | 2.1 |
| `sim/` | the 8 simulation objects, their planned grasps and the gripper URDFs | 2.2 |
| `force_sensor/` | 10 screen recordings of the gripper camera and the tactile sensor, plus the frame table and saved predictions | 3 |
