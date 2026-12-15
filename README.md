# Fin-ray gripper: pick the fingers, plan the grasp, read the force

Our gripper has four soft TPU fin-ray fingers in a cross, closed together by one screw-driven rack.
Removing two opposite fingers turns it into a 2-finger gripper. The project works in four
stages: choose the fingers (1), plan grasps and check them in simulation (2), pick the best grasp and set the grip
force, tested on the real gripper (3), and, as an addition, read the grip force from a camera (4). It uses our own dataset of **31 everyday objects** (`final_data/`, kept on our computers, not in this repository): each one filmed
on a square board, weighed, tried with the real gripper with 2 and with 4 fingers, and squeezed by a
finger with markers above a tactile force sensor.

| stage | notebook | question | result |
|---|---|---|---|
| 1 | [`stage1_gripper/code/robobrain_gripper_eval.ipynb`](stage1_gripper/code/robobrain_gripper_eval.ipynb) | 2 or 4 fingers for this object? | RoboBrain 2.5 (`BAAI/RoboBrain2.5-4B`, zero-shot) sees one photo of the object, its measured weight and a description of the gripper, and answers 2 fingers, 4 fingers or neither: its answer is a gripper that really holds the object for **24 of 31** objects (77.4%). It chooses 4 fingers for 28 of them, so it scores the same as always choosing 4 fingers |
| 2.0 | [`stage2_grasp/stage2_0_objects_from_video.ipynb`](stage2_grasp/stage2_0_objects_from_video.ipynb) | what is the object, in 3D and in metres? | 35 photos per video → VGGT → the object cut out of its scene and closed into a mesh; the board ties every scene to one real size (0.7% median disagreement between scenes), and the paperback comes out within 1% of its size |
| 2.1 | [`stage2_grasp/stage2_1_vggt_pointcloud.ipynb`](stage2_grasp/stage2_1_vggt_pointcloud.ipynb) | the scene in 3D, from photos only | VGGT-1B (Meta) turns 30 of each video's 35 photos into a coloured point cloud of the whole scene (`cloud.ply`, 0.7 to 3.5 million points), on an RTX 4070 SUPER; stage 2.0 then finds the board in it and cuts the object out |
| 2.2 | [`stage2_grasp/stage2_2_get_grasps.ipynb`](stage2_grasp/stage2_2_get_grasps.ipynb) | where should the gripper grasp? | every GraspGenX grasp closed on the gripper's CAD and checked against the table: the 2-finger planner gives a usable grasp for **23 of 31** objects, our 4-finger planner (two pinches at 90° + a width check) for **9**, GraspGenX's own 4-finger box for none |
| 2.3 | [`stage2_grasp/stage2_3_check_in_simulation.ipynb`](stage2_grasp/stage2_3_check_in_simulation.ipynb) | will the grasp hold? | PyBullet with fingers that bend like the printed ones (hinged at the ribs, springs from a beam model of the TPU finger), friction fitted to the bench (8% error), the objects' real weights: 4 fingers hold **31%** of the tested grasps (19 of 31 objects), 2 fingers **23%** (15 objects); the simulation agrees with the real gripper on 22 (4 fingers) and 21 (2 fingers) of 31 objects |
| 3.0 | [`stage3_force/stage3_0_pick_best_grasp.ipynb`](stage3_force/stage3_0_pick_best_grasp.ipynb) | which of the top 10 grasps? | RoboBrain 2.5 sees each object's top-10 grasps (`top10_grasps/`) with its own stage 1 notes on material, friction, shape and weight, and picks the grasp most likely to hold; with the gripper stage 1 chose, its pick holds in simulation for **12 of 31** objects (38.7%), against 10 for GraspGen-X's top grasp and 18 where any of the 10 holds |
| 3.1 | [`stage3_force/stage3_1_pointnet_weight.ipynb`](stage3_force/stage3_1_pointnet_weight.ipynb) | what does the object weigh, from its point cloud? | a PointNet with size features predicts the object's density, so weight = density × hull volume; trained on 44 YCB objects (written for the lab server, where it ran). Within a factor of 2 for **73%** of the YCB objects in cross-validation, and for **12 of 31** of our objects (39%; within a factor of 3 for 18; always answering 54 g: 20). Its weights, copied to `results/3.1_pointnet_weight/pointnet_weight_predictions.csv`, set the target force of stage 3.2 |
| 3.2 | [`stage3_force/stage3_2_target_force_hardware_test.ipynb`](stage3_force/stage3_2_target_force_hardware_test.ipynb) | how hard should it squeeze, and does that lift the object? | the target force per finger is the PointNet weight × g (F = m g): 0.70 N for the median object, at most 4.3 N. Hardware test on the real gripper: closed until the tactile sensor read the target force, it lifted **3 of 3** objects (marker, tape roll, duster; three photos) |
| 4 | [`stage4_force_estimation/stage4_force_model.ipynb`](stage4_force_estimation/stage4_force_model.ipynb) | can a camera read the squeeze, in place of the sensor? | a two-part ResNet-18 (three training runs averaged) reads the grip force from a camera image of the finger: **0.81 N** mean error on objects it never saw (1.78 N for always guessing the average), 72% of frames within 1 N. Its last step replays a stop rule on the recordings with the target forces of stage 3.2: the squeeze ends at **1.4 N** on average instead of 4.9 N, and the stop is good in 14 of 34 squeezes. This stop has not run on the real gripper yet |

## Layout

```
in this repository
stage1_gripper/           code/robobrain_gripper_eval.ipynb     results/robobrain_stage1_results.csv (RoboBrain's answers),
                                                                robobrain_accuracy.png
stage2_grasp/             stage2_0_objects_from_video.ipynb     results/2.0_objects_from_video/
                          stage2_1_vggt_pointcloud.ipynb        results/2.1_vggt_pointcloud/  (the point-cloud collage)
                          stage2_2_get_grasps.ipynb             results/2.2_get_grasps/
                          stage2_3_check_in_simulation.ipynb    results/2.3_check_in_simulation/  (videos/: the simulation videos)
stage3_force/             stage3_0_pick_best_grasp.ipynb        results/3.0_pick_best_grasp/  (RoboBrain's grasp picks)
                          stage3_1_pointnet_weight.ipynb        results/3.1_pointnet_weight/  (the weights it predicts)
                          stage3_2_target_force_hardware_test.ipynb
                                                                results/3.2_target_force_hardware_test/  (target forces, the hardware test)
stage4_force_estimation/  stage4_force_model.ipynb              results/  (model/, the force model's weights, is kept locally)

kept on our computers, not in git (the notebooks read them)
final_data/               the dataset (see below)
data/gripper/             the gripper: its CAD (body, clamp and finger as STL files), the bench tests and the finger
                          model (read by stages 2.2 and 2.3), and the patch that lets GraspGenX run on a Mac
GraspGenX/                NVIDIA's grasp planner, an upstream clone
```

Every notebook is saved with its outputs, so its results can be read here without the dataset; running a notebook again
needs `final_data/` (and `data/gripper/` for stages 2.2 and 2.3). The stage 2, 3.2 and 4 notebooks explain each step in plain words, then run the code and show its plots right
after it. With `RECOMPUTE = False` (the default) a stage 2 or stage 4 notebook loads the saved results from `final_data/` and the
`results/` folders and finishes in a minute or two. With `RECOMPUTE = True` it redoes everything
from the raw data. The stage 1, 2.1 and 3.0 notebooks ran on a GPU machine (see [Stage 1](#stage-1-robobrain-25)), and the PointNet weight notebook (3.1) on the lab server: these four show their saved outputs and are not re-run here.

| notebook | kernel / conda env | main packages | recompute time |
|---|---|---|---|
| stage 1 | `python3` on an NVIDIA GPU | transformers 4.57.1, bitsandbytes, qwen-vl-utils (RoboBrain2.5-4B in 4-bit, ~3 GB of GPU memory) | run on an RTX 4070 SUPER |
| stage 2.0 | `python3` (base) | OpenCV, scikit-learn, scikit-image, trimesh | ~15 min (VGGT is stage 2.1) |
| stage 2.1 | `python3` on an NVIDIA GPU (12 GB or more) | VGGT (`facebookresearch/vggt`, VGGT-1B), torch, trimesh, scipy | run on an RTX 4070 SUPER |
| stage 2.2 | `graspgenx` | GraspGenX (CPU only: MPS gives wrong numbers), trimesh, python-fcl | ~4 min |
| stage 2.3 | `graspgenx` | pybullet, GraspGenX, trimesh, python-fcl, scikit-image | ~40 min (planning, grasp tests, videos) |
| stage 3.0 | `python3` on an NVIDIA GPU | transformers 4.57.1, bitsandbytes, qwen-vl-utils (RoboBrain2.5-4B in 4-bit) | run on an RTX 4070 SUPER |
| stage 3.1 | `python3` on an NVIDIA GPU | torch, trimesh, scipy, scikit-learn, OpenCV; downloads the YCB models | run on the lab server (5-fold cross-validation and the final model, 200 epochs each) |
| stage 3.2 | `python3` (base) | pandas, OpenCV, matplotlib | a few seconds |
| stage 4 | `python3` (base) | torch + torchvision (MPS), OpenCV | ~2 h (reading the recordings, three training runs per group of objects, the final model) |

Run the notebooks in this order the first time: 2.0's step 1 (the photos), 2.1 on a GPU (VGGT's clouds), the rest of
2.0, then 2.2 → 2.3 → 3.0 (on a GPU); 3.1 (on a GPU), then 3.2; and stage 4 on its own (its last step reads the target forces saved by 3.2). Stage 2.2 reads stage 1's
answers from `stage1_gripper/results/robobrain_stage1_results.csv`. GraspGenX pins numpy 1.26.4, so it gets its
own environment. To set up GraspGenX:

```bash
git clone https://github.com/NVlabs/GraspGenX.git
cd GraspGenX && git apply ../data/gripper/graspgenx-mac-device.patch && pip install -e .
```

## The dataset (`final_data/`, kept locally)

| folder | what | made by |
|---|---|---|
| `stage1_raw/` | photos of the objects on the kitchen scale | the team |
| `stage1_final/` | `stage1_ground_truth.csv`: did the real gripper hold each object with 2 fingers / with 4? `stage1_object_weights.csv`: the weights. `images/`: one photo per object, the photo RoboBrain is shown (listed with each object's weight in `images.csv`) | the team |
| `stage2_raw/` | one phone video per object (31), and `images/<object>/1.png … 35.png`, the photos VGGT (stage 2.1) was run on | the team; stage 2.0 |
| `stage2_final/` | `pointcloud/<object>/`: `cloud.ply` (VGGT's scene), `object.ply` (the object cut out, in metres), `mesh.obj` (solid), `grasps.npz` (planned grasps); `board/` (the board measured in every scene), `objects.csv`, `summary.csv` (VGGT's log), `top10_grasps/<object>/<n>_fingers/` (the up to 10 grasps clear of the table that stage 2.3 tests: pose, contact points, and an image per grasp with the object's photo, for asking an LLM; `index.csv` lists them with the simulation's outcome), `simulation/` (planned grasps, collision shapes, the gripper's URDFs) | stages 2.1 (VGGT), 2.0, 2.2, 2.3 (`top10_grasps/` is read by 3.0) |
| `stage3_raw/` | `hardware_test/`: three phone photos of the hardware test of 13 December (the gripper holding the lifted object in front of the screen that shows the sensor reading) | the team |
| `stage4_raw/` | 27 screen recordings: the gripper camera and the tactile sensor app, side by side | the team |
| `stage4_final/` | one row per video frame (`frames.csv`: sensor grid, force, markers), the finger crops the model reads, and the saved predictions | stage 4 |

The dataset is kept on our computers and is not in git.

## Stage 1: RoboBrain 2.5

`stage1_gripper/code/robobrain_gripper_eval.ipynb` asks RoboBrain 2.5 (`BAAI/RoboBrain2.5-4B`, no fine-tuning) to
choose the configuration for each object. For every object it gets one photo (`final_data/stage1_final/images/`),
the measured weight and a description of the gripper (its opening, finger size, measured grip forces), and answers
`parallel_2f`, `multi_4f` or `none` with its reasons. The answer counts as correct when the real gripper held the
object with that configuration (`stage1_ground_truth.csv`), or for `none` when it held it with neither.
To run it again, put `images/` (or a zip of it), `stage1_object_weights.csv` and `stage1_ground_truth.csv` next to
the notebook on a GPU machine; it writes `robobrain_outputs/robobrain_stage1_results.csv`, saved here in
`stage1_gripper/results/`.

| ground truth | objects | RoboBrain correct |
|---|---|---|
| both configurations hold it | 18 | 18 |
| only 4 fingers | 6 | 5 (wrong: the pliers, sent to 2 fingers) |
| only 2 fingers | 5 | 1 (the paint brush; the book, both container photos and the duster went to 4 fingers) |
| neither | 2 | 0 (it never answers `none`: the mirror ball and the plate went to 4 fingers) |
| **all** | **31** | **24 (77.4%)**; always 4 fingers: 24 (77.4%), always 2 fingers: 23 (74.2%) |

Its confidence is 0.80 to 0.95 for every answer and no higher when it is right.

## Stage 3.0: RoboBrain picks the grasp

`stage3_force/stage3_0_pick_best_grasp.ipynb` gives RoboBrain 2.5 (the same model as stage 1, 4-bit), for each
object and gripper, the overview image of its up to 10 grasps (`top10_grasps/<object>/<n>_fingers/all_grasps.png`),
its own stage 1 notes (object, shape, material, friction, size) with the measured weight, the gripper description, and
a table of the candidates (GraspGenX score, approach angle, contact heights, finger span, the planner's check). It
answers with the grasp most likely to hold and a ranking. Whether each grasp held in stage 2.3's simulation
(`index.csv`) is never shown to it; it is only used to score the pick. Like stage 1, it ran on a GPU machine with
`top10_grasps.zip` and `robobrain_outputs/robobrain_stage1_results.csv` next to it. Its results are in
`stage3_force/results/3.0_pick_best_grasp/`: `robobrain_best_grasps.csv` (the pick for each object with the
gripper stage 1 chose, its simulation outcome, GraspGenX's top grasp's outcome and the pose to send to the robot),
`robobrain_vs_graspgenx.csv` (the scores below, for both grippers too) and `robobrain_chosen_grasps.png`.

| with stage 1's gripper (31 objects) | grasp held in simulation |
|---|---|
| RoboBrain's pick | **12 (38.7%)** |
| GraspGenX's top-scored grasp | 10 (32.3%) |
| a random one of the candidates (expected) | 10.6 (34.1%) |
| at least one of the candidates (the best any picker can do) | 18 (58.1%) |

Over all 62 lists (both grippers) its pick holds in 30.6%, GraspGenX's top grasp in 27.4% and a random one in 30.0%.
It picks GraspGenX's top grasp in 40 of the 62 lists, so most of its gain is a few objects: it finds a grasp that holds
where the top one fails for the 2-finger flat acrylic X and the 4-finger cardboard cone and wooden triangle, and loses
the 2-finger marker. Its confidence is 0.80 to 0.90 for each of the 31 final picks, held or not.
