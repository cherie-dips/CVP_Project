# Vision-based grasping with a reconfigurable fin-ray gripper

Our gripper has four soft fin-ray fingers that one screw closes together. Removing two opposite fingers turns it
into a 2-finger gripper. For each new object, this project decides from camera images which fingers to use, where
to grasp and how hard to squeeze. It is tested on 31 everyday objects.

**Project site:** https://cherie-dips.github.io/CVP_Project/

<p align="center"><img src="figures/pipeline.png" width="900"></p>

Each box in the diagram is one step with its inputs (green). The arrows name what a step passes on.

| Stage | Question | Method | Main result |
|---|---|---|---|
| 1 | Which fingers? | RoboBrain 2.5 (vision-language model) | right for 24 of 31 objects |
| 2 | Where to grasp? | VGGT, GraspGen-X, PyBullet simulation | a grasp holds for 19 of 31 objects (4 fingers) |
| 3 | Which grasp, and how hard? | RoboBrain 2.5, PointNet, F = m g, tactile sensor | the real gripper lifted 3 of 3 objects |
| 4 (extra) | Can a camera read the force? | ResNet-18 | 0.81 N average error on unseen objects |

## The gripper and the objects

| The gripper | The objects |
|---|---|
| <img src="figures/gripper.jpg" width="380"> | <img src="figures/objects.jpg" width="520"> |

- **Gripper.** Four identical fin-ray fingers, 3D-printed in soft TPU and arranged in a cross. Each finger is
  85 mm long and bends when it presses on an object. One screw drives a rack that turns all fingers together.
  Fully open, the fingertips are 148 mm apart. It has two configurations: 4 fingers, or 2 fingers with two
  opposite fingers removed.
- **Objects.** 27 everyday objects, from a 3 g sponge to a 554 g steel mirror ball. Three were filmed in two
  poses and two identical marbles were filmed separately, which gives 31 objects.
- **What we recorded for each object:** a photo, the weight on a kitchen scale, a video on a square board, and
  whether the real gripper held it with 2 fingers and with 4. Both configurations held 18 objects, only 4 fingers
  held 6, only 2 fingers held 5, and neither held 2.

## Stage 1: which fingers?

**Input.** One photo of the object, its weight, and a text that describes the gripper.

**Method.** RoboBrain 2.5 (`BAAI/RoboBrain2.5-4B`), a vision-language model, is used as it is, without any
training. It answers with:

- the configuration: 2 fingers, 4 fingers, or not graspable;
- a description of the object: shape, material, surface friction (low, medium or high) and size. Stage 3 uses
  this description.

**Scoring.** The answer is right when the real gripper held the object with that configuration.

| Method | Right | Accuracy |
|---|---|---|
| **RoboBrain 2.5** | 24 of 31 | 77.4% |
| Always 4 fingers | 24 of 31 | 77.4% |
| Always 2 fingers | 23 of 31 | 74.2% |

RoboBrain chose 4 fingers for 28 objects and 2 fingers for 3, so it scores the same as always choosing 4.

**Notebook.** `stage1_gripper/code/robobrain_gripper_eval.ipynb`

## Stage 2: where to grasp?

**Input.** A video of the object on a square board, and the configuration from Stage 1.

**1. 3D reconstruction.** VGGT turns 30 frames of the video into a coloured point cloud of the scene. This cloud
has no real scale, so we scale it until the board's side equals 0.303 m. We then cut out the object's points and
close them into a mesh for the simulation.

**2. Grasp generation.** GraspGen-X proposes grasps on the object's point cloud and gives each one a score.

- For 2 fingers we use its 2-finger gripper model with our gripper's dimensions.
- A 4-finger grasp combines two 2-finger grasps whose closing directions are 90° apart, one for each pair of
  opposite fingers. We accept a pair only if the object's width differs by at most 20 mm between the two finger
  pairs, a difference the fingers absorb by bending.
- GraspGen-X ignores the table, so we remove grasps whose approach would hit it.
- The 10 best remaining grasps are the candidate grasps.

**3. Simulation test.** PyBullet tests whether each candidate grasp holds the object.

- Each simulated finger is a chain of rigid segments joined by spring hinges, so it bends like the printed one.
- The object has its measured weight. The friction coefficient between finger and object is μ = 0.8.
- The gripper approaches, closes until each finger pushes with 1.92 N, lifts the object 15 cm and shakes it by
  ±3 cm.
- The grasp has **held** if the object is still in the gripper and has slipped less than 3 cm.

**Results.** We tested up to 10 grasps per object with each configuration.

| Configuration | Grasps that held | Objects with a grasp that held | Agrees with the real gripper |
|---|---|---|---|
| 4 fingers | 86 of 276 (31%) | 19 of 31 | 22 of 31 |
| 2 fingers | 64 of 278 (23%) | 15 of 31 | 21 of 31 |

In most failed grasps the object never left the table, and the heavier objects were the hardest to hold.

<p align="center"><img src="figures/stage2_grasp_planning.jpg" width="520"></p>

Top: the point cloud. Middle: a grasp that held. Bottom: that grasp in the simulation after the lift.

**Notebooks.** `stage2_grasp/stage2_0_objects_from_video.ipynb` (cut-out and real size),
`stage2_1_vggt_pointcloud.ipynb` (VGGT), `stage2_2_get_grasps.ipynb` (GraspGen-X),
`stage2_3_check_in_simulation.ipynb` (PyBullet)

## Stage 3: which grasp, and how hard?

**Input.** The 10 candidate grasps and the point cloud from Stage 2, and the object's description from Stage 1.

### 3.0 RoboBrain picks the best grasp

GraspGen-X scores a grasp by geometry only. RoboBrain 2.5 therefore picks the grasp most likely to hold, using
what it knows about the object. It receives a picture of the candidates, its own Stage 1 description (material,
friction, shape, size) and a list of the candidates' properties, such as score and approach angle. It never sees
the simulation's outcomes; they only score its pick.

| Grasp chosen by | Objects whose grasp held in simulation |
|---|---|
| **RoboBrain 2.5** | 12 of 31 (38.7%) |
| GraspGen-X top score | 10 of 31 (32.3%) |
| A random candidate (expected) | 10.6 of 31 (34.1%) |
| Any candidate (the upper limit) | 18 of 31 (58.1%) |

The gain over the top-scored grasp is two objects. We also executed the picked grasp on the real gripper, held
by hand, for 11 objects.

| RoboBrain picks a grasp | Picked grasps on the real gripper |
|---|---|
| <img src="figures/grasp_choice.png" width="440"> | <img src="figures/real_gripper_grasps.jpg" width="440"> |
| The object, the ten candidates (the pick in blue), and the pick closed on the object. | Three objects lifted with the grasp the pipeline chose. |

### 3.1 PointNet predicts the weight

The target force needs the object's weight. We predict it from the point cloud, so that no scale is needed.

**Input.** 2,048 points of the object's point cloud with their colours. The points are centred and turned to the
object's main axes, and keep their real size.

**Network.** The PointNet encoder passes every point through three shared layers (64, 128 and 256 units) and
pools the result over all points, by maximum and by mean. Six size features are appended: the object's length,
width and height, the volume $`V`$ of the convex hull of its points, the volume of its bounding box, and the
ratio of the two volumes. Three fully connected layers then predict the density $`\hat{\rho}`$, the object's mass
per hull volume. The predicted weight is

```math
\hat{m} = \hat{\rho}\, V
```

The size comes from the geometry, and the network only learns how dense an object is (solid or hollow).

**Training.** 44 objects of the YCB set, which gives a 3D model and a measured weight for each. 200 epochs, with
a smooth L1 loss on the logarithm of the weight. During training each object is rescaled (its weight changes
with the cube of the scale), a thin slice is cut off one side (the camera never sees the base), and small noise
is added to points and colours. The prediction is the average over 16 random samples of the points.

**Results.** On the YCB objects (five-fold cross-validation, each object predicted by a network that never saw
it) the weight is within a factor of 2 for 32 of 44 objects (73%). On our 31 objects:

| Method | Within ×2 | Within ×3 | Largest error |
|---|---|---|---|
| PointNet | 12 of 31 | 18 of 31 | ×12 |
| Always 54 g (the middle weight) | 20 of 31 | 22 of 31 | ×18 |

On our objects the fixed answer does better than PointNet. The network was trained on clean 3D models, while our
point clouds come from a video.

### 3.2 Target force and hardware test

**Target force.** The target force per finger is the predicted weight times gravity:

```math
F^{*} = \hat{m}\, g \qquad (g = 9.81\ \text{m/s}^2)
```

For comparison, to hold an object of mass $`m`$ by friction alone, each of $`n`$ fingers must push with at
least

```math
F_{\min} = \frac{m\, g}{n\, \mu} \qquad (\mu = 0.8)
```

For a correctly predicted weight, $`F^{*}`$ is $`n\mu`$ times $`F_{\min}`$: 1.6 times with 2 fingers and 3.2
times with 4.

**Hardware test.** A tactile sensor (6 × 6 pressure cells) sits on the contact side of one finger. We calibrated
it with known weights from 40 g to 1.7 kg. The fitted line converts the sum $`S`$ of its 36 cells to newtons:

```math
F = 0.00208\, S + 0.323\ \text{N}
```

We close the real gripper on the object until the sensor reads $`F^{*}`$, and then lift the object.

| Object | Measured weight (g) | Predicted weight (g) | Target force (N) | Sensor reading (N) | Lifted |
|---|---|---|---|---|---|
| Marker | 30.4 | 36.1 | 0.35 | 0.40 | yes |
| Tape roll | 62.0 | 119.3 | 1.17 | 1.21 | yes |
| Duster | 59.6 | 237.8 | 2.33 | 2.44 | yes |

The gripper lifted and held **all three objects**. PointNet predicted more than the real weight for all three,
so this test covers only target forces above $`F_{\min}`$.

<p align="center"><img src="figures/hardware_test.jpg" width="430"></p>

Top: the real gripper holds the lifted object. Bottom: the tactile sensor's reading at that moment.

### 3.3 The picked grasp in simulation

In the order of the pipeline, the simulation test comes right after RoboBrain's pick: only the picked grasp is
simulated before it goes to the real gripper. Notebook 3.3 runs this test with the simulator of notebook 2.3, in a
fresh scene for each object. The picked grasp held for 12 of 31 objects, the same outcome as in notebook 2.3 for
every object. The videos are in `stage3_force/results/3.3_simulate_best_grasp/videos/`.

**Notebooks.** `stage3_force/stage3_0_pick_best_grasp.ipynb`, `stage3_1_pointnet_weight.ipynb`,
`stage3_2_target_force_hardware_test.ipynb`, `stage3_3_simulate_best_grasp.ipynb`

## Stage 4 (extra): read the force from a camera

The hardware test needs a tactile sensor on the finger. In this stage a camera learns to read the force instead.

**Data.** A camera looks at the finger that carries the tactile sensor. Five markers on the finger show how it
bends. We record camera and sensor together while the hand-held gripper grasps objects. In each frame, a
224 × 224 px crop follows the finger. This gives 13,798 frames of 23 objects. The sensor is needed only for
training and testing.

**Network.** A ResNet-18, pretrained on ImageNet, reads the crop and gives two outputs: the probability $`p`$
that the finger is touching the object, and the force $`f`$. The force estimate is

```math
\hat{F} = \begin{cases} f, & \text{if } p > 0.5 \\ 0, & \text{otherwise} \end{cases}
```

In 62% of the frames the finger is not touching. Asking the two questions separately keeps the estimate at zero
before contact.

**Training.** A frame is touching ($`y = 1`$) when the sensor reads more than 0.5 N. The contact output is
trained with a weighted cross-entropy loss, where $`w`$ is the ratio of non-touching to touching frames:

```math
L_{\text{contact}} = -\left[\, w\, y \log p + (1 - y)\log(1 - p) \,\right]
```

The force output is trained on touching frames only, with the Huber loss on the error
$`e = f - F_{\text{sensor}}`$ and threshold $`\delta = 1`$ N:

```math
L_{\text{force}} = \begin{cases} \tfrac{1}{2} e^{2}, & \text{if } |e| \le \delta \\ \delta \left( |e| - \tfrac{1}{2}\delta \right), & \text{otherwise} \end{cases}
```

Hard squeezes are rare, so frames in rarer force ranges get a larger weight. The total loss is

```math
L = L_{\text{contact}} + L_{\text{force}}
```

We train for 8 epochs with batch size 64, the AdamW optimiser and a peak learning rate of 3×10⁻⁴. Image colours
are changed during training, so that the network cannot recognise an object by its colour, and small rotations,
shifts and zooms are applied. Three networks with different random seeds are averaged.

**Testing.** The 23 objects are split into five groups. Each group is tested with a model trained on the other
four, so every object is tested by a model that never saw it.

| Measure | ResNet-18 (ours) | Always the average force |
|---|---|---|
| Average error, all frames | 0.81 N | 1.78 N |
| Average error, touching | 1.88 N | 2.45 N |
| Average error, not touching | 0.16 N | 1.38 N |
| Frames within 1 N | 72% | 15% |
| Touching or not, called right | 87% | – |

The estimate reads low on hard squeezes: about 2 N low when the sensor reads 4 to 8 N.

| What the network sees | Force over time on unseen objects |
|---|---|
| <img src="figures/force_input.jpg" width="430"> | <img src="figures/force_traces.png" width="430"> |
| The camera view, the crop the network reads, and four examples. | Black: the tactile sensor. Blue: the estimate from the camera. |

**Stop rule.** While the gripper closes, the network estimates the force in every frame. The gripper stops at
the first frame $`t`$ where the average of the last $`k = 5`$ estimates (1/6 s) reaches the target force:

```math
\frac{1}{k} \sum_{i=0}^{k-1} \hat{F}_{t-i} \;\ge\; F^{*}
```

This rule has **not run on the real gripper yet**. We replayed it on 34 recorded squeezes of 20 objects, which
were made by hand without a force limit. A stop counts as good when the force at the stop is at least
$`F_{\min}`$ and at most 1 N above $`F^{*}`$.

| Measure | Stop at the target force | No force limit |
|---|---|---|
| Average force on the sensor | 1.42 N | 4.86 N |
| Average force above the target | 0.45 N | 3.89 N |
| Squeezes that end in the good range | 14 of 34 | 4 of 34 |

The stop came too early in 11 squeezes, too late in 6, and never in 3.

**Notebook.** `stage4_force_estimation/stage4_force_model.ipynb`

## Limits

- In Stage 1, RoboBrain chose 4 fingers for 28 of the 31 objects, so its accuracy equals always choosing 4.
- The simulation uses one friction coefficient (μ = 0.8) for every material.
- The target force depends on the predicted weight, which was within a factor of 2 for only 12 of 31 objects.
  The hardware test covers three objects.
- The camera-based stop rule has only been replayed on recordings.

## Folders

```
stage1_gripper/            Stage 1: the notebook (code/) and its results
stage2_grasp/              Stage 2: four notebooks (2.0 to 2.3) and their results
stage3_force/              Stage 3: four notebooks (3.0 to 3.3) and their results
stage4_force_estimation/   Stage 4: the notebook and its results
figures/                   the pictures shown on this page
```

Each stage folder has a `results/` folder with its figures, tables and videos.

## Running the notebooks

Every notebook is saved with its outputs, so the results can be read without running anything.

To run them again you need three things that are not in this repository:

- `final_data/`: our dataset of 31 objects (photos, videos, point clouds, force recordings);
- `data/gripper/`: the gripper's CAD files and settings;
- `GraspGenX/`: a clone of NVIDIA's GraspGen-X.

| Notebooks | Where they run |
|---|---|
| 1, 2.1, 3.0 | a GPU machine (RoboBrain 2.5 and VGGT; we used an RTX 4070 SUPER) |
| 3.1 | a GPU machine (PointNet training) |
| 2.0, 3.2, 4 | a laptop, Python 3 with PyTorch, OpenCV and pandas |
| 2.2, 2.3, 3.3 | a laptop, in a separate `graspgenx` environment (GraspGen-X, PyBullet) |

Run them in the order of the stages: later notebooks read what earlier ones saved. Notebooks 2.0, 2.2, 2.3, 3.3 and 4
have a switch `RECOMPUTE` at the top. With `RECOMPUTE = False` they load the saved results and finish in a minute
or two. With `RECOMPUTE = True` they redo everything from the raw data.
