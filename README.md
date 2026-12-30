# Waste Classification

A MobileNetV2 image classifier for sorting waste into three categories:

- `E`: electronic waste
- `O`: organic waste
- `R`: recyclable waste

The model uses transfer learning with ImageNet weights and is trained on the
[Waste Classification Dataset](https://www.kaggle.com/datasets/shubhamdivakar/waste-classification-dataset).

## Test Results

The final model was evaluated on 2,539 test images.

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Electronic (`E`) | 0.79 | 1.00 | 0.88 | 26 |
| Organic (`O`) | 0.93 | 0.97 | 0.95 | 1,401 |
| Recyclable (`R`) | 0.96 | 0.90 | 0.93 | 1,112 |
| **Accuracy** |  |  | **0.94** | **2,539** |
| **Macro average** | **0.89** | **0.96** | **0.92** | **2,539** |
| **Weighted average** | **0.94** | **0.94** | **0.94** | **2,539** |

The model correctly classified all 26 electronic-waste test images. However,
the electronic class has very limited support, so its metrics are less reliable
than those for the organic and recyclable classes. More electronic-waste data
is needed before relying on this model in production.

### Confusion Matrix

| Actual \ Predicted | E | O | R |
|---|---:|---:|---:|
| E | 26 | 0 | 0 |
| O | 0 | 1,361 | 40 |
| R | 7 | 106 | 999 |

### Misclassified Examples

The following gallery shows the 25 most confident incorrect predictions. Each
image includes its true class, predicted class, and the model's confidence in
the incorrect prediction.

![Most confident misclassified examples](artifacts/mobilenetv2_classifier_evaluation/misclassified_examples.png)

## Setup

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`MobileNetV2/config.yaml` keeps shared MobileNetV2 defaults in `common`, with
classifier-specific and EcoDetect-specific overrides under `classifier` and
`ecodetect`. Command-line arguments can still override values from the YAML
file. Leaving `dataset.dir` empty lets `kagglehub` download or locate the
dataset automatically.
Shared MobileNet configuration helpers live in `MobileNetShared/config.py`.

## Training

```powershell
.\.venv\Scripts\python.exe MobileNetV2\train_mobilenetv2.py
```

Training produces the following files under
`artifacts/mobilenetv2_classifier_model/` by default:

- `waste_mobilenetv2.keras`: final Keras model
- `waste_mobilenetv2.tflite`: TensorFlow Lite export
- `best_model.keras`: best validation-loss checkpoint
- `labels.json`: model class order
- `history.json`: epoch-by-epoch training metrics
- `test_metrics.json`: final test loss and accuracy

## Evaluation

```powershell
.\.venv\Scripts\python.exe MobileNetV2\evaluate_mobilenetv2.py
```

Evaluation outputs are written to `artifacts/mobilenetv2_classifier_evaluation/`:

- Classification report in text and JSON formats
- Raw and normalized confusion-matrix images
- Predictions for every test image in CSV format
- A gallery of the most confident misclassifications

## EcoDetect MobileNetV2

The EcoDetect dataset is YOLO-formatted, so
`MobileNetV2/train_ecodetect_mobilenetv2.py` converts each image's bounding-box
annotations into one image-level class before training a MobileNetV2 classifier.
If an image has multiple object classes, the largest bounding box decides the
image label.

Run a smoke check:

```powershell
.\.venv\Scripts\python.exe MobileNetV2\train_ecodetect_mobilenetv2.py --check-only
```

Train the model:

```powershell
.\.venv\Scripts\python.exe MobileNetV2\train_ecodetect_mobilenetv2.py
```

The EcoDetect run saves the model, TensorFlow Lite export, training curves,
classification report, confusion matrices, predictions CSV, and misclassified
example gallery under `artifacts/ecodetect/mobilenetv2`.

The MobileNetV2 EcoDetect pipeline supports extra imbalance controls under
`training.class_weight_multipliers`. The current config applies an additional
`1.5x` multiplier to `aluminum` after inverse-frequency class weighting, raising
the training weight for aluminum from `1.9444` to `2.9167`. The script also
supports optional focal loss through `training.focal_loss_gamma`; it is disabled
by default because the saved focal-loss experiment reduced test performance.

## EcoDetect MobileNetV3

`MobileNetV3/train_ecodetect_mobilenetv3.py` uses the same EcoDetect
classification pipeline with a MobileNetV3Small backbone.

Run a smoke check:

```powershell
.\.venv\Scripts\python.exe MobileNetV3\train_ecodetect_mobilenetv3.py --check-only
```

Train and evaluate MobileNetV3:

```powershell
.\.venv\Scripts\python.exe MobileNetV3\train_ecodetect_mobilenetv3.py
```

Outputs are saved under `artifacts/ecodetect/mobilenetv3`.

## EcoDetect MobileNetV4

`MobileNetV4/train_ecodetect_mobilenetv4.py` trains a MobileNetV4 classifier
through PyTorch and `timm`, using the same largest-bounding-box image label
conversion as the MobileNetV2 and MobileNetV3 pipelines.

Run a smoke check:

```powershell
.\.venv\Scripts\python.exe MobileNetV4\train_ecodetect_mobilenetv4.py --check-only
```

Train and evaluate MobileNetV4:

```powershell
.\.venv\Scripts\python.exe MobileNetV4\train_ecodetect_mobilenetv4.py
```

Disable early stopping when you want every requested epoch to run:

```powershell
.\.venv\Scripts\python.exe MobileNetV4\train_ecodetect_mobilenetv4.py --no-early-stopping
```

Outputs are saved under `artifacts/ecodetect/mobilenetv4`.

## EcoDetect YOLOv11

`YOLOv11/train_ecodetect_yolov11.py` trains object detection directly on the
EcoDetect YOLO labels. It prepares a local `data.yaml` with correct paths, then
uses Ultralytics YOLOv11.

Run a smoke check:

```powershell
.\.venv\Scripts\python.exe YOLOv11\train_ecodetect_yolov11.py --check-only
```

Train and evaluate YOLOv11:

```powershell
.\.venv\Scripts\python.exe YOLOv11\train_ecodetect_yolov11.py
```

Outputs are saved under `artifacts/ecodetect/yolov11/train`, and test
evaluation outputs are saved under `artifacts/ecodetect/yolov11/train_test`.
Ultralytics writes plots such as `results.png`, `confusion_matrix.png`, and
`confusion_matrix_normalized.png` in those run folders.

## TACO Mask R-CNN

The [TACO dataset](https://github.com/pedropro/TACO) provides COCO-style
instance-segmentation annotations for litter images. `TACO/train_taco_maskrcnn.py`
trains a Torchvision Mask R-CNN model from those polygon masks.
This setup follows the Mask R-CNN/TACO-10 direction from the
[TACO paper](https://arxiv.org/pdf/2003.06975).

First download TACO with the upstream repository instructions, then set
`dataset.dir` in `TACO/config.yaml` to the folder that contains
`annotations.json` and the `batch_*` image folders.

Run a smoke check:

```powershell
.\.venv\Scripts\python.exe TACO\train_taco_maskrcnn.py --check-only
```

Train Mask R-CNN:

```powershell
.\.venv\Scripts\python.exe TACO\train_taco_maskrcnn.py
```

Resume an interrupted repeated-split run without retraining completed splits:

```powershell
.\.venv\Scripts\python.exe TACO\train_taco_maskrcnn.py --resume
```

Evaluate saved repeated-split checkpoints with the TACO paper's prediction
ranking scores without retraining:

```powershell
.\.venv\Scripts\python.exe TACO\train_taco_maskrcnn.py `
  --cross-validation `
  --paper-score-eval-only `
  --val-fraction 0.1 `
  --test-fraction 0.1 `
  --folds 10 `
  --output-dir artifacts\taco\maskrcnn_taco10_stratified_80_10_10_coco_metrics
```

The default `training.device: auto` uses CUDA automatically when a GPU is
available and falls back to CPU otherwise. In Colab, enable a GPU under
`Runtime > Change runtime type`, then run the script normally or force CUDA with
`--device cuda`.

The current default experiment uses every original TACO category (`taxonomy:
category-field`, `category_field: name`) with 10 randomized 80/10/10
train/validation/test splits, using seeds 42 through 51. The model's class list
includes all dataset categories plus background; rare categories may be absent
from individual subsets. Run the training command above to start this experiment.
Its outputs are saved separately under
`artifacts/taco/maskrcnn_all_classes_random_80_10_10_coco_metrics`.

For the **all-class stratified experiment**, use the separate configuration.
It keeps the random run's model, augmentation, 100-epoch limit, batch size 2,
patience 5, and ten seeds (42-51), while changing the split strategy and output
directory:

```bash
python3 -u TACO/train_taco_maskrcnn.py --config TACO/config_all_classes_stratified.yaml --device cuda
```

Run inside a GPU session on the server, for example in tmux. Outputs are saved
under `artifacts/taco/maskrcnn_all_classes_stratified_80_10_10_coco_metrics`.
The split is approximately 80/10/10: stratification groups images by their
most frequent annotated class, with per-group rounding. It does not guarantee
every category appears in every subset, especially for rare classes or
images containing multiple classes. Ensure sufficient disk space: per-epoch
validation predictions are retained by the current training script.

After training, evaluate all three ranking scores using the **same config**:

```bash
python3 -u TACO/train_taco_maskrcnn.py --config TACO/config_all_classes_stratified.yaml --device cuda --paper-score-eval-only
```

These are new training runs; changing the split strategy on checkpoints from
the random experiment would mix training and evaluation data. Do not point
this configuration at the random run's output directory. Results for the
all-class stratified experiment are pending and are not included in the table below.

### Recover interrupted TACO training

Use `--resume-training` with the same configuration and output directory:

```bash
python3 -u TACO/train_taco_maskrcnn.py --config TACO/config_all_classes_stratified.yaml --device cuda --resume-training
```

Completed splits are skipped. If `last_training.pth` exists, the script restores
model, optimizer, scheduler, early-stopping history, and RNG states from the
last completed epoch; a partially completed epoch must be repeated. Matching
settings and split IDs are checked. GPU nondeterminism and worker behavior can
still prevent bit-for-bit reproduction.

For older runs with only `best_model.pth`, the flag recovers those weights but
restarts the optimizer, schedule, and epoch numbering. It re-evaluates the
starting checkpoint on validation, preserves a `recovery_initial_weights.pth`
backup, records the recovery in `recovery.json`, and places new validation
outputs in a separate folder. The configured epoch limit is the maximum number
of additional recovery epochs, subject to early stopping. This is not exact
continuation from the interrupted epoch and should be disclosed in results.

New training runs save one latest full checkpoint per split through a temporary
file and atomic replacement. Allow disk space for the checkpoint, a temporary
replacement, and validation outputs. Load only your own trusted full training
checkpoints. The older `--resume` flag remains evaluation-only for saved split
weights; it does not continue their training.

### TACO validation GPU memory

Standard COCO evaluation and saved sample predictions run inference one image
at a time. Boxes and low-resolution mask probabilities are moved to CPU before
torchvision expands masks to the original image size. This reduces GPU memory
required for large TACO images without lowering resolution, detection counts,
or changing the training batch size. Full-size masks still require host RAM.
The separate paper-score evaluator is not changed by this adjustment.

If a shared GPU is nearly full, inspect `nvidia-smi` and use an available GPU
according to the server's allocation rules. Do not stop another user's process.
The `--resume` option evaluates a saved best checkpoint; use `--resume-training`
to continue training. Legacy weights-only recovery restarts the optimizer and
schedule; new full checkpoints restore state from the last completed epoch.

### TACO-10 stratified training from scratch

This experiment starts Mask R-CNN ResNet-50/FPN from random initialization,
including the backbone. It loads neither a TACO checkpoint nor COCO/ImageNet
weights: the configuration disables pretraining and the model builder passes
`weights=None` and `weights_backbone=None`.

```bash
python3 -u TACO/train_taco_maskrcnn.py --config TACO/config_taco10_stratified_scratch.yaml --device cuda
```

The configuration uses ten grouped foreground classes plus background, ten
dominant-class-stratified repeated splits (seeds 42-51), approximately 80/10/10
train/validation/test proportions, batch size 2, and up to 100 epochs with
patience 5. Other training and augmentation settings match the current base
configuration. Outputs are isolated in
`artifacts/taco/maskrcnn_taco10_stratified_scratch_80_10_10_coco_metrics`.
Use a fresh output directory for a new experiment, and check server disk space
before starting. Do not use `--resume` to initialize this experiment from an
existing pretrained run.

After training, evaluate the three ranking scores:

```bash
python3 -u TACO/train_taco_maskrcnn.py --config TACO/config_taco10_stratified_scratch.yaml --device cuda --paper-score-eval-only
```

This evaluates the newly trained scratch checkpoints. For a pretraining
comparison, verify identical image split manifests and training settings against
the pretrained TACO-10 stratified run. Random initialization can converge more
slowly, and patience 5 may stop it early; this configuration measures performance
under the current training budget rather than the best possible scratch result.
The earlier standard training configuration initializes from COCO, not from
an already TACO-trained checkpoint. Scratch results are pending.

The previous experiments used the paper-style TACO-10 taxonomy: `Bottle`,
`Bottle cap`, `Can`, `Cigarette`, `Cup`, `Lid`, `Other Litter`,
`Plastic bag + wrapper`, `Pop tab`, and `Straw`. Use `--taxonomy taco10` to
select that grouping again, with a separate `--output-dir` for those runs.

Training augmentations are configured in `TACO/config.yaml`. The default setup
uses horizontal flips, small rotations, object-centered random crops, brightness
and contrast changes, saturation and hue jitter, Gaussian blur, and Gaussian
noise. Geometric augmentations are applied to both images and masks, then boxes
and areas are recomputed from the transformed masks.

After training, the script evaluates each test split with COCO-style metrics
for both masks and boxes. The main segmentation values are written to
`coco_metrics.json` and `test_metrics.json` as `segm.AP`, `segm.AP50`, and
`segm.AP75`. During training, `best_model.pth` is selected by validation mask
AP, not validation loss. The learning-rate schedule uses warmup followed by
cosine decay. This requires `pycocotools`, which is included in
`requirements.txt`.

### TACO Mask R-CNN Repeated-Split Results

#### Paper Draft and Run Artifacts

[Read the paper draft](demo_paper.md).

| TACO-10 split strategy | Per-split metrics | Aggregate results |
|---|---|---|
| Random 80/10/10 | [Run directory](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics) | [COCO](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/cross_validation_summary.json) · [Paper-style scores](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/paper_score_summary.json) |
| Stratified 80/10/10 | [Run directory](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics) | [COCO](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/cross_validation_summary.json) · [Paper-style scores](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/paper_score_summary.json) · [Instance IoU](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/iou_summary.json) |

Each split manifest lists the TACO image IDs assigned to training, validation,
and test and records the seed used to assign them.

| Split | Random manifest | Stratified manifest |
|---|---|---|
| 1 | [Random split 1](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split1/split_manifest.json) | [Stratified split 1](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split1/split_manifest.json) |
| 2 | [Random split 2](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split2/split_manifest.json) | [Stratified split 2](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split2/split_manifest.json) |
| 3 | [Random split 3](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split3/split_manifest.json) | [Stratified split 3](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split3/split_manifest.json) |
| 4 | [Random split 4](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split4/split_manifest.json) | [Stratified split 4](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split4/split_manifest.json) |
| 5 | [Random split 5](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split5/split_manifest.json) | [Stratified split 5](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split5/split_manifest.json) |
| 6 | [Random split 6](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split6/split_manifest.json) | [Stratified split 6](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split6/split_manifest.json) |
| 7 | [Random split 7](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split7/split_manifest.json) | [Stratified split 7](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split7/split_manifest.json) |
| 8 | [Random split 8](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split8/split_manifest.json) | [Stratified split 8](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split8/split_manifest.json) |
| 9 | [Random split 9](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split9/split_manifest.json) | [Stratified split 9](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split9/split_manifest.json) |
| 10 | [Random split 10](artifacts/taco/maskrcnn_taco10_repeated_80_10_10_coco_metrics/split10/split_manifest.json) | [Stratified split 10](artifacts/taco/maskrcnn_taco10_stratified_80_10_10_coco_metrics/split10/split_manifest.json) |

#### Segmentation Examples

Examples from the stratified run's split-1 test set. Each image shows the
**original photo (left), human-annotated ground truth (middle), and model
predictions (right)**. Predicted masks are displayed at confidence >= 50%;
the percentages beside labels are confidence scores, not IoU.

**Packaging:** an example of an `Other Litter` prediction matching the annotated object.

![TACO packaging: original, ground-truth mask, and predicted mask](docs/images/taco/image_00048.jpg)

**Litter in vegetation:** a thin object with a more complex outline.

![TACO litter in vegetation: original, ground-truth mask, and predicted mask](docs/images/taco/image_00561.jpg)

**Multiple wrappers:** a harder example with extra, overlapping predictions.

![TACO wrappers: three annotated instances compared with eight predictions](docs/images/taco/image_00245.jpg)

#### Instance IoU (no retraining)

To create segmentation comparison images from saved test predictions:

```powershell
.\.venv\Scripts\python.exe TACO\visualize_predictions.py --run-dir artifacts\taco\maskrcnn_taco10_stratified_80_10_10_coco_metrics\split1 --count 8
```

Images are saved in that split's `segmentation_images` directory. Each shows
the original, annotated masks, and predicted instance masks with class labels
and confidence scores. Selection is random with a fixed seed, including images
with no detections. Use `--seed` for different examples, `--count` for more,
`--dataset-dir` for another TACO image location, and `--score-threshold` to
change the displayed confidence cutoff (default 0.5). No GPU or retraining is
needed; the original images and saved test JSON exports are required.

Calculate mask and bounding-box IoU directly from the saved test predictions:

```powershell
.\.venv\Scripts\python.exe TACO\iou_metrics.py --output-dir artifacts\taco\maskrcnn_taco10_stratified_80_10_10_coco_metrics
```

This requires the `coco_test_ground_truth.json` and `coco_test_predictions.json`
exports in each `split*` directory, but no model checkpoint, GPU, or original
images. A single split directory is also supported. Outputs are per-split
`iou_metrics.json` (including each class) and aggregate `iou_summary.json`.
New training/evaluation runs also write `iou_metrics.json` automatically.

IoU is intersection area divided by union area. This report retains predictions
with confidence >= 0.5 (`--score-threshold` overrides this for saved exports),
then matches same-class objects one-to-one in descending confidence order at
IoU >= 0.5. Masks use the existing 0.5 probability threshold. Mask and box
matching are independent; crowd/ignored annotations are excluded.
`matched_mean_iou` averages only matched objects; `gt_mean_iou` assigns zero
to unmatched ground-truth objects. Recall and precision at IoU 0.5 provide
context for missed objects and false detections. Undefined averages are null.
These instance statistics are not semantic-segmentation mIoU or COCO AP.
The summary reports equal-weight split means and sample standard deviations.
Confidence thresholds below the original export cutoff cannot restore omitted
predictions. Automatic evaluation uses the larger of 0.5 and its export cutoff.

The previous stratified TACO protocol repeats 10 stratified 80/10/10
train/validation/test splits over the full annotated dataset. Stratification
uses each image's dominant TACO-10 class, so the train, validation, and test
sets preserve the original dataset distribution more closely than a plain
random split. Each run trains on roughly 80% of all TACO images, instead of
first dividing the dataset into smaller fold partitions. The aggregate
`cross_validation_summary.json` reports per-split results plus mean, standard
deviation, and 95% confidence intervals under `coco_metric_stats`.

Use `--split-strategy random` to reproduce the earlier repeated random split
behavior.

#### COCO-Style Evaluation

| Split strategy | Splits | Mask AP | Bbox AP | Notes |
|---|---:|---:|---:|---|
| Random 80/10/10 | 10 | **26.52 +/- 2.26** | **26.52 +/- 2.15** | Best COCO-style result. |
| Stratified 80/10/10 | 10 | 25.70 +/- 4.48 | 25.49 +/- 4.46 | Preserves dominant-class image distribution. |

Both corrected protocols train each model on about 1,200 images per split,
instead of the roughly 299-image training subsets used by the older 4-way
partitioned experiments.

Older saved runs under `artifacts/taco/maskrcnn_taco10_cv_*` used a different
procedure: the dataset was split into four partitions first, then each model
used 80/10/10 inside one partition. Those artifacts are retained for reference,
but they are not a paper-equivalent reproduction because each model saw only
about a quarter of the intended training images.

#### Paper-Style Score Evaluation

Saved repeated-split checkpoints can also be re-evaluated with the paper's
three prediction-ranking scores: class score, litter score, and ratio score.
The aggregate values are written to `paper_score_summary.json` in the selected
output directory.

The comparison below separates the paper's TACO-10 benchmark, our previously
reported TACO-10 experiments, and our all-class experiment. Values are mask
AP@[0.50:0.95] on a 0-100 scale, not classification accuracy. Our experiments
use ten repeated 80/10/10 splits; their `+/-` values are the reported 95%
confidence-interval half-widths. The paper's uncertainty values are reproduced
as published and should not be assumed to use the same calculation.

| Scoring method | Paper: TACO-10 | Ours: TACO-10, random | Ours: TACO-10, stratified | Ours: all classes, random |
|---|---:|---:|---:|---:|
| Class score | 17.60 +/- 1.60 | 23.42 +/- 2.56 | 24.67 +/- 1.68 | 15.60 +/- 2.12 |
| Litter score | 18.40 +/- 1.50 | 23.80 +/- 2.84 | 25.28 +/- 1.56 | 15.49 +/- 2.19 |
| Ratio score | **19.40 +/- 1.50** | **24.12 +/- 2.78** | **25.57 +/- 1.69** | **16.03 +/- 2.15** |

**TACO-10 comparison.** Our random-split results exceed the paper's reported
means by 5.82, 5.40, and 4.72 AP points for class, litter, and ratio scoring,
respectively. Our stratified results exceed them by 7.07, 6.88, and 6.17 points.
Ratio scoring has the highest mean in each TACO-10 experiment, with our
strongest result being 25.57 AP on stratified splits. These are comparisons of
reported results, not controlled reproductions: training, implementation, and
split procedures differ, particularly for the stratified experiment.

**All-class comparison.** Ratio scoring also has the highest mean when retaining
all TACO categories: 16.03 AP, versus 15.60 for class scoring and 15.49 for litter
scoring. The gains are 0.43 and 0.54 AP points, respectively. Statistical
significance cannot be established from these aggregate intervals alone;
paired per-split comparisons would be needed. Unlike the TACO-10 runs, litter
scoring is slightly below class scoring in this experiment.

The all-class results evaluate a different, finer-grained classification task
than TACO-10, including rare categories rather than merging them into ten
groups. Their lower AP is not a like-for-like performance regression, and
the numerical gap does not isolate the effect of the taxonomy. Categories
absent from a test split are excluded from COCO's AP average for that split.

The all-class values above were transcribed from the completed server scoring
summary supplied on 2026-12-01, saved at
`artifacts/taco/maskrcnn_all_classes_random_80_10_10_coco_metrics/paper_score_summary.json`.
The TACO-10 values retain the previously documented corrected repeated-split
results; the older four-partition artifacts described above are not their source.
The all-class run was recovered after a disk-space interruption in split 4:
`--resume` evaluated its saved best checkpoint rather than continuing that
split's training from epoch 28. This recovery is part of the experiment's
provenance.

The earlier all-class standard COCO result was 17.60 +/- 2.58 mask AP
(16.07 +/- 2.27 box AP). It is separate from this scoring comparison: the
paper-style evaluator uses foreground argmax candidate selection and shared
class-score NMS before ranking, whereas standard torchvision inference expands
foreground-class candidates. Consequently, its class-score baseline is 15.60
AP rather than 17.60 AP; compare scoring methods within the same protocol.

## ZeroWaste Mask R-CNN

Uses torchvision Mask R-CNN ResNet-50/FPN (the same architecture as the TACO
experiment), initialized from COCO weights with new box and mask predictors.
Labels: background, rigid_plastic, cardboard, metal, soft_plastic.
This is a new ZeroWaste model; existing TACO checkpoints are not overwritten.

### Run the Python script on cuda4

Push the `ZeroWaste` code folder through Git and pull it into your server
checkout. Transfer `zerowaste-f-final.zip` separately; do not commit the dataset.
Use your university's GPU allocation or job submission procedure before running
the commands below. Activate a Python environment containing CUDA-enabled
PyTorch, torchvision, numpy, pillow, and pycocotools.

From the repository root on the server:

```bash
python -c "import torch; print(torch.cuda.is_available())"
## Extract once and verify one training step (adjust the ZIP path if needed).
python ZeroWaste/train_maskrcnn.py --archive ~/zerowaste-f-final.zip --check-only --device cuda
## Train, select the best validation checkpoint, and evaluate on the test split.
python -u ZeroWaste/train_maskrcnn.py --device cuda --epochs 30 --batch-size 2
```

If already extracted, omit `--archive`. Use `--data /path/to/splits_final_deblurred`
on both script commands if the dataset is stored elsewhere. Results are saved
under `artifacts/zerowaste/maskrcnn` by default; use `--output` to change this.
If GPU memory runs out, set `--batch-size 1`.
The defaults (30 epochs, SGD, horizontal flips, validation AP
early stopping after 7 unimproved epochs) are a starting configuration, not a
claim of optimal hyperparameters or reproduction of the paper.

### Local commands

From the repository root, verify loading, one optimizer step, and inference:

```powershell
.\.venv\Scripts\python.exe ZeroWaste\train_maskrcnn.py --check-only
```

If the archive has not been extracted, add
`--archive C:\Users\ilios\Downloads\zerowaste-f-final.zip`.
The check uses random weights and reduced resolution, downloads no weights,
and is not a trained-model evaluation.

On a machine with CUDA-enabled PyTorch and a supported GPU:

```powershell
python ZeroWaste/train_maskrcnn.py --device cuda --epochs 30 --batch-size 2
```

Official splits are used without random repartitioning: 3,002 training images,
572 validation images, 929 test images. Each epoch evaluates validation COCO
mask AP; only the best validation checkpoint is evaluated on the test set at
the end. Test data never selects the epoch. Empty images are retained.
Annotation IDs are renumbered from 1 for correct COCO matching.

Outputs include `best_model.pth`, `best_epoch.json`, `labels.json`,
`config.json`, `history.json`, and `test/metrics.json` plus COCO predictions.
Metrics include box and mask AP@[.50:.95], AP50, AP75, size-specific AP, and AR.
AP values are fractions; multiply by 100 for percentages. A value of -1 means
that metric is unavailable. Evaluation uses up to 100 detections per image
and a 0.001 confidence floor. Mask probability threshold is 0.5.

Evaluate an existing ZeroWaste checkpoint separately:

```powershell
python ZeroWaste/train_maskrcnn.py --evaluate artifacts/zerowaste/maskrcnn/best_model.pth --output artifacts/zerowaste/reevaluation
```

Training refuses an output folder containing an existing best checkpoint to
avoid overwriting it. Interrupted training cannot yet resume optimizer state;
choose a new output folder to restart. A completed best checkpoint can still
be evaluated with `--evaluate`.

Dataset: https://ai.bu.edu/zerowaste/ (CC BY-NC 4.0).

ZeroWaste standard validation/test inference expands full-resolution masks on
the CPU to reduce GPU memory use. Training gradients and the final training
batch are released before validation. This preserves image resolution and
detection limits, but requires sufficient host RAM and does not guarantee
inference will fit on an otherwise full shared GPU. The separate three-score
evaluator is not changed by this adjustment.

### ZeroWaste training from scratch

To train the entire Mask R-CNN ResNet-50/FPN from random initialization,
including the backbone, run:

```bash
python3 -u ZeroWaste/train_maskrcnn.py --from-scratch --device cuda --epochs 30 --batch-size 2
```

No COCO, ImageNet, TACO, or previous ZeroWaste weights are loaded. This retains
the official 3,002/572/929 train/validation/test split and four foreground
classes plus background; it does not create TACO-style repeated splits.
Defaults match the existing ZeroWaste training settings, including patience 7.
Scratch training may converge more slowly, so this is a comparison under the
same training budget rather than an optimized scratch-training recipe.

With `--from-scratch`, the default output is
`artifacts/zerowaste/maskrcnn_scratch`; the original pretrained run is preserved.
An explicit `--output` overrides that destination. The saved `config.json`
records the initialization flag. Check disk space before training, since
validation predictions are saved every epoch.

After training, generate the standard report and the three-score comparison:

```bash
python3 ZeroWaste/report_results.py --run-dir artifacts/zerowaste/maskrcnn_scratch
python3 -u ZeroWaste/evaluate_scores.py --device cuda --checkpoint artifacts/zerowaste/maskrcnn_scratch/best_model.pth
```

The scoring report is saved to
`artifacts/zerowaste/maskrcnn_scratch/score_comparison/test/results.md`.
Evaluation loads the trained scratch checkpoint; do not reinitialize the model
when measuring its results. Compare it with the pretrained run using the same
evaluation protocol. Scratch results are pending.

### ZeroWaste paper-style results after training

Generate tables from the saved test predictions and best-epoch validation
predictions, without retraining or GPU inference:

```bash
python3 ZeroWaste/report_results.py --run-dir artifacts/zerowaste/maskrcnn
```

This writes `results.md`, `results.json`, `overall.csv`, and `per_class.csv`
under `artifacts/zerowaste/maskrcnn/paper_results/`. Use `--data` if the dataset
is elsewhere. Scores are percentages, and unavailable values are marked N/A.
The script uses every image in the selected official split, including images
with no predictions. Validation uses the checkpoint chosen by validation mask AP.

The [ZeroWaste paper](https://arxiv.org/pdf/2106.02740v3) reports detection AP,
AP50, AP75, and size-specific AP in Table 2, and class-wise AP in Table 4.
Compare the report's `bbox` rows with detection results; `segm` rows give
instance-mask AP separately. Semantic mIoU and pixel accuracy in Table 3 are
different metrics reported for semantic segmentation models.
Our torchvision training schedule and augmentation differ from the paper's
Detectron2 setup, so these are matching metric definitions, not an exact
reproduction of its training experiment.

### TACO class/litter/ratio scoring on ZeroWaste

Run the trained ZeroWaste checkpoint again using the three ranking methods
from the [TACO paper](https://arxiv.org/abs/2003.06975), without retraining:

```bash
python3 -u ZeroWaste/evaluate_scores.py --device cuda
```

Defaults use `artifacts/zerowaste/maskrcnn/best_model.pth` and the official test
split. Set `--checkpoint`, `--data`, `--split val`, or `--output` as needed.
Results are saved to `artifacts/zerowaste/maskrcnn/score_comparison/test/`:
`results.md`, `metrics.json`, `overall.csv`, `per_class.csv`, ground truth,
and predictions for each scoring method. Existing nonempty output folders
are protected; use a new `--output` for repeat runs.

- Class score: predicted foreground class probability.
- Litter score: one minus background probability.
- Ratio score: class probability divided by background probability plus 0.0001.

The script reuses the TACO evaluator's candidate protocol: foreground argmax,
a common class-score threshold (default 0.001), and class-aware NMS ranked by
class score. The three methods then rank the surviving candidates and select
up to 100 detections each. Ratios can exceed 1 and are not clipped.
Both four-class and classless (COCO `useCats=0`) box/mask AP are reported.
Classless evaluation ignores material labels and does not rerun NMS.
Because this argmax protocol differs from torchvision's normal all-foreground
candidate expansion, its class-score result may differ from the earlier report.
Compare the three methods within this report; do not treat them as TACO's
published dataset results or repeated-run confidence intervals.

For a quick execution check, use `--check-only --device cpu` (random weights,
reduced resolution, one image, explicitly marked as a smoke check). To test
your actual checkpoint on a small subset, use `--limit 5`; subset results
must not be reported as full-test scores. Neither option changes the checkpoint.

## EcoDetect Model Comparison

The EcoDetect runs include image-level MobileNet classifiers and a YOLOv11
object detector. The MobileNet scripts convert each YOLO image into one class
label using the largest bounding box, so they are compared with classification
metrics. YOLOv11 keeps the original bounding boxes and is shown separately with
detection metrics.

### MobileNet Classifier Comparison

| Model | Test images | Accuracy | Weighted F1 | Notes |
|---|---:|---:|---:|---|
| MobileNetV2 | 75 | 69.33% | 0.6913 | Best saved image classifier. |
| MobileNetV3Small | 75 | 40.00% | 0.4203 | Weakest MobileNet run. |
| MobileNetV4 Conv Small | 75 | 48.00% | 0.5023 | Baseline V4 run; better than V3 but behind V2. |
| MobileNetV4 Conv Small, Colab best-F1 run | 75 | 53.33% | 0.5234 | Best saved V4 weighted F1, still below V2. |
| MobileNetV4 Conv Small, Colab extended-epochs run | 75 | 53.33% | 0.5179 | Similar accuracy to the best-F1 run, lower weighted F1. |

### YOLOv11 Detector Results

YOLOv11 solves a different task from the MobileNet classifiers: it must predict
both the class and the bounding-box location for each object.

| Metric | Value |
|---|---:|
| mAP50 | 46.74% |
| mAP50-95 | 33.47% |
| mAP75 | 40.01% |
| Mean precision | 37.63% |
| Mean recall | 59.40% |

These YOLO metrics evaluate both the predicted class and the predicted bounding
box location. `mAP50` is the more forgiving score: a prediction counts as
correct if its box overlaps the ground-truth box by at least 50% IoU
(`intersection over union`). The saved YOLOv11 run reached 46.74% mAP50, so it
finds some useful detections at this looser overlap threshold.

`mAP50-95` is stricter because it averages mAP across IoU thresholds from 50%
to 95%. The saved score is 33.47%, which means performance drops when the boxes
need to be placed more precisely. `mAP75` is an intermediate check at 75% IoU;
the saved run reached 40.01%.

Mean precision answers: "When YOLO predicts an object, how often is it right?"
The saved precision is 37.63%, so the detector produces many false positives.
Mean recall answers: "Out of all real objects, how many did YOLO find?" The
saved recall is 59.40%, so it finds more than half of the objects but still
misses a substantial number. In short, this YOLOv11 run is better at noticing
possible objects than being selective and confident.

### Class-Level Results

| Model | Aluminum F1 | Paper F1 | Plastic F1 | Accuracy |
|---|---:|---:|---:|---:|
| MobileNetV2 | 0.471 | 0.702 | 0.737 | 69.33% |
| MobileNetV3Small | 0.278 | 0.415 | 0.459 | 40.00% |
| MobileNetV4 Conv Small | 0.294 | 0.489 | 0.563 | 48.00% |
| MobileNetV4 Colab best F1 | 0.296 | 0.390 | 0.683 | 53.33% |
| MobileNetV4 Colab extended epochs | 0.250 | 0.381 | 0.690 | 53.33% |

MobileNetV2 is the best overall image classifier in the saved results. It has
the strongest balance across `paper` and `plastic`, but it still struggles with
`aluminum` because the test split has only 9 aluminum images. MobileNetV4's
newer Colab runs improve over the baseline V4 run, mostly by improving
`plastic`, but they still do not beat MobileNetV2. MobileNetV3Small is not
competitive on these artifacts.

YOLOv11 solves a harder task because it must find object locations as well as
classes. Its recall is higher than its precision, so it finds a reasonable
share of objects but produces more false positives. Use YOLOv11 when bounding
boxes are needed; use MobileNetV2 when the goal is one label per image.

### MobileNetV2 Aluminum Imbalance Check

MobileNetV2 was retrained with stronger aluminum weighting because it was the
strongest classifier overall. The safer class-weight multiplier run kept
overall accuracy and weighted F1 essentially unchanged, but did not improve
aluminum precision or recall. A focal-loss follow-up run hurt aluminum
precision and overall accuracy.

| Run | Aluminum handling | Aluminum precision | Aluminum recall | Accuracy | Weighted F1 |
|---|---|---:|---:|---:|---:|
| Baseline MobileNetV2 | inverse-frequency class weights | 0.50 | 0.44 | 0.6933 | 0.6913 |
| Aluminum multiplier | aluminum class weight `1.5x` after balancing | 0.50 | 0.44 | 0.6933 | 0.6915 |
| Aluminum multiplier + focal loss | aluminum class weight `1.5x`, focal gamma `1.5` | 0.33 | 0.44 | 0.6667 | 0.6732 |

Artifacts for the safer retrain are under
[`artifacts/ecodetect/mobilenetv2_aluminum_balanced`](artifacts/ecodetect/mobilenetv2_aluminum_balanced),
and the focal-loss experiment is under
[`artifacts/ecodetect/mobilenetv2_aluminum_focal`](artifacts/ecodetect/mobilenetv2_aluminum_focal).

### Training and Evaluation Artifacts

| Model | Training curves | Confusion matrix | Metrics and reports |
|---|---|---|---|
| MobileNetV2 | [`training_curves.png`](artifacts/ecodetect/mobilenetv2/training_curves.png) | [`confusion_matrix.png`](artifacts/ecodetect/mobilenetv2/confusion_matrix.png), [`confusion_matrix_normalized.png`](artifacts/ecodetect/mobilenetv2/confusion_matrix_normalized.png) | [`test_metrics.json`](artifacts/ecodetect/mobilenetv2/test_metrics.json), [`classification_report.txt`](artifacts/ecodetect/mobilenetv2/classification_report.txt), [`predictions.csv`](artifacts/ecodetect/mobilenetv2/predictions.csv) |
| MobileNetV3Small | [`training_curves.png`](artifacts/ecodetect/mobilenetv3/training_curves.png) | [`confusion_matrix.png`](artifacts/ecodetect/mobilenetv3/confusion_matrix.png), [`confusion_matrix_normalized.png`](artifacts/ecodetect/mobilenetv3/confusion_matrix_normalized.png) | [`test_metrics.json`](artifacts/ecodetect/mobilenetv3/test_metrics.json), [`classification_report.txt`](artifacts/ecodetect/mobilenetv3/classification_report.txt), [`predictions.csv`](artifacts/ecodetect/mobilenetv3/predictions.csv) |
| MobileNetV4 Conv Small | [`training_curves.png`](artifacts/ecodetect/mobilenetv4/training_curves.png) | [`confusion_matrix.png`](artifacts/ecodetect/mobilenetv4/confusion_matrix.png), [`confusion_matrix_normalized.png`](artifacts/ecodetect/mobilenetv4/confusion_matrix_normalized.png) | [`test_metrics.json`](artifacts/ecodetect/mobilenetv4/test_metrics.json), [`classification_report.txt`](artifacts/ecodetect/mobilenetv4/classification_report.txt), [`predictions.csv`](artifacts/ecodetect/mobilenetv4/predictions.csv) |
| MobileNetV4 Colab best F1 | [`training_curves.png`](artifacts/ecodetect/mobilenetv4_colab_best_f1/training_curves.png) | [`confusion_matrix.png`](artifacts/ecodetect/mobilenetv4_colab_best_f1/confusion_matrix.png), [`confusion_matrix_normalized.png`](artifacts/ecodetect/mobilenetv4_colab_best_f1/confusion_matrix_normalized.png) | [`test_metrics.json`](artifacts/ecodetect/mobilenetv4_colab_best_f1/test_metrics.json), [`classification_report.txt`](artifacts/ecodetect/mobilenetv4_colab_best_f1/classification_report.txt), [`predictions.csv`](artifacts/ecodetect/mobilenetv4_colab_best_f1/predictions.csv) |
| MobileNetV4 Colab extended epochs | [`training_curves.png`](artifacts/ecodetect/mobilenetv4_colab_extended_epochs/training_curves.png) | [`confusion_matrix.png`](artifacts/ecodetect/mobilenetv4_colab_extended_epochs/confusion_matrix.png), [`confusion_matrix_normalized.png`](artifacts/ecodetect/mobilenetv4_colab_extended_epochs/confusion_matrix_normalized.png) | [`test_metrics.json`](artifacts/ecodetect/mobilenetv4_colab_extended_epochs/test_metrics.json), [`classification_report.txt`](artifacts/ecodetect/mobilenetv4_colab_extended_epochs/classification_report.txt), [`predictions.csv`](artifacts/ecodetect/mobilenetv4_colab_extended_epochs/predictions.csv) |
| YOLOv11 | [`results.png`](artifacts/ecodetect/yolov11/train/results.png), [`results.csv`](artifacts/ecodetect/yolov11/train/results.csv) | [`confusion_matrix.png`](artifacts/ecodetect/yolov11/train_test/confusion_matrix.png), [`confusion_matrix_normalized.png`](artifacts/ecodetect/yolov11/train_test/confusion_matrix_normalized.png) | [`evaluation_summary.json`](artifacts/ecodetect/yolov11/train/evaluation_summary.json), [`BoxPR_curve.png`](artifacts/ecodetect/yolov11/train_test/BoxPR_curve.png), [`BoxF1_curve.png`](artifacts/ecodetect/yolov11/train_test/BoxF1_curve.png) |

#### MobileNetV2 Training Curves

![MobileNetV2 EcoDetect training curves](artifacts/ecodetect/mobilenetv2/training_curves.png)

#### MobileNetV3Small Training Curves

![MobileNetV3Small EcoDetect training curves](artifacts/ecodetect/mobilenetv3/training_curves.png)

#### MobileNetV4 Conv Small Training Curves

![MobileNetV4 Conv Small EcoDetect training curves](artifacts/ecodetect/mobilenetv4/training_curves.png)

#### Best Saved MobileNetV4 Training Curves

![MobileNetV4 Colab best-F1 training curves](artifacts/ecodetect/mobilenetv4_colab_best_f1/training_curves.png)

#### YOLOv11 Training Curves

![YOLOv11 EcoDetect training results](artifacts/ecodetect/yolov11/train/results.png)

#### YOLOv11 Precision-Recall Curve

![YOLOv11 EcoDetect precision-recall curve](artifacts/ecodetect/yolov11/train_test/BoxPR_curve.png)
