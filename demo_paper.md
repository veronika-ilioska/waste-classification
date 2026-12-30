# Evaluating Class Granularity, Data Stratification, and Prediction Scoring for Waste Instance Segmentation

**Authors:** [Add names]  
**Affiliation:** [Add university and department]  
**Status:** Working manuscript; incomplete experiments and unverified metadata are marked explicitly.

## Abstract

Waste instance segmentation requires locating individual objects, identifying their categories, and predicting their pixel masks in cluttered scenes. This study examines Mask R-CNN under different label taxonomies, image-splitting procedures, and prediction-ranking scores. We consider grouped TACO-10 labels, the original TACO categories, and the four material classes of ZeroWaste-f. We compare class confidence, litter confidence, and the ratio of class to background confidence using fixed trained checkpoints. Previously documented TACO-10 experiments achieved mean mask average precision (AP) of 24.12 with random splitting and 25.57 with dominant-class stratification when using ratio scoring. The all-class random experiment achieved 16.03 mask AP with ratio scoring, compared with 15.60 for class scoring and 15.49 for litter scoring. A separate ZeroWaste model achieved 33.86 mask AP and 32.95 bounding-box AP under standard COCO evaluation. Under the alternative scoring protocol, class scoring achieved the highest four-class ZeroWaste mask AP (29.08), while ratio scoring achieved the highest classless mask AP (38.23). Thus, the best scoring method depended on the evaluation task in this run. Final all-class stratified results have not yet been supplied for this manuscript. Differences in taxonomy, dataset difficulty, and evaluation postprocessing prevent direct ranking of all experiments by their absolute AP values.

**Keywords:** waste segmentation; Mask R-CNN; TACO; ZeroWaste; class imbalance; stratification; prediction scoring.

## 1. Introduction

Computer vision can support waste monitoring and sorting by identifying waste objects and estimating their spatial extent. Instance segmentation is useful when individual object boundaries matter, particularly in scenes containing overlapping or deformable items. Waste datasets nevertheless differ in scene composition and label definitions: an outdoor litter taxonomy and a material-based industrial sorting taxonomy represent different recognition tasks.

This project investigates how experimental choices affect the measured performance of Mask R-CNN. Grouping categories can change class imbalance and the difficulty of assigning a correct label. Image stratification can change the distribution of objects available for training and evaluation. Prediction scoring changes the ordering of detections used to calculate AP, even when the model weights are fixed.

The study addresses four research questions:

1. **RQ1 — Splitting:** How do random and dominant-class-stratified image splits compare within a fixed TACO taxonomy?
2. **RQ2 — Granularity:** How does performance differ between grouped TACO-10 and the original TACO categories?
3. **RQ3 — Scoring:** How do class, litter, and ratio scores affect AP for a fixed model and test set?
4. **RQ4 — Dataset setting:** Does the ranking of scoring methods observed on TACO also occur on ZeroWaste?

The contribution is an empirical comparison of existing methods. The scoring formulas originate in the TACO work [1]; this study does not propose them as new algorithms. Published baselines provide context, while comparisons between consistently evaluated project experiments support the main analysis.

## 2. Related Work

Mask R-CNN [3] predicts bounding boxes, category labels, and instance masks. The project uses a torchvision implementation with a ResNet-50 feature pyramid backbone and COCO-pretrained initialization.

TACO [1] provides litter annotations in contextual scenes and investigates alternative scores for ranking detections. Its grouped TACO-10 task provides a reference for our grouped-label experiments. We additionally evaluate the original category taxonomy to examine a finer-grained recognition setting.

ZeroWaste [2] addresses waste detection and segmentation in cluttered industrial sorting scenes. Its four foreground categories are rigid plastic, cardboard, metal, and soft plastic. The original paper reports detection benchmarks and separate semantic segmentation experiments. We distinguish those tasks when interpreting our instance segmentation results.

## 3. Datasets and Experimental Design

### 3.1. TACO taxonomies

The TACO-10 configuration groups annotations into Bottle, Bottle cap, Can, Cigarette, Cup, Lid, Other Litter, Plastic bag + wrapper, Pop tab, and Straw. The all-class configuration preserves original annotation names using `taxonomy: category-field` and `category_field: name`.

**To verify before submission:** record the annotation version or checksum, total usable image count, original category count, and class frequencies from the actual run artifacts. Do not infer usable counts solely from a dataset publication: loader filtering can affect them.

### 3.2. Repeated random and stratified splits

The corrected project protocol uses ten repeated train/validation/test splits with seeds 42–51 and nominal proportions of 80/10/10. These are repeated holdout experiments, not disjoint ten-fold cross-validation.

Random splitting samples images without explicit class balancing. Stratification assigns each image to its most frequent annotated category and divides the resulting groups across subsets. Per-group rounding and minimum-count handling make the final proportions approximate. An image can contain multiple categories, so this procedure does not preserve the full distribution of every object class. Rare categories can still be missing from individual test subsets.

For a controlled taxonomy comparison, use identical image IDs across TACO-10 and all-class experiments. In particular, stratification based on different label taxonomies can produce different image assignments. The current taxonomy comparisons must therefore be treated as descriptive unless matching split manifests establish otherwise.

Older four-partition experiments in the repository are excluded from the main comparison because each model trained on only a subset of the intended training images.

### 3.3. ZeroWaste-f

The downloaded ZeroWaste-f archive contains 3,002 training images, 572 validation images, and 929 test images. The project preserves these official splits. Images are read from their split-specific directories because filenames are not globally unique.

The ZeroWaste model is trained independently for four material classes plus background. It is not the TACO-trained checkpoint evaluated on another dataset. Consequently, the present study examines whether scoring trends recur in another setting; it does not measure cross-dataset transfer without additional experiments.

## 4. Methods

### 4.1. Model and training

Both pipelines use Mask R-CNN ResNet-50/FPN, initialized from COCO weights, with output heads adapted to the selected taxonomy. Checkpoints are selected by validation mask AP, never by test AP.

| Setting | TACO configuration | ZeroWaste configuration |
|---|---|---|
| Maximum epochs | 100 | 30 |
| Batch size | 2 | 2 |
| Optimizer | SGD | SGD |
| Initial learning rate | 0.001 | 0.0025 |
| Momentum | 0.9 | 0.9 |
| Weight decay | 0.0005 | 0.0005 |
| Learning-rate schedule | Warmup followed by cosine decay | Step decay every 10 epochs, factor 0.1 |
| Early-stopping patience | 5 epochs | 7 epochs |
| Checkpoint selection | Validation mask AP | Validation mask AP |
| Repetitions | 10 repeated image splits | One supplied training run |

These settings describe the project configuration. Before submission, reconcile them with the exact configurations and code revisions used for each reported checkpoint, especially the earlier TACO-10 runs.

TACO augmentation includes horizontal flips, rotations, object-centered crops, color adjustments, blur, and noise. ZeroWaste training uses random horizontal flips. Thus, comparisons between the datasets include different augmentation and training settings as well as different data.

**Hardware and software:** training was run on the university server `cuda4`. [Add GPU model, GPU memory, Python/PyTorch/torchvision versions, CUDA version, code commit, and runtime from server logs. The hostname is not a GPU specification.]

### 4.2. Prediction-ranking scores

Let `p_bg` be the background probability and `p_c` the probability of the selected foreground class. Following the scoring approach in TACO [1], we evaluate:

```text
class_score  = p_c
litter_score = 1 - p_bg
ratio_score  = p_c / (p_bg + 0.0001)
```

Ratio scores are unbounded ranking values, not probabilities. All three scores are extracted from the same trained model; changing the ranking method does not require retraining.

The project scorer selects proposals whose highest-probability class is foreground, applies a common class-score threshold of 0.001, and performs class-aware nonmaximum suppression using class score. Each score then ranks the surviving candidates and selects up to 100 detections per image. The foreground mask probability threshold is 0.5. This protocol is held fixed across scoring methods.

Standard torchvision inference expands foreground-class candidates rather than using this foreground-argmax procedure. Its AP is therefore reported separately; standard inference and the scoring experiment are not interchangeable baselines.

### 4.3. Class-aware and classless evaluation

Class-aware evaluation requires the predicted category to match the annotated category. Classless evaluation uses COCO `useCats=0`, evaluating waste localization regardless of material label. The classless experiment retains the same predicted objects and does not perform an additional NMS step after ignoring categories.

The ZeroWaste scoring evaluator reports both variants. Classless TACO results are not supplied in the current results table and must not be inferred from its class-aware AP.

## 5. Evaluation and Statistical Analysis

The primary metric is COCO mask AP averaged over IoU thresholds from 0.50 to 0.95 in increments of 0.05. We additionally report AP50, AP75, object-size-specific AP, bounding-box AP, and per-class AP. Scores are presented on a 0–100 scale. AP is not classification accuracy. A class without evaluable ground truth is excluded from the corresponding COCO average rather than assigned zero AP.

For TACO, available summaries report means and nominal 95% confidence-interval half-widths across repeated splits. The precise interval estimator must be documented from the saved implementation before publication. Repeated splits reuse images, so their scores are not fully independent. Reported intervals should not be treated as proof of statistical significance or as directly comparable with the publication's uncertainty values without checking both methods.

For scoring comparisons, calculate paired differences within each split:

```text
delta_ratio_i  = AP_ratio_i - AP_class_i
delta_litter_i = AP_litter_i - AP_class_i
```

Report the mean difference, variability, and number of splits showing improvement. Any inferential procedure must account for the dependence introduced by overlapping splits. Choosing the best scoring method after examining test results is exploratory; a final confirmatory choice should be made using validation data.

The supplied ZeroWaste results come from one trained checkpoint. They do not estimate training-seed variability, and no across-run confidence interval is assigned to them.

## 6. Results

### 6.1. TACO prediction-scoring comparison

**Table 1.** Mask AP for the published TACO-10 baseline and project experiments. Project `+/-` entries are reported 95% interval half-widths. Publication values retain their published uncertainty notation. Pending values indicate missing results, not zero performance.

| Experiment | Split method | Class score | Litter score | Ratio score |
|---|---|---:|---:|---:|
| Published TACO-10 [1] | Paper protocol | 17.60 +/- 1.60 | 18.40 +/- 1.50 | 19.40 +/- 1.50 |
| Project TACO-10 | Random | 23.42 +/- 2.56 | 23.80 +/- 2.84 | 24.12 +/- 2.78 |
| Project TACO-10 | Dominant-class stratified | 24.67 +/- 1.68 | 25.28 +/- 1.56 | 25.57 +/- 1.69 |
| Project all classes | Random | 15.60 +/- 2.12 | 15.49 +/- 2.19 | 16.03 +/- 2.15 |
| Project all classes | Dominant-class stratified | Pending | Pending | Pending |

Ratio scoring has the highest reported mean in each completed project experiment. Its mean improvement over class scoring is 0.70 AP points for random TACO-10, 0.90 for stratified TACO-10, and 0.43 for the all-class random run. Litter scoring is slightly below class scoring in the all-class experiment, showing that the ordering of the two methods is not uniform across configurations.

Within TACO-10, stratified splitting has higher reported means than random splitting by 1.25, 1.48, and 1.45 AP points for class, litter, and ratio scores. These differences describe the observed experiments; they do not establish a universal benefit from stratification.

The strongest documented TACO-10 mean is 25.57 ratio-score AP, compared with the paper's 19.40. This 6.17-point difference is a contextual comparison rather than a controlled reproduction, because the training, implementation, and split procedures differ.

The lower all-class AP should not be interpreted as a direct regression against TACO-10. The all-class model must distinguish more specific labels, and the effective set of evaluable categories can vary across test splits. A causal claim about grouping requires matched image splits and otherwise controlled training.

### 6.2. Standard COCO evaluation

**Table 2.** Standard evaluation, kept separate from the scoring protocol in Table 1. All-class TACO values are repeated-run means; ZeroWaste values are from one checkpoint selected at epoch 11.

| Dataset/configuration | Split | Box AP | Mask AP | Mask AP50 | Mask AP75 |
|---|---|---:|---:|---:|---:|
| TACO all classes, random | Test, mean | 16.07 +/- 2.27 | 17.60 +/- 2.58 | Not supplied | Not supplied |
| ZeroWaste, four classes | Validation | 25.57 | 25.59 | 42.28 | 26.17 |
| ZeroWaste, four classes | Test | 32.95 | 33.86 | 50.03 | 36.47 |

The ZeroWaste test scores exceed validation scores for the selected checkpoint. Different split composition may contribute, but the results alone do not establish a cause. Checkpoint selection was based on validation performance, not this test advantage.

Absolute AP values in this table should not be used to rank dataset difficulty or claim that one model generalizes better across datasets.

### 6.3. ZeroWaste scoring comparison

**Table 3.** ZeroWaste mask-scoring results on all 929 test images using the same `best_model.pth` checkpoint. Values were transcribed from the supplied `score_comparison/test/results.md` server report. All entries are percentages from one trained model; no across-run uncertainty is estimated. Bold values mark the best result within each evaluation task.

| Evaluation task | Ranking score | Mask AP | Mask AP50 | Mask AP75 |
|---|---|---:|---:|---:|
| Four-class | Class | **29.08** | **42.34** | **31.57** |
| Four-class | Litter | 28.57 | 41.05 | 31.35 |
| Four-class | Ratio | 28.63 | 41.22 | 31.41 |
| Classless | Class | 37.12 | 54.80 | 40.81 |
| Classless | Litter | 38.12 | 55.87 | 42.12 |
| Classless | Ratio | **38.23** | **56.05** | **42.23** |

For four-class evaluation, class scoring exceeds litter and ratio scoring by 0.51 and 0.45 mask AP points, respectively. For classless evaluation, ratio scoring exceeds class scoring by 1.11 points and litter scoring by 0.11 points. The same within-task ordering holds for AP50 and AP75.

For RQ4, the ratio-score advantage observed in the completed class-aware TACO experiments does not carry over to four-class ZeroWaste evaluation in this run. Ratio scoring is strongest when ZeroWaste material labels are ignored. This suggests task-dependent scoring behavior, rather than a universally best score. These are descriptive differences from a single checkpoint; statistical significance and consistency across training seeds have not been established.

The standard ZeroWaste mask AP of 33.86 in Table 2 is not the baseline for these gains: Table 3 uses foreground-argmax candidate selection, whose class-score AP is 29.08. Classless and four-class AP also measure different matching tasks, so their absolute difference should not be interpreted as an isolated measure of classification error.

### 6.4. Per-class and object-size results

**Table 4.** ZeroWaste standard instance-mask AP by class.

| Class | Validation AP | Test AP |
|---|---:|---:|
| Rigid plastic | 22.63 | 29.48 |
| Cardboard | 37.91 | 39.04 |
| Metal | 11.91 | 30.37 |
| Soft plastic | 29.93 | 36.57 |

Cardboard has the highest test mask AP. Metal shows a substantial validation-to-test difference, motivating inspection of class support, object size, and scene composition before attributing that difference to model behavior.

**Table 5.** ZeroWaste standard test AP by object size.

| Prediction type | Small AP | Medium AP | Large AP |
|---|---:|---:|---:|
| Bounding box | 3.06 | 17.37 | 35.71 |
| Instance mask | 0.67 | 13.41 | 37.87 |

Small objects remain a major weakness in this run. Include the number of objects in each size group before drawing broader conclusions about their relative difficulty.

**Planned figure:** show original images, ground-truth masks, and predictions for representative TACO and ZeroWaste cases. Include successful detections, missed small objects, material confusions, and overlapping objects. State the selection procedure and visualization threshold to avoid presenting only favorable examples.

## 7. Discussion and Limitations

### 7.1. Scoring effects

The completed TACO experiments consistently favor ratio scoring in mean AP, although the gains over class scoring are modest. Ratio scoring incorporates both foreground-class confidence and background rejection. The present results support further investigation of that combination, but do not establish statistical significance or a universal advantage.

### 7.2. Split and taxonomy effects

Dominant-class stratification changes the data distribution seen during training and evaluation. It is not a balancing method for every annotation in a multilabel image. Taxonomy changes can also alter the stratification buckets themselves. Consequently, taxonomy and split effects must be separated with matched manifests if the final paper seeks controlled causal conclusions.

### 7.3. Interrupted training

The all-class random experiment encountered a disk-space failure during validation after epoch 28 of split 4. Recovery used `--resume`, which evaluated that split's existing best checkpoint rather than restoring optimizer and scheduler state and continuing training. This makes the split's training history different from an uninterrupted execution of the intended procedure. The result is included transparently in this draft; rerunning split 4 under the intended stopping procedure would strengthen the final comparison.

### 7.4. Evidence and comparability

TACO-10 values are retained from the main README's previously documented corrected experiments. They must be checked against the corresponding server summaries before submission; older four-partition artifacts must not be substituted. All-class random scoring values and ZeroWaste standard and scoring-comparison metrics were supplied through server output in the project discussion. The final ZeroWaste ratio/classless row was truncated after AP75, but all three mask metrics required for Table 3 were visible; no missing size-specific values were inferred. Their source files should be archived locally for reproducibility.

Published baselines use their own software, augmentation, and training schedules. Matching AP definitions does not make these experiments exact reproductions. Separate models trained on separate datasets also do not demonstrate cross-dataset transfer. No conclusion about the missing all-class stratified results is drawn in this draft. ZeroWaste scoring conclusions are limited to the supplied single-checkpoint experiment.

## 8. Conclusion

The available experiments show that label taxonomy, image splitting, and prediction ranking materially affect the interpretation of waste instance-segmentation results. Ratio scoring has the highest observed mean mask AP in the completed TACO scoring experiments, and stratified TACO-10 runs have higher reported means than random runs. A separately trained ZeroWaste model achieves 33.86 standard mask AP, with substantially weaker performance on small objects. The ZeroWaste scoring experiment favors class score for four-class masks and ratio score for classless masks, indicating that the observed TACO ranking is not universal across tasks. Final conclusions about all-class stratification require the remaining report; stronger scoring claims require additional repetitions and paired analyses. The study's central value is a transparent comparison under explicitly stated protocols, rather than an unrestricted comparison of AP across incompatible settings.

## 9. Reproducibility and Completion Checklist

- Archive the corrected TACO-10 random and stratified `paper_score_summary.json` files and per-split metrics.
- Archive the all-class random summaries and document or rerun the interrupted split 4.
- Add the all-class stratified summary and fill Table 1.
- Archive the original ZeroWaste scoring JSON/CSV files and verify the Table 3 transcription; its six rows are now filled from the server report.
- Verify annotation versions, class counts, image counts, and split manifests.
- Confirm training settings against each run's saved configuration and code revision.
- Record actual server GPU/software details and training/evaluation time.
- Compute paired scoring differences and clearly document uncertainty estimation.
- Add per-class support counts, qualitative figures, and failure analysis.
- Verify final bibliographic metadata and the published baseline's uncertainty definition.
- Revise the abstract and conclusion after replacing all pending values.

### Artifact locations

```text
TACO/train_taco_maskrcnn.py
TACO/config.yaml
TACO/config_all_classes_stratified.yaml
artifacts/taco/maskrcnn_all_classes_random_80_10_10_coco_metrics/paper_score_summary.json
artifacts/taco/maskrcnn_all_classes_stratified_80_10_10_coco_metrics/paper_score_summary.json
ZeroWaste/train_maskrcnn.py
ZeroWaste/report_results.py
ZeroWaste/evaluate_scores.py
artifacts/zerowaste/maskrcnn/paper_results/results.json
artifacts/zerowaste/maskrcnn/score_comparison/test/metrics.json
```

Paths identify expected project/server artifacts; listing a path does not imply that its completed results are already present in this local checkout.

## References

1. Pedro F. Proenca and Pedro Simoes. *TACO: Trash Annotations in Context for Litter Detection.* 2020. [Paper](https://arxiv.org/abs/2003.06975). [Dataset and code](https://github.com/pedropro/TACO).
2. Dina Bashkirova et al. *ZeroWaste Dataset: Towards Deformable Object Segmentation in Cluttered Scenes.* CVPR, 2022. [Paper](https://arxiv.org/abs/2106.02740). [Dataset](https://ai.bu.edu/zerowaste/).
3. Kaiming He, Georgia Gkioxari, Piotr Dollar, and Ross Girshick. *Mask R-CNN.* ICCV, 2017. [Paper](https://arxiv.org/abs/1703.06870).
4. Tsung-Yi Lin et al. *Microsoft COCO: Common Objects in Context.* ECCV, 2014. [Paper](https://arxiv.org/abs/1405.0312).
