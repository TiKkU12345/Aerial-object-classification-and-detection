Model Comparison Report: Aerial Object Classification and Detection (Bird vs Drone)

Items marked TODO need your own measurement or link. Every other number comes from the notebook outputs.

1. Problem and data

Task: decide whether an image shows a bird or a drone (classification) and locate every such object (detection).

Classification dataset (folders per class): train 1414 bird / 1248 drone, valid 217 / 225, test 121 / 94. Bird:drone ratio per split is 1.13 (train), 0.96 (valid), 1.29 (test), so accuracy alone is not enough; drone recall and F1 are reported as well.

Detection dataset (Roboflow "drones and birds", YOLO format, CC BY 4.0): train 2728 images / 3923 boxes, valid 415 images / 663 boxes, test 224 images / 273 boxes.

Box counts per class (train): 2566 bird, 1357 drone.
81 images have empty label files (background images). They were kept so the model learns what not to detect.
Median box area: bird about 5% of the image, drone about 30%. A quarter of bird boxes are around 1% of the image or smaller.
400 of 2728 train images contain two or more boxes.

Data issues found and handled

The classification train split holds 2662 files but only 1530 unique source images, because flipped copies were exported by Roboflow. No source image appears in more than one split.
Images are already 416x416. They were resized to 224x224 for classification and kept at 416 for detection.
The Kaggle copy of the detection validation split has 415 images although 448 labels exist (33 images were lost at upload; train and test are complete). The validation split was used only for early stopping and checkpoint selection, so test results are not affected.
The images are mostly web photos, product shots, artwork and cards, not real aerial footage. See Limitations.
2. Setup

Framework: PyTorch (classification), Ultralytics YOLOv8n (detection). GPU: Tesla T4 on Kaggle.

Classification

Pixels scaled to [0, 1], then standardised with ImageNet mean and std.
Training augmentation: random resized crop (scale 0.7 to 1), horizontal flip, rotation up to 15 degrees, colour jitter. Validation and test: resize and normalise only.
Single-logit output, BCEWithLogitsLoss with pos_weight for the drone class, AdamW with weight decay 1e-4, ReduceLROnPlateau.
Custom CNN: 4 double-conv blocks (32, 64, 128, 256) with BatchNorm, global average pooling, dropout, dense head. Trained from scratch, lr 1e-3, up to 40 epochs.
Transfer learning (ResNet50, MobileNetV2, EfficientNet-B0): phase 1 trains only the new head (backbone frozen, lr 1e-3), phase 2 fine-tunes everything at lr 1e-4. Early stopping on validation loss.
The best model was chosen by validation F1. The test set was evaluated once, after all training.

Detection

YOLOv8n, pretrained COCO weights, imgsz 416, 60 epochs, batch 16, seed 42, default Ultralytics augmentation (mosaic, flip, HSV, scale).
Best checkpoint chosen by the validation split.
Re-running the whole notebook reproduced the validation metrics exactly (deterministic mode, fixed seed).
3. Classification results (test set, 215 images)
Model	Params (M)	Train time (min)	Val F1	Test acc	Precision	Drone recall	F1	Test errors
Custom CNN	1.21	13.9	0.9043	0.9163	0.9043	0.9043	0.9043	18
ResNet50	23.51	8.3	0.9956	0.9907	1.0000	0.9787	0.9892	2
MobileNetV2	2.23	2.7	0.9866	0.9814	1.0000	0.9574	0.9783	4
EfficientNet-B0	4.01	2.8	0.9866	0.9860	0.9892	0.9787	0.9840	3

Confusion matrices (rows true bird / drone, columns predicted bird / drone): Custom CNN [[112, 9], [9, 85]], ResNet50 [[121, 0], [2, 92]], MobileNetV2 [[121, 0], [4, 90]], EfficientNet-B0 [[120, 1], [2, 92]].

95% Wilson confidence intervals for test accuracy (n = 215): Custom CNN 87.2 to 94.6%, ResNet50 96.7 to 99.7%, MobileNetV2 95.3 to 99.3%, EfficientNet-B0 96.0 to 99.5%.

Inference latency of the classifiers was not measured. (YOLOv8n took about 2.9 ms per image on the T4, see Section 5.)

Figures: outputs/confusion_matrices.png, outputs/training_curves.png, outputs/misclassified.png.

4. Analysis (classification)
Transfer learning clearly beats training from scratch. The three pretrained models reach 98.1 to 99.1% test accuracy against 91.6% for the custom CNN. The custom CNN also trained longest (13.9 min) and was still improving when it hit the 40-epoch cap, with a noisy validation curve.
The three pretrained models are statistically indistinguishable. ResNet50 made 2 errors, EfficientNet-B0 3, MobileNetV2 4. Their confidence intervals overlap almost entirely. ResNet50 was selected because it had the best validation F1, not because it is proven better.
Cost matters more than the last percent. MobileNetV2 has about a tenth of ResNet50's parameters and reached similar accuracy in about a third of the training time, so it is the more sensible choice for a CPU deployment. ResNet50 is saved as best_classifier.pt because the selection rule was fixed before looking at test results.
Overfitting is small. Train minus validation accuracy at the best epoch is 0.4 to 0.9 points for the pretrained models and 3.1 points for the custom CNN. Validation to test accuracy changes by 0.0 to 0.5 points for the pretrained models (the custom CNN scored 1.6 points higher on test than on validation, which is noise).
Error pattern. Precision for drone is 1.0 for ResNet50 and MobileNetV2 (no bird was called a drone); all their errors are missed drones. ResNet50's two errors: one image where the drone is not visible and only a caption mentions it, and one wide quarry photo where the drone is tiny, classified as bird with 100% confidence. A threshold change would not fix the second case; it needs a detector.
5. Detection results (YOLOv8n)

Test split (224 images, 273 boxes), best checkpoint:

Class	Images	Boxes	Precision	Recall	mAP50	mAP50-95
all	224	273	0.872	0.760	0.814	0.522
bird	121	177	0.848	0.627	0.734	0.441
drone	94	96	0.896	0.893	0.894	0.603

Validation split gave mAP50 0.830 and mAP50-95 0.521, close to test, so there is no sign of overfitting to the checkpoint choice. Speed on the T4: 0.5 ms preprocess, 2.9 ms inference, 1.9 ms postprocess per image.

Analysis

Drone detection is good (recall 0.89). Bird recall is much lower (0.63) with precision 0.85, so the detector misses birds more often than it invents them.
This is the opposite of what class imbalance would suggest (drone is the minority class). A likely explanation, not proven, is object size and crowding: bird boxes are much smaller (median about 5% of the image against about 30% for drones) and birds appear in groups (1.46 boxes per image in test against 1.02 for drones). Per-class confusion matrices and a size-bucketed evaluation would be needed to confirm it.
Training and validation losses kept falling after epoch 50 while validation mAP stayed flat around 0.81 to 0.83, so more epochs would not help. Larger gains would need a bigger model (YOLOv8s), higher input resolution, or better data for small birds. These were not tried.
The classifier and the detector are not directly comparable. Classification images contain one dominant object; detection images contain several, small objects, and mAP is a stricter metric than accuracy.

Figures: outputs/yolo_predictions.png, outputs/det_eda.png, and the run folder plots results.png, confusion_matrix_normalized.png, PR_curve.png.

6. Real-world check (own photos, outside the dataset)

Ten photos collected by the author outside the Roboflow data (6 bird, 4 drone), run with check_folder.py. Classifier: ResNet50 (best_classifier.pt). Detector: YOLOv8n at confidence 0.25 and input size 416, image-level result = class of the most confident box; no box counts as wrong. One bird photo (a small distant bird under the moon) was deliberately placed in the drone folder to create confusion; for scoring it is counted as a bird, which is its true label. Per-image results: outputs/realworld_check.csv (produced after moving that photo to the bird folder).

	Bird (6 images)	Drone (4 images)	Total	95% Wilson interval
Classifier correct	4	1	5 / 10	24 to 76%
Detector correct	3	3	6 / 10	31 to 83%
The classifier called 3 of the 4 drones "bird" with confidence between 0.978 and 0.999, and 2 of the 6 birds "drone" at about 0.78 to 0.80. On these images its confidence says nothing about correctness.
The detector gave confidences between 0.39 and 0.70. It found nothing in 2 bird images, called the distant bird a drone (0.459) and one drone a bird (0.389).
The classifier scored 98 to 99% on the in-distribution test set but 5 of 10 here. If it were really that accurate on such images, 5 errors in 10 would be extremely unlikely, so there is a clear distribution shift between the dataset and these photos.
Likely main cause (observed, not yet tested): in these photos the object is tiny, roughly 0.1 to 0.3% of the image area by eye, in a large tall phone photo of the sky. In the training data the median drone box covers about 30% of the image and even the smallest quarter of bird boxes are around 1% or less. The models learned close-up recognition, while the intended use (distant objects in the sky) looks like these photos.
Caveats: 10 images chosen by hand, labelled by the author. The difference between 5/10 and 6/10 is not statistically significant (the intervals overlap almost completely). A reliable estimate needs at least 50 images per class.
Consequence: the classifier alone should not be trusted on new kinds of images. The app offers detection, a "Both" mode that warns when the two models disagree, and a detection input size control for small objects.
Edge case, not scored: one extra photo (a silhouette against a dusk sky) is, according to the author, a combination of bird and drone, so neither label is clearly right. The classifier said drone (95.7 to 96.7% confidence); the detector found nothing at confidence 0.10 on the full image and drone at 0.254 on a tight crop. A two-class model must pick one label, and in Both mode the disagreement warning flagged the case. A "none of these / uncertain" output would be a better design for such inputs.
Next steps (not done): add training images with small distant objects, paste small objects onto sky backgrounds as augmentation, or split large images into tiles before detection.
7. Limitations
Most images are close-up photos, product shots, drawings and cards, not true aerial footage. High accuracy here does not show the models work on real surveillance video; this was not tested.
Test sets are small (215 classification images, 224 detection images, 96 drone boxes). One image changes accuracy by about 0.5 points.
The detection validation split is 415 of 448 images (see Section 1).
Some labels are ambiguous (a drone mentioned only in a caption, birds drawn on cards, tiny distant birds).
Classifier latency was not measured, and nothing was measured on the real deployment machine.
8. Deployment

Streamlit app (app.py) with three modes: classification (ResNet50, shows class probabilities and warns below 70% confidence), YOLOv8 detection with an adjustable confidence threshold, and both. Run with: streamlit run app.py (weights in models/best_classifier.pt and models/yolov8_best.pt).

Repository: TODO
Demo video: TODO