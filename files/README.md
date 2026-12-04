# Aerial Object Classification and Detection (Bird vs Drone)

Classifies an aerial image as **bird** or **drone** (PyTorch CNNs) and locates every object with bounding boxes (YOLOv8).
Served through a Streamlit app.

## Why this matters
Birds near airports and wind farms are a collision risk. Drones in restricted airspace are a security risk.
The two look alike from a distance, so a reliable automatic separator is useful in both cases.

## Repository layout
| Path | What it is |
|---|---|
| `notebooks/01_classification_pytorch.ipynb` | EDA, preprocessing, Custom CNN, ResNet50, MobileNetV2, EfficientNet-B0, evaluation, comparison |
| `notebooks/02_yolov8_detection.ipynb` | YOLOv8 training and evaluation on the detection dataset |
| `models.py` | Architectures shared by the notebook and the app |
| `app.py` | Streamlit app (classification, detection, or both) |
| `REPORT.md` | Model comparison report (fill in after training) |
| `models/` | Trained weights go here (`best_classifier.pt`, `yolov8_best.pt`) |

## Datasets
* **Classification:** folders `train/`, `valid/`, `test/`, each with `bird/` and `drone/` (2662 / 442 / 215 images).
* **Detection:** Roboflow "drones and birds", YOLOv8 format, 3400 images (81 are background images with empty labels). On the Kaggle copy used for training, the validation split had 415 of 448 images (33 lost at upload).
  License CC BY 4.0. Source: https://universe.roboflow.com/new-workspace-x00wt/drones-and-birds-0muie

## How to reproduce
1. Open each notebook on Colab or Kaggle with a GPU runtime and set `DATA_SOURCE` in the config cell.
2. Run notebook 01, then notebook 02. Use `QUICK_RUN = True` first to check the pipeline end to end.
3. Copy `best_classifier.pt` and `yolov8_best.pt` into `models/`.
4. Locally:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```

## Method (short)
* Pixels scaled to [0, 1], standardised with ImageNet statistics, resized to 224x224 for classification and 416x416 for detection.
* Augmentation on the training split only: random resized crop, flip, rotation, colour jitter.
* Single-logit output with `BCEWithLogitsLoss` and a `pos_weight` for the drone class.
* Transfer learning in two phases: frozen backbone (head only), then full fine-tuning at a 10x lower learning rate.
* Early stopping and checkpointing on validation loss. The best model is chosen by validation F1.
* The test set is used once, at the end.

## Results
Classification, test set (215 images):

| Model | Test acc | Drone recall | F1 | Params (M) | Train time (min) |
|---|---|---|---|---|---|
| Custom CNN | 0.9163 | 0.9043 | 0.9043 | 1.21 | 13.9 |
| ResNet50 | 0.9907 | 0.9787 | 0.9892 | 23.51 | 8.3 |
| MobileNetV2 | 0.9814 | 0.9574 | 0.9783 | 2.23 | 2.7 |
| EfficientNet-B0 | 0.9860 | 0.9787 | 0.9840 | 4.01 | 2.8 |

The three pretrained models are statistically indistinguishable on 215 test images (errors: 2, 4 and 3). ResNet50 was selected by validation F1.

Detection, YOLOv8n, test set (224 images):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.872 | 0.760 | 0.814 | 0.522 |
| bird | 0.848 | 0.627 | 0.734 | 0.441 |
| drone | 0.896 | 0.893 | 0.894 | 0.603 |

Full analysis in REPORT.md.

## Limitations
* The classifier assumes one dominant object per image. Use detection for multi-object scenes.
* Training images are 416x416 stretched crops from one source. Performance on other cameras, distances and lighting is untested.
* The training split contains flipped duplicates of the same source images, so it holds fewer unique images than files.

## Demo
Add the demo video link here.
