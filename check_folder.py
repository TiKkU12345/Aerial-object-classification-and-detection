"""Quick real-world check on your own images (not from the training dataset).

Folder layout:
    realworld/
        bird/    your bird photos (.jpg .jpeg .png .webp)
        drone/   your drone photos

Run:
    python check_folder.py realworld

Writes outputs/realworld_check.csv and prints, for the classifier and for the
detector, how many images were right. Detector result is image level: the class
of the most confident box, or "none" when nothing is detected (counted as wrong).
A small sample only shows whether a problem exists; it does not give a reliable accuracy.
"""
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from models import build_model

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DET_CONF = 0.25
YOLO_IMGSZ = 416


def main(root):
    root = Path(root)
    ckpt = torch.load("models/best_classifier.pt", map_location="cpu", weights_only=True)
    clf = build_model(ckpt["arch"], pretrained=False)
    clf.load_state_dict(ckpt["state_dict"])
    clf.eval()
    tfm = transforms.Compose(
        [
            transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize(ckpt["mean"], ckpt["std"]),
        ]
    )

    yolo = None
    try:
        from ultralytics import YOLO

        yolo = YOLO("models/yolov8_best.pt")
    except Exception as err:
        print("Detector not available, classifier only:", err)

    rows = []
    for true in ["bird", "drone"]:
        folder = root / true
        if not folder.is_dir():
            print(f"Missing folder: {folder}")
            continue
        for f in sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS):
            img = Image.open(f).convert("RGB")
            with torch.no_grad():
                p_drone = torch.sigmoid(clf(tfm(img).unsqueeze(0))).item()
            det_pred, det_conf = "none", 0.0
            if yolo is not None:
                res = yolo.predict(img, conf=DET_CONF, imgsz=YOLO_IMGSZ, verbose=False)[0]
                if len(res.boxes):
                    top = int(res.boxes.conf.argmax())
                    det_pred = res.names[int(res.boxes.cls[top])]
                    det_conf = float(res.boxes.conf[top])
            rows.append(
                {
                    "file": f.name,
                    "true": true,
                    "classifier": "drone" if p_drone >= 0.5 else "bird",
                    "classifier_conf": round(max(p_drone, 1 - p_drone), 3),
                    "detector": det_pred,
                    "detector_conf": round(det_conf, 3),
                }
            )

    if not rows:
        print("No images found. Put photos in realworld/bird and realworld/drone.")
        return

    df = pd.DataFrame(rows)
    df["classifier_ok"] = df["classifier"] == df["true"]
    df["detector_ok"] = df["detector"] == df["true"]
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/realworld_check.csv", index=False)

    print(df.to_string(index=False))
    print()
    n = len(df)
    print(f"Images: {n} ({(df.true == 'bird').sum()} bird, {(df.true == 'drone').sum()} drone)")
    print(f"Classifier correct: {df.classifier_ok.sum()}/{n}")
    print(df.groupby("true").classifier_ok.agg(["sum", "count"]).rename(columns={"sum": "correct", "count": "total"}))
    if yolo is not None:
        print(f"Detector correct (top box): {df.detector_ok.sum()}/{n}, nothing detected: {(df.detector == 'none').sum()}")
        print(df.groupby("true").detector_ok.agg(["sum", "count"]).rename(columns={"sum": "correct", "count": "total"}))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "realworld")
