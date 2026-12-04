# """Streamlit app: Bird vs Drone classification (+ optional YOLOv8 detection).

# Run:  streamlit run app.py
# Expects trained weights in ./models/:
#     best_classifier.pt   (saved by notebooks/01_classification_pytorch.ipynb)
#     yolov8_best.pt       (saved by notebooks/02_yolov8_detection.ipynb, optional)
# """
# from pathlib import Path

# import pandas as pd
# import streamlit as st
# import torch
# from PIL import Image
# from torchvision import transforms

# from models import build_model

# CLS_PATH = Path("models/best_classifier.pt")
# YOLO_PATH = Path("models/yolov8_best.pt")
# YOLO_IMGSZ = 416  # same size the detector was trained at
# UNCERTAIN_BELOW = 0.70  # below this confidence we tell the user not to trust the label

# st.set_page_config(page_title="Aerial Object Classifier", page_icon="🛰️", layout="wide")


# @st.cache_resource
# def load_classifier():
#     if not CLS_PATH.exists():
#         return None
#     ckpt = torch.load(CLS_PATH, map_location="cpu", weights_only=True)
#     model = build_model(ckpt["arch"], pretrained=False)
#     model.load_state_dict(ckpt["state_dict"])
#     model.eval()
#     tfm = transforms.Compose(
#         [
#             transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
#             transforms.ToTensor(),
#             transforms.Normalize(ckpt["mean"], ckpt["std"]),
#         ]
#     )
#     return model, tfm, ckpt["classes"], ckpt["arch"]


# @st.cache_resource
# def load_yolo():
#     if not YOLO_PATH.exists():
#         return None
#     try:
#         from ultralytics import YOLO
#     except ImportError:
#         return None
#     return YOLO(str(YOLO_PATH))


# def classify(image, bundle):
#     model, tfm, classes, _ = bundle
#     x = tfm(image).unsqueeze(0)
#     with torch.no_grad():
#         p_drone = torch.sigmoid(model(x)).item()
#     probs = {classes[0]: 1 - p_drone, classes[1]: p_drone}
#     label = max(probs, key=probs.get)
#     return label, probs[label], probs


# def detect(image, yolo, conf):
#     res = yolo.predict(image, conf=conf, imgsz=YOLO_IMGSZ, verbose=False)[0]  # PIL input is treated as RGB
#     annotated = res.plot()[:, :, ::-1]  # BGR -> RGB
#     rows = [
#         {"class": res.names[int(b.cls)], "confidence": round(float(b.conf), 3)}
#         for b in res.boxes
#     ]
#     return annotated, pd.DataFrame(rows)


# st.title("Aerial Object Classification and Detection")
# st.caption("Bird or Drone? Upload an aerial image.")

# cls_bundle = load_classifier()
# yolo_model = load_yolo()

# modes = []
# if cls_bundle:
#     modes.append("Classification")
# if yolo_model:
#     modes.append("Detection (YOLOv8)")
# if cls_bundle and yolo_model:
#     modes.append("Both")

# if not modes:
#     st.error(
#         "No trained models found. Put best_classifier.pt (and optionally "
#         "yolov8_best.pt) inside the models/ folder. Both are produced by the notebooks."
#     )
#     st.stop()

# with st.sidebar:
#     mode = st.radio("Mode", modes)
#     conf_thr = st.slider("Detection confidence threshold", 0.05, 0.95, 0.25, 0.05)
#     if cls_bundle:
#         st.markdown(f"Classifier: `{cls_bundle[3]}`")

# file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

# if file is None:
#     st.info("Upload a JPG or PNG to get a prediction.")
#     st.stop()

# image = Image.open(file).convert("RGB")
# left, right = st.columns(2)
# left.subheader("Input")
# left.image(image, use_container_width=True)

# with right:
#     if mode in ("Classification", "Both"):
#         label, conf, probs = classify(image, cls_bundle)
#         st.subheader("Classification")
#         st.metric("Prediction", label.upper(), f"{conf * 100:.1f}% confidence")
#         st.bar_chart(pd.Series(probs, name="probability"))
#         if conf < UNCERTAIN_BELOW:
#             st.warning("Low confidence. Treat this label as unreliable.")
#         st.caption(
#             "The classifier assumes one dominant object. For scenes with several "
#             "objects use detection mode."
#         )

#     if mode in ("Detection (YOLOv8)", "Both"):
#         annotated, table = detect(image, yolo_model, conf_thr)
#         st.subheader("Detection")
#         st.image(annotated, use_container_width=True)
#         if table.empty:
#             st.write("No objects detected at this threshold.")
#         else:
#             st.dataframe(table, use_container_width=True)


"""Streamlit app: Bird vs Drone classification (+ optional YOLOv8 detection).

Run:  streamlit run app.py
Expects trained weights in ./models/:
    best_classifier.pt   (saved by notebooks/01_classification_pytorch.ipynb)
    yolov8_best.pt       (saved by notebooks/02_yolov8_detection.ipynb, optional)
"""
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from models import build_model

CLS_PATH = Path("models/best_classifier.pt")
YOLO_PATH = Path("models/yolov8_best.pt")
YOLO_IMGSZ = 416  # same size the detector was trained at
UNCERTAIN_BELOW = 0.70  # below this confidence we tell the user not to trust the label

st.set_page_config(page_title="Aerial Object Classifier", page_icon="🛰️", layout="wide")


@st.cache_resource
def load_classifier():
    if not CLS_PATH.exists():
        return None
    ckpt = torch.load(CLS_PATH, map_location="cpu", weights_only=True)
    model = build_model(ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tfm = transforms.Compose(
        [
            transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize(ckpt["mean"], ckpt["std"]),
        ]
    )
    return model, tfm, ckpt["classes"], ckpt["arch"]


@st.cache_resource
def load_yolo():
    if not YOLO_PATH.exists():
        return None
    try:
        from ultralytics import YOLO
    except ImportError:
        return None
    return YOLO(str(YOLO_PATH))


def classify(image, bundle):
    model, tfm, classes, _ = bundle
    x = tfm(image).unsqueeze(0)
    with torch.no_grad():
        p_drone = torch.sigmoid(model(x)).item()
    probs = {classes[0]: 1 - p_drone, classes[1]: p_drone}
    label = max(probs, key=probs.get)
    return label, probs[label], probs


def detect(image, yolo, conf):
    res = yolo.predict(image, conf=conf, imgsz=YOLO_IMGSZ, verbose=False)[0]  # PIL input is treated as RGB
    annotated = res.plot()[:, :, ::-1]  # BGR -> RGB
    rows = [
        {"class": res.names[int(b.cls)], "confidence": round(float(b.conf), 3)}
        for b in res.boxes
    ]
    return annotated, pd.DataFrame(rows)


st.title("Aerial Object Classification and Detection")
st.caption("Bird or Drone? Upload an aerial image.")

cls_bundle = load_classifier()
yolo_model = load_yolo()

modes = []
if cls_bundle:
    modes.append("Classification")
if yolo_model:
    modes.append("Detection (YOLOv8)")
if cls_bundle and yolo_model:
    modes.append("Both")

if not modes:
    st.error(
        "No trained models found. Put best_classifier.pt (and optionally "
        "yolov8_best.pt) inside the models/ folder. Both are produced by the notebooks."
    )
    st.stop()

with st.sidebar:
    mode = st.radio("Mode", modes)
    conf_thr = 0.25
    if yolo_model:
        conf_thr = st.slider("Detection confidence threshold", 0.05, 0.95, 0.25, 0.05)
    else:
        st.caption(f"Detection is off: {YOLO_PATH} not found or ultralytics not installed.")
    if cls_bundle:
        st.markdown(f"Classifier: `{cls_bundle[3]}`")

file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Upload a JPG or PNG to get a prediction.")
    st.stop()

image = Image.open(file).convert("RGB")
left, right = st.columns(2)
left.subheader("Input")
left.image(image, use_container_width=True)

with right:
    if mode in ("Classification", "Both"):
        label, conf, probs = classify(image, cls_bundle)
        st.subheader("Classification")
        st.metric("Prediction", label.upper(), f"{conf * 100:.1f}% confidence")
        st.bar_chart(pd.Series(probs, name="probability"))
        if conf < UNCERTAIN_BELOW:
            st.warning("Low confidence. Treat this label as unreliable.")
        st.caption(
            "The classifier assumes one dominant object. For scenes with several "
            "objects use detection mode."
        )

    if mode in ("Detection (YOLOv8)", "Both"):
        annotated, table = detect(image, yolo_model, conf_thr)
        st.subheader("Detection")
        st.image(annotated, use_container_width=True)
        if table.empty:
            st.write("No objects detected at this threshold.")
        else:
            st.dataframe(table, use_container_width=True)

    if mode == "Both":
        detected = set(table["class"]) if not table.empty else set()
        if label not in detected:
            st.warning(
                f"The classifier says {label}, but the detector found no {label} at this threshold. "
                "The two models disagree, so treat this result as uncertain."
            )