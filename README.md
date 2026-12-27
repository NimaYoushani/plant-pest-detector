<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:14532D,55:15803D,100:A3E635&height=180&section=header&text=Citrus%20Pest%20Detector&fontSize=40&fontColor=FFFFFF&fontAlignY=38&desc=Offline%20Image-Based%20Pest%20Recognition&descAlignY=60&descSize=15" alt="Citrus Pest Detector banner" width="100%" />
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-Application-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/ONNX%20Runtime-Inference-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" />
  <img src="https://img.shields.io/badge/CustomTkinter-Desktop%20UI-2E8B57?style=for-the-badge" alt="CustomTkinter" />
  <img src="https://img.shields.io/badge/Offline-Local%20Inference-0F766E?style=for-the-badge" alt="Offline inference" />
</p>

# Citrus Pest Detector

**An offline desktop application that analyses a citrus-pest image and presents a predicted class, confidence score, and control recommendation.**

The application runs model inference locally with ONNX Runtime and keeps a record of detections.

## ✨ Features

- Select a pest image and run local inference.
- Display the predicted class and confidence.
- Show a suggested control recommendation.
- Keep a detection history.
- Work offline after the required files and dependencies are installed.

## 🐛 Supported classes

The current model contains these five classes:

1. *Chrysomphalus dictyospermi*
2. *Icerya purchasi*
3. *Lepidosaphes beckii*
4. *Pulvinaria aurantii*
5. *Ceroplastes sinensis*

## 🧰 Technology

- Python and CustomTkinter
- ONNX Runtime
- NumPy and Pillow
- ONNX model: **pest_model.onnx**
- Class and recommendation metadata: **pests.json**

## 🚀 Run locally

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

On Windows, you can also try the provided launcher: **run_app.bat**.

## 🧠 Model notes

- Input size: **224 × 224** pixels.
- Input preprocessing: ImageNet normalisation.
- Reported validation accuracy: approximately **71%**.
- The ONNX model is included in this repository; the original training dataset and training code are not.

## ⚠️ Important limitations

This is a proof-of-concept classification aid, not a definitive diagnosis. Model predictions can be wrong, especially for poor-quality images, unseen conditions, or pests outside the supported classes. Confirm important findings and treatment decisions with a qualified agricultural expert; do not rely on the prediction alone.

---

<p align="center"><sub>Local image inference for citrus pest recognition experiments.</sub></p>