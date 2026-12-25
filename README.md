# Citrus Pest Detector

A desktop app that identifies citrus pests from a photo, shows the confidence and a control recommendation, and logs every detection. Runs fully offline.

**Stack:** Python, ONNX Runtime, CustomTkinter, NumPy, Pillow

## Classes
- Chrysomphalus dictyospermi
- Icerya purchasi
- Lepidosaphes beckii
- Pulvinaria aurantii
- Ceroplastes sinensis

## Run
```bash
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py```

## Model
Input is a 224×224 ImageNet-normalised image. Validation accuracy is about 71%, so treat results as a proof of concept and confirm with an agricultural expert. The training set and training code are not part of this repository.
