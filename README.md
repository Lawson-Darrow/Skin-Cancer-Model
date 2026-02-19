# Skin Cancer Detection CNN (HAM10000)

This project trains a binary skin lesion classifier (benign vs malignant) using transfer learning with EfficientNetB0 and MobileNetV2 on the HAM10000 dataset.

## Project Structure

```
CNN for Skincancer/
  notebooks/
  src/
    config.py
    data_download.py
    data_loader.py
    model.py
    train.py
    evaluate.py
    export.py
  requirements.txt
```

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Download (HAM10000)

The code supports two download modes:

- Preferred: use `isic` CLI with collection ID `212`
- Fallback: place HAM10000 metadata and images manually under `data/raw/`

Run:

```bash
python -m src.data_download --collection-id 212 --output-dir data/raw
```

## Train Models

Train both backbones with two-stage transfer learning:

```bash
python -m src.train --model-name efficientnetb0
python -m src.train --model-name mobilenetv2
```

## Evaluate

```bash
python -m src.evaluate --model-path models/efficientnetb0_best.keras --model-name efficientnetb0
python -m src.evaluate --model-path models/mobilenetv2_best.keras --model-name mobilenetv2
```

## Export to TensorFlow Lite

FP32 and INT8 quantized exports:

```bash
python -m src.export --model-path models/efficientnetb0_best.keras --model-name efficientnetb0
```

## Label Mapping

HAM10000 classes are mapped to binary labels:

- Malignant: `mel`, `bcc`, `akiec` -> `1`
- Benign: `nv`, `bkl`, `df`, `vasc` -> `0`

## Medical Disclaimer

This model is for educational and preliminary screening research only and is not a medical diagnostic tool.
