---
license: cc-by-nc-sa-4.0
tags:
  - pytorch
  - anomaly-detection
  - industrial-anomaly-detection
  - padim
  - mvtec-ad
  - computer-vision
---

# MVTec PaDiM Leather R18 L12 Val20

A category-specific PaDiM anomaly-detection model for the `leather` category of MVTec AD. It produces both an image-level anomaly score and a pixel-level anomaly map.

This repository contains custom PyTorch artifacts, not a Transformers checkpoint. Use the loader below; `AutoModel` and the standard Hugging Face `pipeline` are not supported.

## Model description

- Backbone: frozen torchvision ResNet-18, `IMAGENET1K_V1` weights.
- Features: `layer1 + layer2`, 192 channels before selection.
- Selected channels: 100 reproducibly sampled channels.
- Feature-map resolution: 56 x 56.
- Distance: per-position Mahalanobis distance using normal-image mean and precision statistics.
- Anomaly map: bilinear resize to 224 x 224 followed by Gaussian smoothing with `sigma=4.0`.
- Validation fraction: 20% of normal training images.
- Split seed / feature seed: 42 / 42.
- Artifact format version: 1.

The source implementation is available on [GitHub](https://github.com/saonefour/anomaly-detection) in release [`v0.1.0`](https://github.com/saonefour/anomaly-detection/releases/tag/v0.1.0).

## Intended use

- Research, education, portfolio, and non-commercial technical demonstrations.
- Anomaly detection and localization on images similar to the MVTec AD `leather` category.

## Out-of-scope use

- Commercial use.
- Universal anomaly detection on arbitrary objects or textures.
- Safety-critical inspection without independent validation and an application-specific operating point.
- Production use without input monitoring, error analysis, and a rollback procedure.

## Training and calibration data

Only normal images from MVTec AD `leather/train/good` were used to fit statistics and calibrate thresholds.

| Split | Images |
|---|---:|
| Fit | 196 |
| Normal validation (`val_good`) | 49 |
| Test | 124: 32 normal, 92 anomalous |

The exact training filenames are stored in `split.json`. The MVTec AD images themselves are not bundled. Obtain the dataset from the [official MVTec AD page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).

All images are resized to 224 x 224 without preserving aspect ratio, converted to RGB and normalized with ImageNet mean and standard deviation.

## Thresholds

Thresholds were computed only on normal validation images:

| Parameter | Value |
|---|---:|
| Image-score quantile | 0.95 |
| Pixel-score quantile | 0.999 |
| Image threshold | 12.406193 |
| Pixel threshold | 8.576380 |

The image score is the maximum of the smoothed anomaly map. The predicted pixel mask uses `anomaly_map >= pixel_threshold`. `display_max` is stored in the artifact and equals twice the pixel threshold.

## Evaluation

Metrics on the full MVTec AD `leather` test set:

| Metric | Value |
|---|---:|
| Image AUROC | 0.997622 |
| Image AUPRC | 0.999154 |
| Pixel AUROC | 0.995019 |
| AUPRO@0.3 | 0.989392 |
| Accuracy | 0.991935 |
| Balanced accuracy | 0.984375 |

At the stored image threshold: TP = 92, TN = 31, FP = 1, FN = 0.

**Evaluation caveat:** the test set was used while comparing multiple experiments and selecting the working configuration. These results are therefore not an evaluation on a completely untouched holdout. AUPRO is a custom PyTorch implementation and should be checked against the official MVTec evaluation code before direct comparison with publications.

Across split seeds 0, 1 and 42 with the same 20% validation fraction, the number of false positives varied substantially (12, 1 and 1 respectively). A single favourable split should not be treated as evidence of stable production calibration.

## Download and run inference

Tested with Python 3.12, PyTorch 2.16.0+cpu and torchvision 0.29.2+cpu.

Install the exact inference dependencies, then install the source package from the corresponding GitHub release. The same pinned runtime is stored in `requirements-inference.txt` for users who clone this model repository:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.16.0+cpu" "torchvision==0.29.2+cpu" "Pillow==13.0.0" "PyYAML==6.0.5" "huggingface_hub>=0.34,<2"
python -m pip install "mvtec-padim @ git+https://github.com/saonefour/anomaly-detection.git@v0.1.0"
```

```python
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image

from anomaly_detection.artifacts import load_artifact
from anomaly_detection.features import FrozenFeatureExtractor, select_feature_channels
from anomaly_detection.transforms import ImageTransform

model_dir = Path(snapshot_download("saonefour/mvtec-padim-leather-r18-l12-val20"))
artifact = load_artifact(model_dir)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

extractor = (
    FrozenFeatureExtractor(
        backbone=artifact.config["model"]["backbone"],
        layers=artifact.config["model"]["layers"],
        pretrained=True,
    )
    .to(device)
    .eval()
)
artifact.model.to(device).eval()
transform = ImageTransform(tuple(artifact.config["data"]["image_size"]))

with Image.open("example.png") as source:
    image = transform(source.convert("RGB")).unsqueeze(0).to(device)

with torch.inference_mode():
    features = extractor(image)
    selected = select_feature_channels(features, artifact.feature_indices)
    scores, anomaly_maps = artifact.model(selected, output_size=transform.image_size)

score = scores.item()
prediction = "Anomaly" if score >= artifact.thresholds.image_threshold else "Normal"
anomaly_mask = anomaly_maps[0] >= artifact.thresholds.pixel_threshold

print({"prediction": prediction, "score": score})
print(f"Anomalous pixels: {int(anomaly_mask.sum())}")
```

The first run downloads the standard ResNet-18 weights from torchvision. Loading `stats.pt` and `feature_indices.pt` requires a PyTorch version supporting `weights_only=True`. Only load model artifacts from a source and revision you trust.

## Limitations

- A separate model is required for each MVTec category.
- Resizing can distort object proportions.
- Thresholds depend on the normal validation split and may not transfer to another camera, illumination setup or production line.
- The small number of normal test images makes classification metrics sensitive to a few false positives.
- Zero false negatives on this test set is not a guarantee for unseen defects.

## License and attribution

These model artifacts are distributed under **CC BY-NC-SA 4.0**. See `LICENSE` and `NOTICE`. The source code has a separate MIT license in the GitHub repository.

The artifacts were derived using MVTec AD by MVTec Software GmbH, also distributed under CC BY-NC-SA 4.0. Retain attribution and the same license when sharing these artifacts or derivative works. Commercial use is not permitted.

- Dataset: [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- Method: [PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization](https://arxiv.org/abs/2011.08785)
