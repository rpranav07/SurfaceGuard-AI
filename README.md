# SurfaceGuard-AI

**Industrial surface anomaly segmentation with PyTorch**

SurfaceGuard-AI is a multi-label, pixel-level inspection system for detecting and localizing four types of surface defects in industrial steel-strip images. It was developed for a Kaggle-style segmentation competition.

The model predicts a separate binary mask for each defect category. An image can contain no defect, one defect, or multiple defect categories at the same time.

> **Project status:** The repository contains the training, validation, tuning, and inference code, notebooks, reports, and competition CSV files. The image files and trained checkpoints are not included in this repository archive; obtain them from the competition data and generate checkpoints by running the pipeline.

---

## 1. Problem statement

Each image has dimensions **128 × 800** (height × width) and is represented as a three-channel RGB image, although the underlying grayscale values are identical across the three channels.

The four target categories are:

- `defect_a`
- `defect_b`
- `defect_c`
- `defect_d`

The annotations are stored as run-length encoded (RLE) masks in `train.csv`. Each row represents one `(image_id, defect_type)` pair.

The model produces four independent logits per pixel:

```text
Input image                 Model output
(B, 3, 128, 800)  ───────►  (B, 4, 128, 800)
                                  │
                                Sigmoid
                                  │
                         Four probability masks
```

A sigmoid is used rather than a softmax because the four defect categories are independent labels: multiple defect types may occur in the same image.

## 2. Competition data

Expected dataset characteristics used by the project:

| Item | Value |
|---|---:|
| Training images | 11,393 |
| Test images | 3,000 |
| Image height | 128 px |
| Image width | 800 px |
| Defect categories | 4 |
| Training annotation rows | 45,572 |
| Submission rows | 12,000 |
| Training/validation split | 85% / 15% |
| Training crop width | 512 px |

The training CSV contains one row for every image/category combination. Empty `mask_rle` values represent absent defects.

### Expected data layout

Download the competition data and arrange it as follows:

```text
SurfaceGuard-AI/
├── data/
│   ├── train.csv
│   ├── sample_submission.csv
│   ├── train/
│   │   ├── <image_id>.jpg
│   │   └── ...
│   └── test/
│       ├── <image_id>.jpg
│       └── ...
├── models/
├── notebooks/
├── outputs/
├── reports/
└── src/
```

The supplied archive contains `train.csv` and `sample_submission.csv`, but does not contain the `train/` and `test/` image directories. The data directory can also be supplied through the `SURFACEGUARD_DATA_DIR` environment variable. That directory must contain the two CSV files and the `train/` and `test/` folders.

The code searches for the data in this order:

1. `SURFACEGUARD_DATA_DIR`, if set.
2. Kaggle input directories containing `train.csv`.
3. The repository's `data/` directory.

The project expects `.jpg` image files named using their `image_id`.

## 3. Evaluation and submission

The project implements the following **competition-style score**:

\[
\text{Score} = 0.70D + 0.20F + 0.10E
\]

where:

- \(D\) is mean foreground Dice over image/category pairs with a non-empty ground-truth mask.
- \(F\) is the false-positive score on empty ground-truth pairs.
- \(E\) is the fraction of empty ground-truth pairs for which the prediction is also empty.

The implementation currently defines:

\[
F = 1 - \operatorname{mean}\left(
\frac{\text{predicted foreground pixels}}{128 \times 800}
\right)
\]

over empty image/category pairs.

**Metric caveat:** The competition description supplied with this project describes the three weighted components, but does not include the complete mathematical definition of the false-positive component. Therefore, the implementation calls this a *competition-style* score and uses the false-positive formula above as its interpretation. Confirm the exact formula against the competition's official evaluation code before treating local validation scores as the official score.

### Submission format

The inference script starts from `sample_submission.csv` and replaces only `mask_rle`, preserving the original row order and `ID` values.

Required columns and order:

```csv
ID,image_id,defect_type,mask_rle
1,WAFNKCRR7Q,defect_a,
2,WAFNKCRR7Q,defect_b,3201 12 3329 12
3,WAFNKCRR7Q,defect_c,
4,WAFNKCRR7Q,defect_d,
```

An empty prediction is encoded as a single space (`" "`). RLE uses **1-based positions and column-major (Fortran-style) flattening**.

## 4. Modeling approach

The V7 pipeline compares four segmentation architectures:

| Model | Encoder | Initialization | Purpose |
|---|---|---|---|
| Scratch U-Net | Custom encoder | Random | From-scratch baseline |
| U-Net | EfficientNet-B3 | ImageNet | Smaller pretrained U-Net |
| U-Net++ | EfficientNet-B4 | ImageNet | Nested skip-connection architecture |
| SegFormer | MiT-B3 | ImageNet | Transformer-based segmentation model |

All models output four channels. `model_forward()` resizes model outputs to the input spatial dimensions when required.

### Training strategy

- Input resolution: `128 × 512` random crops during training.
- Validation and inference resolution: `128 × 800`.
- Image normalization: ImageNet mean and standard deviation.
- Augmentation: horizontal flip, vertical flip, random width crop, and mild brightness scaling.
- Optimizer: AdamW.
- Learning rates: separate rates for pretrained encoders and decoder/head parameters.
- Scheduler: linear warm-up followed by cosine decay.
- Mixed precision: enabled when CUDA is available.
- Gradient clipping: maximum norm of `1.0`.
- Experiment tracking: Weights & Biases, with offline fallback if login is unavailable.

The training sampler gives additional sampling weight to images containing `defect_a` and the rarer `defect_b` class.

### Loss function

The V7 training loss is:

\[
L = 0.5L_{\mathrm{BCE}} + 0.5L_{\mathrm{Dice}}
\]

The Dice term is computed per defect channel over the batch. Only channels with at least one positive target pixel in the batch contribute to the Dice-loss average. BCE still applies to all pixels, including clean image/category pairs.

### Validation and model selection

During training, models are checked at a probability threshold of `0.5` without minimum-area filtering.

After training, `src.tune`:

1. Compares each model using its best checkpoint.
2. Searches per-class probability thresholds.
3. Searches per-class minimum predicted areas.
4. Tests horizontal and horizontal-plus-vertical flip test-time augmentation (TTA).
5. Evaluates every non-empty ensemble combination.
6. Saves the selected model names, TTA mode, thresholds, and minimum areas to `models/ensemble_settings.json`.

Thresholds, minimum areas, TTA, and ensemble selection are all selected using the same validation split. This can make the reported validation score optimistic; the unseen competition test score is the final external check.

### Inference

For each test image, inference:

1. Loads the selected model checkpoints.
2. Computes probability masks, optionally using flip TTA.
3. Averages probabilities across selected models.
4. Applies the tuned threshold for each defect class.
5. Removes predictions below the tuned minimum pixel area.
6. Encodes each binary mask into RLE.
7. Writes and validates the submission CSV.

The minimum-area filter is applied to the total predicted mask area. It is **not** a connected-component filter: it does not remove individual small connected components from an otherwise large mask.

## 5. Repository structure

```text
SurfaceGuard-AI/
├── data/
│   ├── train.csv
│   └── sample_submission.csv
├── models/
│   ├── __init__.py
│   ├── scratch_unet.py
│   ├── unet_effb3.py
│   ├── unetplusplus_effb4.py
│   ├── segformer_b3.py
│   └── ensemble_settings.json       # generated by src.tune
├── notebooks/
│   ├── eda-and-preprocessing.ipynb
│   ├── milestone-1.ipynb
│   ├── milestone-2.ipynb
│   ├── milestone-3.ipynb
│   ├── milestone-4.ipynb
│   ├── milestone-5.ipynb
│   └── final_notebook.ipynb
├── outputs/                         # generated tables and submission
├── reports/
│   ├── figures/                     # generated plots
│   ├── EDA Report.pdf
│   ├── Milestone_1_Report.pdf
│   └── Milestone_2_Report.pdf
├── src/
│   ├── config.py                    # central configuration
│   ├── data.py                      # loading, validation, split, datasets
│   ├── eda.py                       # EDA figures and data checks
│   ├── inference.py                 # test inference and submission creation
│   ├── losses.py                    # BCE + Dice losses
│   ├── metrics.py                   # validation metrics
│   ├── model_summary.py             # output-shape and parameter checks
│   ├── models/                      # model builders
│   ├── plots.py                     # training plots
│   ├── predict.py                   # probability prediction and TTA
│   ├── rle.py                       # RLE encode/decode/validation
│   ├── train.py                     # model training
│   ├── tune.py                      # thresholds, TTA, ensemble selection
│   └── utils.py                     # seeding, logging, JSON helpers
├── requirements.txt
└── README.md
```

The `models/` directory contains both model definitions and generated checkpoints/settings. Checkpoints (`*.pth`) and generated ensemble settings are not included in the source archive and must be created by running the workflow.

## 6. Installation

Python 3.10 or newer is recommended. A CUDA-enabled PyTorch installation is recommended for training; CPU mode is supported by the scripts but will be substantially slower.

Create and activate a virtual environment:

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install PyTorch and torchvision using the command appropriate for your CUDA version from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the remaining project dependencies:

```bash
pip install -r requirements.txt
```

If you are using Kaggle, install the dependencies in the notebook environment and make the competition dataset available under `/kaggle/input/`.

## 7. Running the project

Run commands from the repository root (`SurfaceGuard-AI/`).

### 7.1 Configure the project

Most settings are centralized in `src/config.py`, including:

- Image dimensions and crop width.
- Batch sizes and number of DataLoader workers.
- Learning rates and weight decay.
- Model names and epoch counts.
- Threshold and minimum-area search grids.
- Weights & Biases project name.
- Expected number of test images.

The default configuration expects 3,000 test images. If the competition dataset uses a different count, set `SURFACEGUARD_EXPECTED_TEST_IMAGES` before running the scripts.

Optional environment variables:

```powershell
# Windows PowerShell examples
$env:SURFACEGUARD_DATA_DIR = "D:\datasets\surfaceguard"
$env:SURFACEGUARD_EXPECTED_TEST_IMAGES = "3000"
$env:SURFACEGUARD_PRETRAINED = "imagenet"
$env:WANDB_API_KEY = "your_wandb_api_key"
```

For an offline architecture smoke test without downloading ImageNet encoder weights:

```powershell
$env:SURFACEGUARD_PRETRAINED = "none"
```

Do not commit API keys or other secrets to Git.

### 7.2 Run exploratory data analysis

```bash
python -m src.eda
```

This checks the data and RLE round trips, then writes overview, example-mask, and brightness figures to `reports/figures/`.

### 7.3 Check model output shapes and parameter counts

```bash
python -m src.model_summary
```

This checks that every model returns `(B, 4, 128, W)` for both the training crop width (`512`) and full image width (`800`).

### 7.4 Train models

Train all configured models:

```bash
python -m src.train
```

Train one model:

```bash
python -m src.train --models unet_effb3
```

Run a short smoke-test training job:

```bash
python -m src.train --models scratch_unet --epochs 2 --skip-timing-check
```

The script saves best and last checkpoints, training history, and W&B metrics. Existing best checkpoints are skipped by default. Delete the relevant checkpoint if you intentionally want to retrain that model.

### 7.5 Tune thresholds, TTA, and ensemble

After all selected model checkpoints exist:

```bash
python -m src.tune
```

For a subset of models:

```bash
python -m src.tune --models unet_effb3 unetplusplus_effb4
```

This writes `models/ensemble_settings.json` and comparison tables under `outputs/`.

### 7.6 Generate the test submission

After tuning:

```bash
python -m src.inference
```

To choose an explicit output path:

```bash
python -m src.inference --output outputs/submission.csv
```

To also log the submission's empty-mask percentage to W&B:

```bash
python -m src.inference --wandb
```

On Kaggle, the default output path is `/kaggle/working/submission.csv`.

## 8. Experiment notebooks and reports

The notebooks document the project's progression:

- **EDA and preprocessing:** dataset structure, class imbalance, mask geometry, RLE checks, preprocessing, and train/validation splitting.
- **Milestone 1:** class distribution, co-occurrence, RLE boundaries, resizing distortion, intensity contrast, metric calculations, and a baseline experiment.
- **Milestone 2:** RLE conventions, mask decoding, class distribution, defect co-occurrence, pixel overlap, Dataset/DataLoader construction, and baseline training dynamics.
- **Milestone 3:** feature-map geometry, pretrained encoders, grayscale input considerations, receptive fields, Dice loss, output-head semantics, and baseline architecture experiments.
- **Milestone 4:** imbalance, sampling, learning-rate schedules, early stopping, mixed precision, metric calculations, and controlled training experiments.
- **Milestone 5:** thresholding, area filtering, TTA, ensembling, inference memory, and submission validation.
- **Final notebook (V7):** the consolidated EDA, training, validation, tuning, ensemble, and inference workflow.

The PDF reports provide additional EDA and milestone documentation.

## 9. Reproducibility and implementation notes

- The random seed is configured in `src/config.py` (`SEED = 42`).
- The train/validation split is performed by image ID, so the four annotation rows belonging to an image cannot be split across both sets.
- The split is stratified using each image's four-defect presence pattern.
- Training augmentation is applied consistently to images and all four masks.
- Masks use nearest-neighbour semantics because RLE decoding creates binary targets; no mask interpolation is performed.
- `src.rle` includes a toy example and real-mask encode/decode round-trip tests.
- W&B logging falls back to offline mode when credentials are unavailable.
- The competition's sample submission is the source of truth for submission column order and row order.

## 10. Known limitations and next improvements

1. **Validation-score optimism:** threshold, minimum-area, TTA, and ensemble choices are optimized on the same validation set. Out-of-fold predictions or a separate tuning split would give a more reliable estimate.
2. **Metric definition:** the false-positive component is implemented using the project's documented interpretation. Verify it against the official competition evaluator.
3. **Minimum-area filtering:** the current post-processing removes a whole image/category mask if its total area is below the threshold. Connected-component filtering is a separate technique and is not currently used by `src.inference`.
4. **Compute requirements:** U-Net++ EfficientNet-B4 and SegFormer-B3 can require substantial GPU memory and training time. Adjust batch size, workers, crop size, and epoch counts for the available hardware.
5. **Data availability:** image files and trained weights must be supplied/generated separately; the repository archive alone is not sufficient to train or run test inference.

## 11. Acknowledgements

Built with PyTorch, `segmentation-models-pytorch`, timm, OpenCV, scikit-learn, pandas, NumPy, and Weights & Biases.

---

**SurfaceGuard-AI — From surface images to pixel-level defect localization.**
