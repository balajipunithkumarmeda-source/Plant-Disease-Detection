# Plant Disease Detection using Deep Learning

Identify the crop and disease (or healthy status) from a photo of a single plant leaf.
An EfficientNet-B0 model, fine-tuned on the PlantVillage dataset, classifies images into
**38 crop-condition classes** across 14 crops, and a Streamlit web app makes the model
usable from a browser.

| Selected model | Official test accuracy | Macro F1 | Test images |
|---|---:|---:|---:|
| EfficientNet-B0 (ImageNet-pretrained, fine-tuned) | **99.21%** | **0.9903** | 10,709 (10,624 correct, 85 incorrect) |

> **Disclaimer.** This model was trained and evaluated using the PlantVillage dataset.
> Images captured under real field conditions may produce different results. Predictions
> are for educational and research purposes and should not replace expert agricultural
> diagnosis.

---

## Quick start

Requirements: Python 3.11. An NVIDIA GPU is optional; the app runs on CPU too.

```bash
# 1. Create and activate a virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# 2. Install PyTorch. GPU (CUDA 13.0 wheels):
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
#    ...or skip this line on a CPU-only machine.

# 3. Install the remaining dependencies
pip install -r requirements.txt

# 4. Start the web app (opens http://localhost:8501)
streamlit run app.py
```

The app only needs two files from this repository: the model checkpoint
`checkpoints/efficientnet_b0/best.pt` and the class mapping
`data/processed/official_benchmark/class_to_idx.json`. The dataset is **not** required
to run it.

Predict from the command line instead:

```bash
python src/predict.py path/to/leaf.jpg
```

## Using the app

1. Upload a JPG or PNG photo of one leaf (best: centred, plain background).
2. Click **Predict Disease**.
3. Read the predicted crop, condition (disease name or *Healthy*), model confidence and
   the top 3 classes. The app flags low-confidence results (below 70%) and close
   runner-up classes.

The app reports what the model predicts; it does not give treatment advice.

## How the inference pipeline works

`src/predict.py` (UI-independent; `app.py` only handles display):

1. **Load once.** `PlantDiseasePredictor` rebuilds EfficientNet-B0 with the project's
   `build_model()`, loads the checkpoint weights and verifies its class mapping matches
   `class_to_idx.json`. The app caches it with `st.cache_resource`; scripts use the
   cached `get_predictor()`. CUDA is used automatically when available, otherwise CPU.
2. **Read the image safely.** JPG/PNG only, fully decoded, converted to RGB (RGBA,
   grayscale and palette images are handled). Empty, corrupt, truncated, unsupported or
   oversized files raise a clear `InvalidImageError`.
3. **Preprocess** with `get_eval_transforms()`: resize to 224×224 and ImageNet
   normalization, identical to validation and testing.
4. **Predict** in inference mode (no gradients), apply **softmax** and return the top 3
   classes with crop, disease, healthy flag and score.

**About confidence:** the score is the model's softmax output among its 38 classes. It
is not a calibrated probability or a guarantee of a correct diagnosis. The model always
chooses one of its 38 classes, even for images of other plants or non-leaf objects.

## Results

The training split was used for learning, the validation split for early stopping and
model selection, and the official test split **once**, for the selected model only.

| Model | Validation accuracy | Validation macro F1 | Parameters |
|---|---:|---:|---:|
| Custom CNN (from scratch, 15 epochs) | 99.01% | 0.9865 | 2.4M |
| **EfficientNet-B0** (3 frozen + 3 fine-tune epochs) | **99.40%** | **0.9909** | 4.1M |

Official test split, EfficientNet-B0: accuracy 99.21%, macro precision 0.9910, macro
recall 0.9898, macro F1 0.9903. The most frequent confusions are between visually
similar diseases of the same crop (e.g. Tomato Yellow Leaf Curl Virus vs Bacterial spot;
Corn Northern Leaf Blight vs Cercospora leaf spot).

Full reports, confusion matrices and training curves: `reports/evaluation/`
(official test: `reports/evaluation/official_test/`).

## Dataset

[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) colour images
(also on [Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage)):
54,305 images, 38 classes, 256×256 pixels.

| Split | Images | Source |
|---|---:|---|
| Training | 37,056 | official training set, stratified 85% |
| Validation | 6,540 | official training set, stratified 15% (seed 42) |
| Official test | 10,709 | official benchmark test set, untouched until final evaluation |

The images are not included in this repository. Split manifests and the class mapping
are in `data/processed/official_benchmark/`.

## Limitations

- **Laboratory images.** PlantVillage photos show single, detached leaves on plain
  backgrounds under controlled lighting. Field photos (cluttered backgrounds, several
  leaves, shadows, different cameras) can reduce accuracy substantially.
- **Closed set of 38 classes.** Unsupported crops, unseen diseases, multiple diseases
  on one leaf, or non-leaf images still receive one of the 38 labels.
- **Possible near-duplicates.** PlantVillage includes several photos of the same leaf,
  and the validation split was drawn per image, so validation scores may be slightly
  optimistic. The official test result (99.21%) is the headline figure.
- **Uncalibrated confidence.** High softmax scores do not guarantee correctness.
- **Class imbalance.** Some classes have few examples (e.g. Potato healthy, 32 test
  images), so their per-class scores are less certain.

## Project structure

```
app.py                     Streamlit web application (UI only)
requirements.txt
src/
  transforms.py            preprocessing and augmentation (train / eval)
  dataset.py               manifest-based PyTorch Dataset and class mapping
  dataloader.py            train / validation / test DataLoaders
  models.py                custom CNN and EfficientNet-B0
  train.py                 training with checkpoints, resume and early stopping
  evaluate.py              validation evaluation and model comparison
  evaluate_test.py         one-time official test evaluation
  predict.py               single-image inference
  test_*.py, validate_*.py checks for each stage
checkpoints/efficientnet_b0/best.pt   deployed model (16.5 MB)
checkpoints/custom_cnn/best.pt        custom CNN baseline (9.5 MB, not used by the app)
checkpoints/*/history.json, train.log per-epoch metrics and training logs
data/processed/official_benchmark/    manifests and class_to_idx.json
reports/                   EDA, preprocessing previews, evaluation reports
```

## Reproducing the pipeline

Requires the dataset to be downloaded and extracted first (see `src/extract_dataset.py`).

```bash
python src/test_dataloader.py                                   # data pipeline checks
python src/train.py --model custom_cnn --epochs 15
python src/train.py --model efficientnet_b0 --epochs 3 --fine-tune-epochs 3
python src/evaluate.py                                          # validation + model selection
python src/evaluate_test.py                                     # official test, run once
python src/test_predict.py                                      # inference checks
python src/test_app.py                                          # headless app checks
```
