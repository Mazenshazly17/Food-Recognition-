# Food Recognition with Transfer Learning (Food-101 subset)

**Course:** DSC 311 - Basic of AI Programming Skills (Fall 2026) - Computer Vision track, project idea #5 (Food Recognition)

**Task:** 10-class food image classification. We compare **5 pretrained CNNs** (feature extraction, then fine-tuning) against an **MLP** and a **custom CNN** baseline, explain the predictions with **Grad-CAM**, and implement the bonus features (real-time client, quantization / ONNX, FastAPI backend, web front end).

**Dataset:** [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) (Bossard et al., 2014), downloaded with `torchvision.datasets.Food101`.
**Our subset (10 classes):** apple_pie, cheesecake, chocolate_cake, tiramisu, waffles, pancakes, french_toast, hamburger, pizza, sushi - seven look-alike desserts / breakfast dishes plus three easy contrast classes. The list is `CLASSES` in `src/food_utils.py`.
**Models compared:** MobileNetV2, EfficientNet-B0, ResNet50, DenseNet121, ConvNeXt-Tiny (torchvision, ImageNet weights).

## Repository structure
```
data/            download_data.py, organize_images.py, splits.json (made by notebook 00), raw/ and organized/ (git-ignored)
demo_images/     held-out test photos to try the API / web UI / webcam client
notebooks/       00 data + baselines | 01-05 one notebook per model | 07 comparison | 08 quantization / ONNX
src/             food_utils.py (split, transforms, training, metrics, Grad-CAM), inference.py (model registry)
models/          saved checkpoints (*.pt, git-ignored) -> download link below
api/             app.py (FastAPI)
frontend/        web/index.html (web UI served by the API)
realtime/        webcam_client.py
results/         one JSON per model, comparison_table.csv, bonus_quantization.csv, best_model.json
docs/            figures/, TEAM_WORKFLOW.md
```

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python data/download_data.py                            # ~5 GB, creates data/splits.json
python data/organize_images.py                          # optional: named image folders + demo_images/
```
We used Python 3.12 and PyTorch 2.11 with CUDA 12.8. With an NVIDIA GPU, install the CUDA build of PyTorch from pytorch.org (the default pip wheel on Windows is CPU-only); check with `python -c "import torch; print(torch.cuda.is_available())"`.
**Google Colab:** clone the repo, `%cd <repo>/notebooks`, choose a GPU runtime and run the notebooks.

## How to run the notebooks (in this order)
1. `00_data_and_baselines.ipynb` - EDA, preprocessing (OpenCV CLAHE), the shared split, MLP and custom-CNN baselines
2. `01_mobilenet_v2` ... `05_convnext_tiny` - each: feature extraction, learning-rate search, fine-tuning, one test evaluation, Grad-CAM, save
3. `07_final_comparison.ipynb` - comparison table, graphs, best model
4. `08_bonus_quantization_onnx.ipynb` - quantization / ONNX for the best model

(There is no notebook 06: it was a sixth model that the team decided not to use, and the numbering was kept.)

## Fair-comparison settings (identical for all models)
| Item | Value |
|---|---|
| Split | `data/splits.json`: 600 train / 150 validation / 250 test per class (test = official Food-101 test list) |
| Seed | 42 |
| Input | 224x224, CLAHE (OpenCV), ImageNet normalisation; augmentation on the training set only |
| Budget | 5 epochs feature extraction (lr 1e-3) + 8 epochs fine-tuning, AdamW, cosine schedule, batch size 32, mixed precision |
| Tuning | fine-tuning learning rate chosen from {3e-4, 1e-4, 3e-5} on **validation** accuracy (2 epochs each) |
| Baselines | same split and preprocessing, 13 epochs from scratch, lr 1e-3 |
| Test set | used only once per model, for the final evaluation |
| Hardware | the `hardware` field of every results file: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB) |

## Results (test set, 2,500 images)
| Model | Type | Accuracy | Macro F1 | Params | Size (MB) | Train time (s) | CPU ms/img | GPU ms/img |
|---|---|---|---|---|---|---|---|---|
| ConvNeXt-Tiny | pretrained | 0.936 | 0.936 | 27.8M | 111.4 | 995 | 63.0 | 6.6 |
| ResNet50 | pretrained | 0.906 | 0.906 | 23.5M | 94.4 | 948 | 70.1 | 6.8 |
| DenseNet121 | pretrained | 0.904 | 0.904 | 7.0M | 28.5 | 822 | 53.5 | 17.5 |
| EfficientNet-B0 | pretrained | 0.894 | 0.893 | 4.0M | 16.4 | 908 | 21.3 | 9.8 |
| MobileNetV2 | pretrained | 0.881 | 0.882 | 2.2M | 9.2 | 1045 | 23.6 | 8.2 |
| Custom CNN | baseline | 0.546 | 0.540 | 0.39M | 1.6 | 596 | 12.9 | 2.8 |
| MLP | baseline | 0.268 | 0.253 | 3.7M | 14.7 | 580 | 0.67 | 1.8 |

Inference time = one 224x224 image, batch size 1, preprocessing excluded. Train time = feature extraction + fine-tuning; it does **not** include the learning-rate search (about 7-8 minutes per model).
Figures are saved by the notebooks in `docs/figures/`: `comparison_f1.png`, `comparison_tradeoffs.png`, `comparison_val_curves.png`, `<model>_confusion.png`, `<model>_gradcam.png`.

### Main findings
* **Best model:** ConvNeXt-Tiny (93.6%), about 3 points above ResNet50. The differences between ResNet50, DenseNet121 and EfficientNet-B0 (0.2-1.2 points) are within the noise of a single run, so we do not rank them.
* **Trade-offs:** EfficientNet-B0 gives 89.4% with 16 MB and the fastest CPU time; MobileNetV2 is the smallest (9 MB); ResNet50 is large and the slowest on CPU for little gain.
* **Pretraining matters:** the pretrained models are 33-39 points above the custom CNN; fine-tuning added 9-13 points of validation accuracy over feature extraction alone.
* **Hard classes:** all models confuse chocolate_cake, tiramisu and cheesecake with each other, and apple_pie with french_toast, cheesecake and waffles. Pizza, hamburger and sushi are easy.
* **Grad-CAM:** the heat maps are mostly on the food itself; a few errors show attention on a distracting object (for example a candle) or on the plate.

### Limitations and notes
* One seed and one run per model; only 10 classes and 13 epochs.
* Mild overfitting: last-epoch training accuracy 95.8-99.7% vs. validation 84.9-90.2% (gap 8.6-12.1 points); the validation loss was lowest at the last epoch.
* Four of five models chose the highest learning rate of the search (3e-4); a higher value was not tried.
* Test accuracy is higher than validation accuracy by 2.8-3.7 points for four models but only 0.7 for EfficientNet-B0; a possible reason is label noise in the validation images (they come from the uncleaned Food-101 training list), which does not explain EfficientNet.
* Training times mostly reflect image loading on the CPU (`num_workers=4`), so they are not a fair measure of model cost. CPU latency is a single measurement (about 15% variation).
* The baselines are under-trained at 13 epochs (the custom CNN was still improving) - we kept the same budget for fairness.

## Bonus features
| Bonus | Where | Run |
|---|---|---|
| Real-time | `realtime/webcam_client.py` | `python realtime/webcam_client.py` (needs a local webcam; `--api http://127.0.0.1:8000` uses the API; `m` switches model, `q` quits) |
| Real-time in the browser | `Live` tab of `frontend/web/index.html` | start the API, open http://127.0.0.1:8000/ and press *Start camera* (frames go to `POST /predict` about 3 times per second) |
| Quantization / ONNX | `notebooks/08_bonus_quantization_onnx.ipynb` | results below |
| FastAPI backend | `api/app.py` | `uvicorn api.app:app --port 8000`, then open http://127.0.0.1:8000/docs |
| Web UI (animated, themeable colors, Grad-CAM) | `frontend/web/index.html` | start the API, then open http://127.0.0.1:8000/ - *Recognize* shows the top-3 predictions; the optional *Show Grad-CAM* button adds a heat map of where the model looked (after *Compare all models* you can also click a model's row to see its heat map) |

**Quantization / ONNX (best model, ConvNeXt-Tiny, CPU, full test set):**
| Variant | Size (MB) | CPU ms/img | Accuracy |
|---|---|---|---|
| PyTorch FP32 | 111.4 | 54.2 | 0.9360 |
| PyTorch dynamic INT8 | 33.7 (0.30x) | 29.4 (1.85x faster) | 0.9368 |
| ONNX FP32 | 111.4 | 38.9 (1.40x faster) | 0.9360 |
| ONNX INT8 static | 28.6 (0.26x) | 66.2 (slower) | 0.9272 |

### API
* `GET /health` - status, device, loaded models; `GET /models` - available models, default (best) model and classes.
* `POST /explain?model_name=convnext_tiny` - same upload as `/predict`; returns the model's top-1 class and a Grad-CAM heat map (JPEG data URL) blended onto the photo. Used by the web UI.
* `POST /predict?model_name=convnext_tiny` - multipart field `file` (image); returns the top-3 classes with confidence. Models are loaded once at startup; invalid inputs return clear 4xx errors. Swagger UI at `/docs`.
```bash
curl -X POST "http://127.0.0.1:8000/predict?model_name=convnext_tiny" -F "file=@demo_images/demo_pizza_1.jpg"
```

## Saved models
Checkpoints are large (up to 111 MB each), so they are not in the repository. Download: **<add your Google Drive link here>**, and put the `.pt` files in `models/`.

## Team roles
| Member | Role | Files |
|---|---|---|
| Mazen Shazly | Repository management, data acquisition and preprocessing, evaluation and comparison, quantization / ONNX bonus; model: MobileNetV2 | `.gitignore`, `requirements.txt`, `data/`, `src/food_utils.py`, `notebooks/00`, `notebooks/01`, `notebooks/07`, `notebooks/08` |
| Abdallah Mohamed | Model building and training; model: EfficientNet-B0 | `notebooks/02` |
| Amr Fakar | Bonus: FastAPI backend + web front end; model: ResNet50 | `api/app.py`, `src/inference.py`, `frontend/web/index.html`, `notebooks/03` |
| Mostafa Mohamed | Bonus: real-time client; model: DenseNet121 | `realtime/webcam_client.py`, `notebooks/04` |
| Gomaa Ryad | Documentation and report; model: ConvNeXt-Tiny | `README.md`, `docs/`, `notebooks/05` |

Details and the Git workflow: `docs/TEAM_WORKFLOW.md`.
