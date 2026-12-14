# Team workflow (5 members)

Five members, five models. Every file has exactly **one owner**, which avoids merge conflicts and shows each member's own work in the commit history.

| Member | Role | Notebooks |
|---|---|---|
| Mazen Shazly | Repository management, data acquisition and preprocessing, evaluation and comparison, quantization / ONNX bonus | 00 (data + baselines), 01 MobileNetV2, 07 (comparison), 08 (quantization / ONNX) |
| Abdallah Mohamed | Model building and training | 02 EfficientNet-B0 |
| Amr Fakar | Bonus: FastAPI backend + web front end | 03 ResNet50 |
| Mostafa Mohamed | Bonus: real-time client | 04 DenseNet121 |
| Gomaa Ryad | Documentation and report | 05 ConvNeXt-Tiny |

## Who commits which files
**Mazen Shazly** - branch `feature/data-repo-mazen`
* `.gitignore`, `requirements.txt`
* `data/download_data.py`, `data/organize_images.py`, `data/splits.json` (the shared split - everybody must use the same file), `demo_images/*.jpg`
* `src/food_utils.py` (any change by someone else goes through a pull request that Mazen merges)
* `notebooks/00_data_and_baselines.ipynb`, `results/mlp_baseline.json`, `results/custom_cnn.json`
* `notebooks/01_mobilenet_v2.ipynb`, `results/mobilenet_v2.json`
* `notebooks/07_final_comparison.ipynb`, `results/comparison_table.csv`, `results/best_model.json`
* `notebooks/08_bonus_quantization_onnx.ipynb`, `results/bonus_quantization.csv`
* `docs/figures/`: `class_distribution.png`, `sample_images.png`, `opencv_preprocessing.png`, `augmentations.png`, `mlp_baseline_*.png`, `custom_cnn_*.png`, `mobilenet_v2_*.png`, `comparison_*.png`

**Abdallah Mohamed** - branch `feature/model-efficientnet-abdallah`
* `notebooks/02_efficientnet_b0.ipynb`, `results/efficientnet_b0.json`, `docs/figures/efficientnet_b0_*.png`

**Amr Fakar** - branch `feature/api-frontend-amr`
* `api/app.py`, `src/inference.py`, `frontend/web/index.html`
* `notebooks/03_resnet50.ipynb`, `results/resnet50.json`, `docs/figures/resnet50_*.png`

**Mostafa Mohamed** - branch `feature/realtime-densenet-mostafa`
* `realtime/webcam_client.py`
* `notebooks/04_densenet121.ipynb`, `results/densenet121.json`, `docs/figures/densenet121_*.png`

**Gomaa Ryad** - branch `feature/docs-gomaa`
* `README.md`, everything else in `docs/` (report, this file)
* `notebooks/05_convnext_tiny.ipynb`, `results/convnext_tiny.json`, `docs/figures/convnext_tiny_*.png`

## Git steps
1. **Mazen** creates the GitHub repository, adds the other four as collaborators (Settings > Collaborators) and pushes the first commit: `.gitignore`, `requirements.txt`, `src/food_utils.py`, `data/*.py`, `data/splits.json`, `demo_images/`, and a first `README.md`.
2. **Everyone else** clones the repository and sets their *own* identity so the commits count for them:
   ```bash
   git clone <repo-url> && cd <repo>
   git config user.name "Your Name"
   git config user.email "the-email-of-your-GitHub-account"
   git checkout -b feature/<your-branch>        # branch name from above
   ```
3. Add **only your files**, in several small commits with clear messages (for example "Add ResNet50 fine-tuning results", "Write ResNet50 discussion"), then:
   ```bash
   git add <your files>
   git commit -m "..."
   git push -u origin feature/<your-branch>
   ```
   and open a pull request into `main`. Mazen merges.
4. Merge order: Mazen's skeleton first, then the four model notebooks (02-05, any order), then Mazen's notebooks 07 and 08 (07 reads all `results/*.json`; 08 needs the best model's `.pt`, which the owner of that model shares on Google Drive), and Gomaa's README last (it needs the final numbers).

## Rules
* **Nobody commits another member's files.** The individual grade looks at each person's own commits and notebooks.
* Never commit `data/raw/`, `data/organized/` or `models/*.pt` / `*.onnx`. Model checkpoints go to Google Drive; the link goes into the README.
* Notebooks are committed **with their outputs** (run top to bottom first).
* Do not change `seed`, epochs, batch size or `CLASSES` in `src/food_utils.py` without telling everybody: every model must keep the same setup, otherwise the comparison is not fair.
* Everyone must be able to explain every cell of their own notebook (the individual discussion).
