# Cross-Dataset Pothole Detection

Training and evaluating a YOLO11 pothole detector across two independent road-damage
datasets (Aegis and RDD2022-India) to measure — and improve — cross-dataset
generalization, rather than just in-domain accuracy.

**Headline result:** a model trained on one dataset only barely detects potholes in the
other (mAP50 0.858 → 0.061). Training on both sources recovers most of that gap
(mAP50 0.061 → 0.290 on the held-out set) with no loss of in-domain accuracy.
Full numbers: [`results/RESULTS.md`](results/RESULTS.md).

## Repository layout

```
cross_dataset_pothole.ipynb   # main pipeline: data prep, training, cross-dataset eval, size analysis
run_cells.py                  # headless driver to execute the notebook cell-by-cell from the CLI
demo.py                       # CLI inference demo: run both trained models on an image/folder/webcam/video
demo2.py                      # side-by-side (original | baseline | multi-source) comparison viewer
demo_images/                  # a handful of sample road-pothole photos for the demo scripts
results/                      # final metrics (CSV) and write-up, kept small/text so they can live in git
requirements.txt
.gitignore
```

Not included in the repo (see **Getting the data** / **Trained weights** below):
`datasets/`, `kaggle_rdd2022_india/`, `runs/` (training outputs and `.pt` checkpoints), `.env`.

## Setup

1. Python 3.10+ (developed on 3.14) with a working PyTorch install matching your GPU/CPU.
   Install PyTorch first by following https://pytorch.org/get-started/locally/, then:

   ```powershell
   pip install -r requirements.txt
   ```

2. Create a `.env` file in the project root with your Roboflow API key (used to download
   the Aegis dataset programmatically):

   ```
   ROBOFLOW_API_KEY=your_key_here
   ```

   Get a key from https://app.roboflow.com/settings/api after creating a free account.

## Getting the data

Datasets are not included in this repo (too large / third-party licensed). The notebook
downloads/prepares them for you, but one dataset needs a manual step first:

1. **Aegis Pothole dataset (Roboflow)** — downloaded automatically by the notebook
   (section 3.1) using your `ROBOFLOW_API_KEY`. Source project:
   `workspace=aegis`, `project=pothole-detection-i00zy`, `version=2`, format `yolov8`.

2. **RDD2022-India (Kaggle)** — Kaggle requires a logged-in download, so this one is manual:
   - Download from https://www.kaggle.com/datasets/vidishbijalwan/rdd2022-india-pothole-d40
   - Save the zip as `kaggle_rdd2022_india/rdd2022-india-pothole-d40.zip`
   - The notebook (section 3.3) extracts it, filters to the `D40` (pothole) class only
     (the dataset's other XML classes are *not* potholes), converts annotations to YOLO
     format, and splits into train/val/test.

Both steps are idempotent — re-running the notebook skips any dataset that's already
prepared under `datasets/`.

## Running the pipeline

**Interactively:** open `cross_dataset_pothole.ipynb` in Jupyter/VS Code and run all cells
top to bottom.

**Headlessly** (e.g. for a long unattended training run):

```powershell
python run_cells.py 0 22
```

`run_cells.py <start> <end>` executes notebook code cells by index (0-based, inclusive)
in a fresh kernel and saves outputs back into the `.ipynb`. Always start from cell `0` —
each invocation starts a new kernel, so earlier cells' variables (config, dataset paths,
etc.) need to be rebuilt every time.

The notebook, in order:
1. Installs dependencies and loads config (section 1–2)
2. Downloads/prepares Aegis and RDD-India, builds a balanced combined dataset (section 3–4)
3. Trains the multi-source model (section 5)
4. Runs cross-dataset evaluation on both held-out test sets (section 6)
5. Computes pothole size-stratified detection performance (section 7)
6. Trains and evaluates an Aegis-only baseline for comparison (section 9)

Training is configured for 40 epochs / imgsz 640 / batch 16 (see `CONFIG` in section 2) and
is GPU-bound — on a low-end GPU (e.g. 4GB VRAM) the full combined-dataset run takes several
hours. Both training steps are idempotent: if `runs/cross_dataset/<name>/weights/best.pt`
already exists, training is skipped and the existing weights are evaluated.

## Running the demo

Once both models are trained (`runs/cross_dataset/baseline_aegis/weights/best.pt` and
`runs/cross_dataset/multi_source/weights/best.pt` exist), with sample images in
`demo_images/`:

```powershell
python demo.py                          # runs on every image in demo_images/, saves annotated outputs
python demo.py --image path/to/img.jpg  # single image
python demo.py --folder my_images/      # a different folder
python demo.py --webcam                 # live webcam
python demo.py --video road.mp4         # video file
python demo.py --conf 0.15              # adjust detection confidence threshold (default 0.25)
```

Annotated results are saved under `demo_results/<baseline|multi>/`.

`demo2.py` instead builds one side-by-side `original | baseline | multi-source` comparison
image per input (saved to `demo_results/comparison/`) and opens each one for a quick visual
check — press Enter in the terminal to advance to the next image.

## Trained weights

Checkpoints (`.pt` files) are not included in this repo. After running the pipeline you'll
have them locally at:
- `runs/cross_dataset/baseline_aegis/weights/best.pt`
- `runs/cross_dataset/multi_source/weights/best.pt`

If you want to share trained weights, use GitHub Releases or a model hub (e.g. Hugging
Face) rather than committing `.pt` files to the repo.
