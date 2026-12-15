# Cell Instance Segmentation

This repository contains a Kaggle-ready Mask R-CNN solution for the **KAUST vs KKU Tournament — Round 3** cell-segmentation competition. The notebook trains an instance-segmentation model, predicts masks for the test images, and writes a Kaggle-compatible `submission.csv`.

## Notebook

[Open the notebook](./SoorySolutionComp3.ipynb)

For a local run, install the [dependencies](requirements.txt) with `python -m pip install -r requirements.txt` in a Jupyter environment. Set `CELL_DATA_DIR` to the folder containing `train.csv`, `train/` and `test/`.

## What the notebook does

- decodes the competition's run-length encoded masks;
- splits images (rather than individual annotations) into train and validation sets to prevent leakage;
- applies geometric and colour augmentation with Albumentations;
- fine-tunes a two-class Mask R-CNN (background + cell) with a ResNet-50 FPN backbone;
- saves an epoch checkpoint and reports training/validation losses; and
- thresholds, de-overlaps, and re-encodes predicted masks into `submission.csv`.

## Running on Kaggle

1. Add the competition dataset to a Kaggle notebook.
2. Enable a GPU and allow the pretrained weights to download, or use a runtime with cached weights.
3. Run the notebook cells from top to bottom. The default paths expect:

   ```text
   /kaggle/input/kaust-vs-kku-tournament-round-3/cells_segmentation/
   ├── train.csv
   ├── train/*.png
   └── test/*.png
   ```

4. Download `submission.csv` from the notebook output and submit it to Kaggle.

The notebook is designed for a CUDA runtime. CPU execution is supported by the device selection code, but a 50-epoch Mask R-CNN run is substantially slower.

## Expected input format

`train.csv` must contain one row per instance with `id` (image filename without `.png`) and `annotation` (a 1-indexed, space-separated RLE string). The submission has the columns `idx`, `id`, and `annotation`; images without a prediction are represented by `-1`.

## Checkpoints and validation

Training saves a model after each epoch. Inference uses the epoch with the lowest validation loss from the current run. To use an existing model, set `MODEL_CHECKPOINT` to its path before the inference cell. Use only compatible Mask R-CNN state dictionaries.

The split uses unique image IDs with seed 2025. The original validation fraction is 0.5%, so a small number of images can strongly affect model selection. Adjust `PCT_IMAGES_VALIDATION` in the configuration cell for larger validation runs.
