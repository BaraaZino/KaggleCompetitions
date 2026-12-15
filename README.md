# Cell Instance Segmentation

This repository contains a Kaggle-ready Mask R-CNN solution for the **KAUST vs KKU Tournament — Round 3** cell-segmentation competition. The notebook trains an instance-segmentation model, predicts masks for the test images, and writes a Kaggle-compatible `submission.csv`.

## Notebook

Open the maintained notebook here: [SoorySolutionComp3.ipynb](./SoorySolutionComp3.ipynb)

The filename is intentionally preserved so existing links to the notebook continue to work.

## What the notebook does

- decodes the competition's run-length encoded masks;
- splits images (rather than individual annotations) into train and validation sets to prevent leakage;
- applies geometric and colour augmentation with Albumentations;
- fine-tunes a two-class Mask R-CNN (background + cell) with a ResNet-50 FPN backbone;
- saves an epoch checkpoint and reports training/validation losses; and
- thresholds, de-overlaps, and re-encodes predicted masks into `submission.csv`.

## Running on Kaggle

1. Add the competition dataset to a Kaggle notebook.
2. Attach any checkpoint dataset you want to use for inference.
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

## Reproducibility and maintenance notes

- The random seed is fixed to `2025`.
- The validation split is performed at image level with a fixed seed.
- Keep the notebook's output checkpoints outside Git; model binaries can be hundreds of megabytes.
- If Albumentations or torchvision changes its API, update the imports and model-construction cell together. In particular, newer torchvision releases prefer the `weights=` argument over the deprecated `pretrained=` argument.

## License

No license has been declared for this repository. Treat the notebook as an educational/competition artifact unless the author adds explicit licensing terms.
