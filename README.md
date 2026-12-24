<div align="center">

# Land Cover Segmentation for Land Surface Temperature Analysis in Riau

**How well can a frozen satellite foundation model map land cover from Landsat, as an input for land surface temperature (LST) prediction?**
A Landsat 8/9 pipeline for Riau, Indonesia: dataset extraction, 13-class LULC segmentation with DINOv3-SAT, and province-wide LULC prediction.

![Python](https://img.shields.io/badge/Python-notebooks-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DINOv3--SAT-EE4C2C?logo=pytorch&logoColor=white)
![Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-data%20source-4285F4?logo=googleearth&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-runtime-20BEFF?logo=kaggle&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20code-lightgrey)

</div>

---

## Overview

Land use and land cover (LULC) influences surface temperature, but reference LULC maps are not always available for the place and time of interest. This project builds the data and the LULC model needed to test whether *predicted* land cover can support LST prediction.

This repository covers the first part of that work:

1. **Extract** aligned Landsat, LULC and LST patches for Riau from Google Earth Engine.
2. **Train** a light segmentation head on top of a frozen DINOv3 satellite backbone.
3. **Predict** LULC for every patch, ready for the LST stage.

> [!NOTE]
> The LST regression itself is not part of this repository yet. The LST target and its supporting features are already included in the extracted dataset.

## Study design

| | |
| --- | --- |
| **Study area** | Riau Province, Indonesia: 1,725 patches of 256 × 256 pixels at 30 m (7.68 × 7.68 km each, EPSG:3857) |
| **Period** | 2025 |
| **Imagery** | Landsat 8/9 Collection 2 Level-2, 6 surface reflectance bands (Blue, Green, Red, NIR, SWIR1, SWIR2), cloud-masked median composite |
| **Reference labels** | MapBiomas Indonesia Collection 4 (2025), 13 classes |
| **Auxiliary features** | LST, NDVI, NDBI, elevation, slope, aspect (SRTM), air temperature (ERA5-Land) |
| **Split** | By spatial blocks of 4 × 4 patches (30.72 km): 1,352 train / 194 val / 179 test patches, no block shared between splits |
| **Backbone** | `facebook/dinov3-vitl16-pretrain-sat493m` (ViT-L/16), fully frozen, patch embedding extended from 3 to 6 channels |
| **Head** | Multi-feature fusion (MFF) of transformer blocks 6, 12, 18 and 24; 3.4 M trainable parameters against 303.9 M frozen |
| **Training** | Class-weighted cross-entropy, AdamW (lr 1e-4), cosine schedule, batch 16, early stopping on val mIoU (patience 10), seed 42 |

## Pipeline

```mermaid
flowchart LR
    A["1 · Extraction<br/>Earth Engine to patches"] --> B["2 · Segmentation<br/>DINOv3-SAT + MFF"]
    A --> C["3 · Inference<br/>LULC for all patches"]
    B --> C
    C -.-> D["LST regression<br/>(not included yet)"]
    A -.-> D
```

| Notebook | What it does | Output |
| --- | --- | --- |
| `lulc-lst-extract-dataset` | Builds clean and cloudy Landsat composites, tiles Riau into a grid, downloads imagery, labels and auxiliary features in parallel with retry and resume, flags invalid pixels, publishes the dataset to Kaggle | `.npy` and GeoTIFF patches, three metadata CSVs |
| `lulc-lst-lulc-segmentation` | Creates the spatial split, computes normalisation statistics and class weights from the train set only, trains the MFF head, evaluates on the test set | Head checkpoint, `run_config.json`, `normalization_stats.json`, metrics, test predictions |
| `lulc-lst-lulc-segmentation-inference` | Loads the best checkpoint, predicts all 1,725 patches, checks the result against the earlier test predictions | `predicted_lulc_all/*_pred.npy`, `prediction_source.csv` |

Predictions are stored as original MapBiomas class codes (`uint8`), not as model indices.

## Getting started

The notebooks were run on Kaggle with an NVIDIA Tesla T4 (extraction can also run on Colab or locally).

1. **Run in order:** extraction, segmentation, inference. Attach the extracted dataset to notebooks 2 and 3, and the output of notebook 2 to notebook 3.
2. **Earth Engine (notebook 1).** Copy `.env.example` to `.env` and set `GEE_PROJECT_ID`. Fill in `GEE_SERVICE_ACCOUNT_EMAIL` and `GEE_SERVICE_ACCOUNT_KEY_FILE` for non-interactive access, or leave them empty to log in through the browser.
3. **Hugging Face (notebooks 2 and 3).** The DINOv3 weights are gated: request access on the model page, then add your token as a Kaggle secret named `HF_TOKEN`.
4. **Quick test.** Set `MAX_PATCHES=20` to extract only the first 20 patches.

> [!WARNING]
> Never commit `.env`, API tokens or service account key files. Clear any token from a notebook, including its saved outputs, before pushing.

No raster data or model weights are stored in the repository. The full dataset is about 11.6 GB zipped.

<details>
<summary><b>Configuration variables</b></summary>

| Variable | Default | Used for |
| --- | --- | --- |
| `EXTRACTION_WORKERS` | 8 | Parallel Earth Engine requests |
| `GEE_MAX_RETRIES` | 3 | Attempts per request |
| `GEE_RETRY_BACKOFF_SECONDS` | 2.0 | Wait between attempts |
| `SHOW_INTERACTIVE_MAP` | 1 | Set to 0 for headless runs |
| `MAX_PATCHES` | empty | Empty means all patches |
| `BATCH_SIZE` | 16 | Training |
| `EPOCHS` | 50 | Maximum epochs |
| `LEARNING_RATE` | 1e-4 | Training |
| `EARLY_STOP_PATIENCE` | 10 | Epochs without val mIoU improvement |
| `BLOCK_SIZE_PATCHES` | 4 | Spatial block size; changing it changes the split |
| `NORM_STATS_SAMPLE_SIZE` | 300 | Train patches used for normalisation statistics |

</details>

<details>
<summary><b>Main dependencies</b></summary>

`earthengine-api`, `geemap`, `rasterio`, `python-dotenv`, `kaggle`, `numpy`, `pandas`, `torch`, `transformers`, `scikit-learn`, `albumentations`, `opencv-python`, `matplotlib`, `tqdm`.

</details>

## Selected results

Test set of 179 patches from 14 spatial blocks that were not used in training.

| Metric | Value |
| --- | --- |
| Pixel accuracy | **72.61%** |
| Mean IoU | **39.81%** |
| Macro F1 | **49.70%** |

Training stopped at epoch 32 of 50 after 77 minutes; the best validation mIoU was 39.94%.

| Class | MapBiomas code | Train pixels (%) | Recall (%) | IoU (%) | F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| River, lake, ocean | 33 | 7.26 | 95.05 | 93.62 | 96.70 |
| Peat swamp forest | 76 | 10.02 | 90.44 | 84.41 | 91.54 |
| Oil palm | 35 | 34.70 | 84.20 | 75.07 | 85.76 |
| Pulpwood plantation | 9 | 9.06 | 89.94 | 66.79 | 80.09 |
| Forest formation | 3 | 8.40 | 73.54 | 57.71 | 73.18 |
| Mangrove | 5 | 2.01 | 84.11 | 44.64 | 61.73 |
| Urban area | 24 | 1.13 | 79.65 | 28.73 | 44.63 |
| Other agriculture | 21 | 22.80 | 32.67 | 28.04 | 43.80 |
| Non-forest natural vegetation | 13 | 3.76 | 44.82 | 18.01 | 30.52 |
| Rice paddy | 40 | 0.55 | 76.63 | 10.18 | 18.48 |
| Mining pit | 30 | 0.18 | 43.24 | 4.94 | 9.42 |
| Other non-vegetation | 25 | 0.12 | 21.21 | 4.59 | 8.78 |
| Aquaculture | 31 | 0.01 | 55.59 | 0.75 | 1.48 |

Water, peat swamp forest and oil palm are mapped reliably. Rare classes are not: rice paddy and aquaculture have fair recall but very low IoU, which means the model also predicts them in many places where they do not occur.

## Limitations

- **Labels are a map product.** Scores measure agreement with MapBiomas, not with field observations.
- **Most predictions are not out-of-sample.** Of the 1,725 predicted patches, 1,546 come from the train or validation blocks. Use the `seg_split` column in `prediction_source.csv` and evaluate the LST stage on `seg_test` patches to avoid optimistic results.
- **Rare classes are unstable.** Aquaculture covers 0.01% of train pixels and appears in 4 test patches; its loss weight exceeds 1,400.
- **One split, one seed.** No confidence intervals are reported, and neighbouring blocks are not separated by a buffer.
- **LST is not cloud-masked.** It is a median over scenes with 10–40% cloud cover, so some cloud contamination may remain.

## Key references

- Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment, 202*, 18–27.
- Muñoz-Sabater, J., et al. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data, 13*(9), 4349–4383.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929.
- Siméoni, O., et al. (2025). DINOv3. *arXiv:2508.10104* (preprint).

**Data:** Landsat 8/9 Collection 2 Level-2 (USGS), MapBiomas Indonesia Collection 4, SRTM (USGS), ERA5-Land (ECMWF).

## Author and supervisors

**Author:** Nevin Thang

**Supervisors (Dosen Pembimbing):**
- Dr.Eng. Laksmita Rahadianti, S.Kom., M.Sc.
- Aruni Yasmin Azizah, S.Kom., M.Comp.Sc.
