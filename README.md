<div align="center">

# Land Cover and Land Surface Temperature in Riau

**How much does land cover help predict land surface temperature (LST), and does predicted land cover work as well as a reference map?**
A Landsat 8/9 pipeline for Riau, Indonesia: dataset extraction, 13-class LULC segmentation with DINOv3-SAT, and LST regression with spatial cross-validation.

![Python](https://img.shields.io/badge/Python-notebooks-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DINOv3--SAT-EE4C2C?logo=pytorch&logoColor=white)
![Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-data%20source-4285F4?logo=googleearth&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-runtime-20BEFF?logo=kaggle&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20code-lightgrey)

</div>

---

## Overview

Land use and land cover (LULC) influences surface temperature, but reference LULC maps are not always available for the place and time of interest. This project predicts LULC from Landsat imagery, then uses it to predict LST and to measure how land cover classes differ in temperature.

| | Research question |
| --- | --- |
| **RQ1** | How much does LULC improve LST prediction, on its own and on top of spectral indices (NDVI, NDBI)? |
| **RQ2** | How much warmer or cooler is each LULC class, and is the answer the same with predicted LULC as with MapBiomas labels? |

**In short:** LULC adds a small gain on top of NDVI and NDBI (about +0.01 R²), and predicted LULC performs about as well as MapBiomas labels. Class differences are clear: within the same patch, urban areas are about 3.8 °C warmer than forest.

## Study design

### Data and segmentation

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

### LST regression

| | |
| --- | --- |
| **Target** | LST (°C) from the Landsat thermal band |
| **Samples** | 461,484 valid pixels from 1,547 patches, up to 300 per patch |
| **Model** | Random Forest, 100 trees, same hyperparameters for every feature set |
| **Evaluation** | 5-fold cross-validation under three designs: 15 km blocks (main, 2 repeats), 54 km blocks, and random pixels |
| **Comparison** | Paired R² differences on identical pixels and folds, 95% intervals with the Nadeau–Bengio correction |
| **Class effects** | Linear regression with spline controls and one intercept per patch, standard errors clustered by 15 km block, forest formation as reference |

Six feature sets separate the contribution of LULC from that of the spectral indices:

| Feature set | Terrain + air temperature | NDVI + NDBI | LULC |
| --- | :---: | :---: | --- |
| `dasar` (baseline) | ✓ | | |
| `spektral` (spectral) | ✓ | ✓ | |
| `gt_total` | ✓ | | MapBiomas |
| `pred_total` | ✓ | | Predicted |
| `gt_plus` | ✓ | ✓ | MapBiomas |
| `pred_plus` | ✓ | ✓ | Predicted |

Class effects are reported in two forms. The **total** effect leaves NDVI and NDBI out, so it includes the influence of land cover through vegetation and built-up surfaces. The **direct** effect controls for both and shows what remains.

## Pipeline

```mermaid
flowchart LR
    A["1 · Extraction<br/>Earth Engine to patches"] --> B["2 · Segmentation<br/>DINOv3-SAT + MFF"]
    A --> C["3 · Inference<br/>LULC for all patches"]
    B --> C
    C --> D["4 · LST regression<br/>MapBiomas vs predicted LULC"]
    A --> D
```

| Notebook | What it does | Output |
| --- | --- | --- |
| `lulc-lst-extract-dataset` | Builds clean and cloudy Landsat composites, tiles Riau into a grid, downloads imagery, labels and auxiliary features in parallel with retry and resume, flags invalid pixels, publishes the dataset to Kaggle | `.npy` and GeoTIFF patches, three metadata CSVs |
| `lulc-lst-lulc-segmentation` | Creates the spatial split, computes normalisation statistics and class weights from the train set only, trains the MFF head, evaluates on the test set | Head checkpoint, `run_config.json`, `normalization_stats.json`, metrics, test predictions |
| `lulc-lst-lulc-segmentation-inference` | Loads the best checkpoint, predicts all 1,725 patches, checks the result against the earlier test predictions | `predicted_lulc_all/*_pred.npy`, `prediction_source.csv` |
| `lst-regression-v4-lulc-comparison` | Checks the data, samples valid pixels, tunes and trains the Random Forests, compares the six feature sets, estimates the effect of each LULC class | `results_per_fold.csv`, `paired_comparisons.csv`, `class_effects.csv`, `gates.csv`, `summary.json`, figures |

The regression notebook logs each data check as passed, noted or failed, and stops on a critical failure. LULC predictions are stored as original MapBiomas class codes (`uint8`), not as model indices.

## Getting started

Notebooks 2 and 3 were run on Kaggle with an NVIDIA Tesla T4. Notebook 1 can also run on Colab or locally. Notebook 4 needs only a CPU; its main training loop took about 48 minutes on 4 cores.

1. **Run in order:** extraction, segmentation, inference, regression. Attach the extracted dataset to notebooks 2, 3 and 4, the output of notebook 2 to notebook 3, and the output of notebook 3 to notebook 4.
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

`earthengine-api`, `geemap`, `rasterio`, `python-dotenv`, `kaggle`, `numpy`, `pandas`, `scipy`, `torch`, `transformers`, `scikit-learn`, `albumentations`, `opencv-python`, `matplotlib`, `tqdm`.

</details>

## Selected results

### LULC segmentation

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

### RQ1: does LULC improve LST prediction?

Mean R² across folds:

| Feature set | 15 km blocks (main) | 54 km blocks | Random pixels |
| --- | ---: | ---: | ---: |
| `dasar` | 0.310 | 0.026 | 0.548 |
| `spektral` | 0.365 | 0.138 | 0.558 |
| `gt_total` | 0.330 | 0.069 | 0.554 |
| `pred_total` | 0.330 | 0.071 | 0.563 |
| `gt_plus` | 0.373 | 0.140 | 0.573 |
| `pred_plus` | **0.374** | 0.140 | **0.577** |

Paired R² differences in the main design:

| Comparison | Difference | 95% interval |
| --- | ---: | --- |
| NDVI/NDBI over baseline | +0.056 | +0.020 to +0.091 |
| MapBiomas LULC over baseline | +0.020 | −0.004 to +0.045 |
| Predicted LULC over baseline | +0.020 | −0.012 to +0.052 |
| MapBiomas LULC over NDVI/NDBI | +0.008 | +0.002 to +0.014 |
| Predicted LULC over NDVI/NDBI | +0.009 | +0.003 to +0.015 |
| MapBiomas vs predicted LULC, both with NDVI/NDBI | −0.001 | −0.008 to +0.005 |

- **LULC adds little once NDVI and NDBI are known.** The gain is positive but small in the main design, and not distinguishable from zero with 54 km blocks.
- **LULC alone is less informative than NDVI and NDBI.** Its gain over the baseline is positive in all three designs, but the interval includes zero in the main one.
- **The LULC source makes no detectable difference** in either block design.
- **Absolute scores depend heavily on the design.** Random pixel splits score far higher because test pixels lie next to training pixels.

### RQ2: how do LULC classes differ in LST?

Difference from forest formation within the same patch, in °C:

| Class | Total, MapBiomas (95% interval) | Total, predicted | Direct, MapBiomas |
| --- | ---: | ---: | ---: |
| Urban area | **+3.77** (3.34 to 4.19) | +2.70 | +1.47 |
| Other non-vegetation | +3.18 (2.63 to 3.73) | +2.79 | +0.80 |
| Rice paddy | +1.93 (1.55 to 2.31) | +1.86 | +0.40 |
| Mining pit | +1.78 (1.30 to 2.26) | +1.63 | −0.17 |
| Other agriculture | +1.20 (1.04 to 1.37) | +1.56 | +0.50 |
| Non-forest natural vegetation | +1.17 (1.00 to 1.34) | +1.45 | +0.49 |
| Pulpwood plantation | +0.91 (0.64 to 1.17) | +1.28 | +0.33 |
| Oil palm | +0.50 (0.32 to 0.68) | +0.66 | +0.18 |
| River, lake, ocean | +0.46 (0.07 to 0.85) | +0.57 | −0.59 |
| Mangrove | +0.37 (0.02 to 0.72) | +1.04 | +0.10 |
| Peat swamp forest | **−0.80** (−1.03 to −0.56) | −0.45 | −0.51 |

Aquaculture is left out because it appears in only 8 of the sampled patches.

- **Built-up and bare surfaces are the warmest, peat swamp forest the coolest.** Most differences shrink by more than half once NDVI and NDBI are controlled, which suggests that much of the class effect runs through vegetation and built-up cover.
- **Predicted LULC gives a similar ranking.** The correlation with MapBiomas effects is 0.97 (0.93 on segmentation test patches), but the warmest classes come out less extreme (overall slope 0.88). Urban areas and mangrove differ the most.

## Limitations

- **Labels are a map product.** Scores measure agreement with MapBiomas, not with field observations.
- **Most LULC predictions are not out-of-sample.** Of the 1,725 predicted patches, 1,546 come from the train or validation blocks. On segmentation test patches, predicted LULC scored slightly below MapBiomas LULC in the LST regression (R² lower by 0.009 without and 0.003 with NDVI/NDBI).
- **Rare classes are unstable.** Aquaculture covers 0.01% of train pixels and appears in 4 test patches; its loss weight exceeds 1,400.
- **One segmentation split, one seed.** Segmentation scores have no confidence intervals, and neighbouring blocks are not separated by a buffer.
- **LST is not cloud-masked.** It is a median over scenes with 10–40% cloud cover, so some cloud contamination may remain.
- **Many pixels have no usable LST.** About 41% of pixels were dropped, mostly because LST or air temperature was missing, and 178 patches were excluded.
- **LST stays correlated beyond the block size.** The variogram range is about 96 km, larger than both block designs, so even the blocked scores may be optimistic for new regions.
- **Class effects are adjusted associations, not proven causes.** Soil moisture, plantation age and irrigation are not measured, and the thermal band is natively coarser (100 m) than the 30 m grid.
- **Tuning and evaluation share data.** Absolute regression scores are slightly optimistic; comparisons between feature sets use the same settings.

## Key references

- Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment, 202*, 18–27.
- Muñoz-Sabater, J., et al. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data, 13*(9), 4349–4383.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
- Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929.
- Siméoni, O., et al. (2025). DINOv3. *arXiv:2508.10104* (preprint).

**Data:** Landsat 8/9 Collection 2 Level-2 (USGS), MapBiomas Indonesia Collection 4, SRTM (USGS), ERA5-Land (ECMWF).

## Author and supervisors

**Author:** Nevin Thang

**Supervisors (Dosen Pembimbing):**
- Dr.Eng. Laksmita Rahadianti, S.Kom., M.Sc.
- Aruni Yasmin Azizah, S.Kom., M.Comp.Sc.