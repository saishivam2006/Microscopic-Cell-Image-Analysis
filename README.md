# Microscopic Cell Image Analysis

## Abstract

This project implements a classical image analysis workflow for detecting candidate nuclei in 2D microscopy images. It combines image preprocessing, thresholding, watershed instance segmentation, raw intensity and shape measurements, descriptive plots, and comparison with manual instance annotations. A Streamlit dashboard supports interactive inspection. The workflow measures nuclear regions and does not delineate whole cells.

## Research motivation

Manual delineation of many nuclei takes time. A transparent computational workflow can help researchers inspect candidate boundaries and summarize measurements consistently. Its usefulness depends on image quality, staining, acquisition conditions, and agreement with annotations.

## Biological background

Fluorescence microscopy excites fluorophores and records emitted light through wavelength-selective optics. DNA-binding dyes such as DAPI can make nuclei visible. DAPI preferentially associates with AT-rich regions of double-stranded DNA. The recorded intensity also depends on staining, exposure, illumination, detector response, and background. This project does not establish molecular abundance or biological activity from pixel values.

The BBBC038 collection includes varied staining and imaging conditions, including histology. A displayed RGB channel is a color component and may not correspond to a separately acquired fluorescence channel. Check the source metadata before interpreting intensity.

## Problem statement and objectives

The task is to identify individual nuclear regions in a 2D image, retain a label for each detected region, and measure the resulting masks. The objectives are to

- inspect image data and annotations before processing
- compare thresholding methods and separate some touching regions with watershed
- measure area, shape, and raw selected-channel intensity
- export labels, tables, and plots with traceable object IDs
- evaluate predictions against aligned manual masks when available

## Dataset and licence

The example comes from the Broad Bioimage Benchmark Collection, [BBBC038 version 1](https://bbbc.broadinstitute.org/BBBC038), the 2018 Data Science Bowl nuclei dataset. The Broad entry reports CC0 for the images and provides the training archive and annotations. The collection contains varied organisms, imaging conditions, and stains. Each training image has a folder of individual PNG masks.

One training image and its masks are included under `data/raw/BBBC038_stage1_train/` for the walkthrough. To use the full training set, download `stage1_train.zip` from the official entry and extract its image-ID folders into that directory. Keep source images and annotations unchanged.

The dataset citation is provided in the references. The dataset licence does not establish a licence for this project's code. Choose a software licence before publishing the repository.

## Workflow

```mermaid
flowchart TD
    A[Raw image and optional manual masks] --> B[Select image plane or color channel]
    B --> C[Gaussian smoothing and contrast enhancement]
    C --> D[Threshold and morphological cleanup]
    D --> E[Watershed instance labels]
    B --> F[Measure raw intensity and label geometry]
    E --> F
    F --> G[CSV summaries and plots]
    A --> H[Compare manual and predicted labels]
    E --> H
```

## Methodology

### Image preprocessing

The loader supports single-plane grayscale and RGB or RGBA PNG, TIFF, JPEG, and BMP images. TIFF values are read with tifffile. Multipage TIFF files require explicit selection of a 2D plane before use. JPEG compression can change pixel values, so use lossless scientific images for quantitative intensity work.

The example selects channel 0 for color images. Gaussian filtering with sigma 1 reduces fine variation. CLAHE adjusts local contrast with a clip limit of 0.02. These operations preserve spatial dimensions while changing intensities. Measurements use the original selected channel.

### Segmentation

The modules provide global, Otsu, and adaptive thresholding. Morphological opening, closing, hole filling, and area filtering can remove small regions or connect nearby ones. The example uses Otsu thresholding followed by distance-transform watershed, with a minimum area of 30 pixels, opening radius 1, closing radius 2, and marker spacing 8 pixels. These settings are demonstration choices and require review for each dataset.

### Feature extraction

Each positive label produces one CSV row. The `nucleus_id` corresponds to the label value in the saved TIFF. Features include area, perimeter, ellipse axis lengths, eccentricity, solidity, circularity, and mean, minimum, and maximum raw intensity. Geometry is expressed in pixels or pixel squared. Physical units require spatial calibration. Circularity is calculated as 4π times area divided by squared perimeter when the perimeter is positive.

### Statistical analysis

The analysis produces detection counts, per-image descriptive summaries, pooled object summaries, distributions, and an area versus intensity scatterplot. Summary statistics describe detected objects. Objects from the same field can be correlated. Biological inference requires a study design with appropriate independent replicates.

### Evaluation methodology

Manual PNG masks are combined into an instance label map after checking dimensions and overlap. Pixel precision, recall, intersection over union, and Dice compare foreground pixels. Object matching uses one-to-one assignment with an IoU threshold of 0.5 by default. Object precision, recall, and F1 use matched and unmatched instances. Mean matched IoU describes the matched subset only. Undefined scores are represented as missing values.

## Saved experimental results

The files prefixed `legacy_` in `outputs/` came from an earlier run on one BBBC038 training image, `00071198d059ba7f5914a526d124d28e6d010c92466da21d4a04cd5413362552.png`. The saved evaluation reports 27 annotated objects, 19 predicted objects, and 15 matches at IoU 0.5.

| Metric | Saved value |
|---|---:|
| Pixel IoU | 0.692 |
| Pixel Dice | 0.818 |
| Pixel precision | 0.975 |
| Pixel recall | 0.704 |
| Object precision | 0.789 |
| Object recall | 0.556 |
| Object F1 | 0.652 |
| Mean matched IoU | 0.738 |

The saved feature summary reports a median detected area of 213 pixels squared across 19 objects. The historical outputs lack a complete environment and parameter record. The current walkthrough includes preprocessing before segmentation and may produce different results. Rerun the notebooks to obtain results for this version. One training image cannot establish general performance.

[Saved evaluation table](outputs/measurements/legacy_segmentation_evaluation.csv) and [boundary comparison](outputs/figures/legacy_segmentation_ground_truth_comparison.png) are available for inspection.

## Limitations

- Dim, touching, irregular, or out-of-focus nuclei can be missed, merged, or split.
- Bright debris and uneven illumination can generate false detections.
- Thresholds and pixel-based morphology depend on image resolution and contrast.
- Raw intensity is sensitive to acquisition and staining. The workflow does not perform background or instrument calibration.
- Manual annotations can contain uncertainty. The example is a single 2D field.
- The project does not segment cytoplasm or cell membranes.

## Future improvements

Evaluate a predefined parameter set across independent images and acquisition groups. Record configuration and dependency versions with each run. Add physical pixel calibration and background correction when acquisition metadata and controls support them. Compare alternative instance segmentation methods using the same annotations and report failures by image type.

## Repository layout

```text
Microscopic-Cell-Image-Analysis/
├── data/
│   ├── raw/                 # Example and optional full dataset
│   ├── processed/           # Preprocessed images
│   └── masks/               # Reserved for local masks
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_image_preprocessing.ipynb
│   ├── 03_nuclei_segmentation.ipynb
│   └── 04_quantitative_analysis.ipynb
├── src/
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── feature_extraction.py
│   ├── analysis.py
│   └── evaluation.py
├── dashboard/app.py
├── outputs/
│   ├── figures/
│   ├── masks/
│   └── measurements/
├── tests/test_pipeline.py
├── requirements.txt
└── README.md
```

## Installation

From the project directory on Windows PowerShell, create an environment and install dependencies.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `python3 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`. Record the Python version and `python -m pip freeze` for reproducible runs. Dependency minimums allow compatible newer versions, which can affect numerical results.

## Run the project

Start Jupyter with the environment's Python and open the four notebooks in numerical order.

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook
```

The notebooks select the first image in sorted order. The second saves a processed image under `data/processed`. The third saves instance labels under `outputs/masks`. The fourth writes measurements and evaluation tables under `outputs/measurements` and plots under `outputs/figures`. Existing files with the same names are replaced on rerun.

Start the dashboard with

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Upload a single image, select the nuclear channel, inspect boundaries, and download the measurement CSV. Evaluation in the dashboard requires a unique matching local BBBC038 filename and valid masks. Verify the uploaded image is the corresponding source image before interpreting scores.

Run the synthetic software tests with

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## CV description

Developed a Python microscopy analysis workflow for nuclear segmentation, quantitative shape and intensity measurements, and annotation-based evaluation. Built a Streamlit dashboard and reproducible notebooks using OpenCV, scikit-image, SciPy, and pandas.

## Internship interview topics

- Fluorescence excitation, emission, staining, and acquisition effects
- Pixel data types, channels, spatial resolution, and calibration
- Gaussian smoothing, histogram equalization, and CLAHE
- Global, Otsu, and adaptive thresholding
- Morphology, distance transforms, markers, and watershed
- Connected components and instance labels
- Region properties, perimeter estimation, and intensity measurements
- IoU, Dice, precision, recall, F1, and one-to-one matching
- False detections, missed objects, merges, and splits
- Reproducibility, annotation uncertainty, and independent biological replicates

## References

1. Broad Bioimage Benchmark Collection. [BBBC038, Kaggle 2018 Data Science Bowl](https://bbbc.broadinstitute.org/BBBC038).
2. Caicedo JC et al. [Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl](https://doi.org/10.1038/s41592-019-0612-7). *Nature Methods* 16, 1247–1253, 2019.
3. Ljosa V, Sokolnicki KL, Carpenter AE. [Annotated high-throughput microscopy image sets for validation](https://doi.org/10.1038/nmeth.2083). *Nature Methods* 9, 637, 2012.
4. [A quick guide to light microscopy in cell biology](https://pmc.ncbi.nlm.nih.gov/articles/PMC4713126/). Overview of fluorescence microscopy and nuclear stains.
5. [Labeling nuclear DNA using DAPI](https://pubmed.ncbi.nlm.nih.gov/21205856/). Protocol describing DAPI binding and nuclear labeling.
