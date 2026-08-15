# Representation-Compatible Open Boundary Learning for Open-Set Skeleton Action Recognition

This repository provides the official implementation of the paper “Representation-Compatible Open Boundary Learning for Open-Set Skeleton Action Recognition.”

This work focuses on open-set skeleton action recognition. During training, only known-class samples are used. Representation-compatible open boundary learning constructs unknown-side boundary constraints while preserving the discriminative structure of known classes. During inference, global boundary evidence is further combined with local geometric evidence from the predicted class for unknown action detection.

The code supports experiments on NTU60, NTU120, and BABEL120.

## Repository Structure

    ├── main.py
    ├── ash.py
    ├── ccg_decision_ntu60.py
    ├── ccg_decision_ntu120.py
    ├── ccg_decision_babel120.py
    │
    ├── model/
    ├── graph/
    ├── feeders/
    ├── babel_local/
    ├── torchlight/
    │
    ├── NTU60/
    │   ├── config.yaml
    │   └── test/
    │       └── config.yaml
    │
    ├── NTU120/
    │   ├── config.yaml
    │   └── test/
    │       └── config.yaml
    │
    ├── BABEL120/
    │   ├── config.yaml
    │   ├── test/
    │   │   └── config.yaml
    │   └── BABEL120build_babel120_countbalanced_split_comb1to5.py
    │
    ├── preprocessing/
    │   ├── NTU60/
    │   ├── NTU120/
    │   ├── BABEL120/
    │   └── common/
    │
    └── checkpoints/
        ├── NTU60/
        ├── NTU120/
        ├── BABEL120/
        └── SHA256SUMS.txt



## Main Components

- main.py: unified entry point for model training, evaluation, and feature export.
- model/: implementation of the skeleton action recognition model.
- feeders/ and babel_local/: data loading and open-set evaluation utilities.
- preprocessing/: scripts for open-set data preparation and class split construction.
- ccg_decision_*.py: Class-Conditional Geometry (CCG) decision implementations for NTU60, NTU120, and BABEL120.
- checkpoints/: pretrained models and SHA256 checksum information.

## Requirements

The main experimental environment used in the paper is:

    Python 3.8.20
    PyTorch 2.0.0
    CUDA 11.8

Using an isolated Conda environment is recommended.

## Data Preparation

The original NTU RGB+D, NTU RGB+D 120, and BABEL datasets are not included in this repository.

Please obtain the datasets according to their official licenses and usage requirements, and prepare the required data locally.


### NTU60

The main NTU60 setting contains 55 known classes and 5 unseen classes.

The unseen class indices are:

    [22, 23, 33, 46, 56]
    
All class indices are 0-based.

The data split script is:

    preprocessing/NTU60/nturgbd-unseen_mix.py
    
After generating the seen and unseen subsets, use:

    preprocessing/common/cat_seen_unseen.py
    
to construct the mixed open-set evaluation set.

The released configuration expects:

    data/NTU60/NTU60_all_seen_56.npz
    data/NTU60/NTU60_all_mixtest_56.npz

### NTU120
The main NTU120 setting contains 110 known classes and 10 unseen classes.

The released NTU120 configuration uses the following comb1 split:

    [2, 8, 40, 41, 42, 49, 50, 51, 87, 89]

All class indices are 0-based.

The data split script is:

    preprocessing/NTU120/nturgbd-unseen_mix_ntu120.py

The script contains the five unseen-class combinations used in the paper.

For example, comb1 can be generated with:

    python preprocessing/NTU120/nturgbd-unseen_mix_ntu120.py --input <PATH_TO_NTU120_ALL_NPZ> --output-dir ./data/NTU120 --comb 1

The mixed evaluation set can then be constructed with:

    python preprocessing/common/cat_seen_unseen.py --dataset ntu120 --seen ./data/NTU120/NTU120_all_seen_111_comb_1.npz --unseen ./data/NTU120/NTU120_all_unseen_111_comb_1.npz --output ./data/NTU120/NTU120_all_mixtest_111_comb_1.npz

### BABEL120

The main BABEL120 setting contains 110 known classes and 10 unseen classes.

The main comb1 split is:
    
    [8, 20, 26, 36, 52, 67, 74, 93, 106, 110]

All class indices are 0-based.

The five unseen-class combinations used in the paper are defined in:

    BABEL120/BABEL120build_babel120_countbalanced_split_comb1to5.py
    
BABEL data and label files are not redistributed with this repository. Please obtain the required data according to the official BABEL license and construct the open-set splits locally using the provided scripts.

## Training

All commands should be executed from the repository root.

### NTU60  
    
    python main.py --config NTU60/config.yaml
### NTU120
    
    python main.py --config NTU120/config.yaml
### BABEL120

After preparing the corresponding data and open-set split:

    python main.py --config BABEL120/config.yaml

## Evaluation

The repository provides pretrained checkpoints that can be used with the corresponding data configurations for model evaluation and subsequent CCG decision.

### NTU60 
    
    python main.py --config NTU60/test/config.yaml
### NTU120
    
    python main.py --config NTU120/test/config.yaml
### BABEL120
    
    python main.py --config BABEL120/test/config.yaml
During evaluation, features, logits, and labels from the training and evaluation sets are also exported for the subsequent Class-Conditional Geometry decision.

The default export location is:
    <work_dir>/dynamic_export/

### Class-Conditional Geometry

After model evaluation and feature export, run the corresponding CCG script for each dataset.

NTU60: 

    python ccg_decision_ntu60.py --export-dir ./work_dir/NTU60/test/dynamic_export --output-dir ./work_dir/NTU60/test/ccg
NTU120:

    python ccg_decision_ntu120.py --export-dir ./work_dir/NTU120/test/dynamic_export --output-dir ./work_dir/NTU120/test/ccg
BABEL120:

    python ccg_decision_babel120.py --export-dir ./work_dir/BABEL120/test/dynamic_export --output-dir ./work_dir/BABEL120/test/ccg 

CCG constructs class prototypes and local geometric references from known-class training representations without retraining the recognition model.

Please refer to the paper for detailed experimental settings and quantitative results. The released code, configurations, and checkpoints are provided to support implementation and evaluation of the proposed method.

## Pretrained Models

The following pretrained checkpoints are provided for reference and evaluation with the corresponding configurations:

    checkpoints/NTU60/runs-100-72900.pt
    checkpoints/NTU120/runs-100-146900.pt
    checkpoints/BABEL120/runs-100-461300.pt
    
File integrity can be verified using:

    checkpoints/SHA256SUMS.txt

## Acknowledgement

This project uses HD-GCN as the backbone for skeleton action representation.

We thank the authors of HD-GCN and related open-source projects, as well as the authors of the NTU RGB+D, NTU RGB+D 120, and BABEL datasets.

Third-party code and datasets remain subject to their respective original licenses and terms of use.

## Citation

If you find this project useful for your research, please consider citing our paper.

The BibTeX entry will be added after publication.

