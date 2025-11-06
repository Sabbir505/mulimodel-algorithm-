# Multimodal Emotion Recognition Algorithm

A hybrid Tensor-Attention fusion approach for multimodal emotion recognition from physiological signals (EDA and PPG).

## Overview

This repository contains the implementation of a multimodal emotion recognition system that combines:
- **Tensor Fusion** with PCA-based learnable projections
- **Attention Fusion** with cosine similarity
- **Stacking Ensemble** for classification

The algorithm recognizes 5 emotions: Neutral, Happy, Sad, Angry, and Relaxed.

## Features

- Multimodal feature extraction (EDA: 27 features, PPG: 32 features)
- Hybrid Tensor-Attention fusion mechanism
- PCA-based learnable projections
- Stacking ensemble classifier
- Support for real datasets (WESAD, DEAP)
- Synthetic data generation for testing

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run on Synthetic Data (Default)
```bash
python simulation.py
```

### Run on Public Datasets
```bash
python simulation.py --public --path ./data
```

### Custom Sample Size
```bash
python simulation.py --samples 200
```

## Dataset Support

- **WESAD**: Wearable Stress and Affect Detection dataset
- **DEAP**: Database for Emotion Analysis using Physiological signals
- **Synthetic**: Realistic physiological signal generation

## Requirements

See `requirements.txt` for full list of dependencies.

## Project Structure

```
/
├── simulation.py              # Main algorithm implementation
├── data/                      # Dataset directory
├── results/                   # Experiment results
└── README.md                  # This file
```

## Citation

If you use this code, please cite:

```
[Your paper citation will be added here]
```

## License

[Add your license here]

## Contact

[Add your contact information]

