# HSI Segmentation Demo — Setup Guide

## Folder Structure Expected

```
hsi_demo/
├── app.py
├── requirements.txt
├── data/
│   └── indian_pines/
│       ├── Indian_pines_corrected.mat
│       └── Indian_pines_gt.mat
└── results/
    └── indian_pines/
        ├── CE/
        │   └── best_model.pth        ← SpectralMLP weights
        └── hybridsn/
            └── best_model.pth        ← HybridSN weights
```

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model Weight Paths

You can override model paths directly in the sidebar text input.
The default paths assume the structure above.

## Notes

- Inference runs on CPU — no GPU required for demo
- Both models can be run back-to-back; results are cached in session state
- The head-to-head comparison table appears automatically once both models have been run