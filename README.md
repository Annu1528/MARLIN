# MARLIN

## About
MARLIN is an explainable machine learning project for vessel behavioural risk classification from AIS (Automatic Identification System) data. It classifies vessel behaviour by risk level and uses explainable AI techniques to make model predictions transparent and interpretable.

## Files
- `marlin_revision_experiments.py` — main experiment script for MARLIN revision experiments, including model training and evaluation.
- `make_figures.py` — script to generate the project figures.
- `bootstrap_macro_f1_vessel_clustered.csv` — bootstrap macro-F1 results with vessel-clustered resampling.
- `calibration_bins.csv` — calibration results by prediction bin.
- `class_weight_tuning.csv` — results of class-weight tuning experiments.
- `model_comparison_purged_vs_original.csv` — comparison of models trained with purged versus original data splits.
- `per_vessel_type.csv` — performance results broken down by vessel type.
- `shap_importance_final.csv` — final SHAP feature-importance values.
- `unseen_vessels.csv` — results on unseen vessels.
- `fig3_error_distribution.png` — figure showing the error distribution.
- `fig4_shap_importance.png` — figure showing SHAP feature importance.
- `fig5_temporal.png` — figure showing temporal patterns/results.

## Technologies
Python, machine learning, SHAP (explainable AI).

## Author
Anushka Bansal — ABES Engineering College, B.Tech CSE-AIML, 2027.

GitHub: github.com/Annu1528
