# 21CSC305P Machine Learning - unit experiments on WaferSense data

Author: Balasudhan R (RA2411003012164). Guide: Dr. Subalalitha C N, Professor.

| Unit | Topic (course plan) | Notebook | Open in Colab |
|---|---|---|---|
| 1 | Dataset, statistics, probability, curve fitting | `notebooks/Unit1_statistics.ipynb` | [Colab](https://colab.research.google.com/github/BALASUDHAN1807/WaferSense-AI/blob/main/ml_course/notebooks/Unit1_statistics.ipynb) |
| 2 | Least squares, ridge, Bayesian linear regression; LDA, Bayesian logistic regression, SVM | `notebooks/Unit2_linear_models.ipynb` | [Colab](https://colab.research.google.com/github/BALASUDHAN1807/WaferSense-AI/blob/main/ml_course/notebooks/Unit2_linear_models.ipynb) |
| 3 | PCA, K-means, Gaussian mixture (EM), hierarchical clustering | `notebooks/Unit3_mixture_models.ipynb` | [Colab](https://colab.research.google.com/github/BALASUDHAN1807/WaferSense-AI/blob/main/ml_course/notebooks/Unit3_mixture_models.ipynb) |
| 4 | Markov chain, HMM (Baum-Welch, forward-backward, Viterbi) | `notebooks/Unit4_hmm.ipynb` | [Colab](https://colab.research.google.com/github/BALASUDHAN1807/WaferSense-AI/blob/main/ml_course/notebooks/Unit4_hmm.ipynb) |
| 5 | CART, AdaBoost, gradient boosting, random forest, GAM, Bayesian model averaging | `notebooks/Unit5_combining_models.ipynb` | [Colab](https://colab.research.google.com/github/BALASUDHAN1807/WaferSense-AI/blob/main/ml_course/notebooks/Unit5_combining_models.ipynb) |

Data (`data/`):
- `wafersense_defects.csv` - WaferSense Defect Feature Dataset, 1,500 defects x 18 features, targets `defect_type` and `verdict`
  (rebuild: `PYTHONPATH=src python ml_course/extract_features.py` after `python run_project.py generate`)
- `wafersense_test_device_predictions.csv` - true vs predicted decision of the ONNX pipeline for the 307 test devices
- `wafersense_line_log.csv` - Unit 4 sequential dataset: 24 shifts x 600 devices, one every 2 s

Scripts `unitN_*.py` produce `results/unitN.json` and `figures/uN_*.png`; run from this folder.
