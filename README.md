# Graded Assignment I: K-Nearest Neighbors (K-NN) — Machine Learning I

*[Ler em Português](README.pt-br.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aj1no/ML_Atividade_Avaliativa_01_KNN/blob/main/Atividade_Pratica_KNN.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.13%2B-388e3c?style=flat-square)](https://seaborn.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

This repository contains the complete solution for **Graded Assignment I** of the **Machine Learning I** course, focused on an in-depth empirical and conceptual investigation of the **K-Nearest Neighbors (K-NN)** classification algorithm.

---

## Academic Information

* **Program:** Data Science
* **Course:** Machine Learning I
* **Professor:** Prof. Me. Mateus Guilherme Fuini
* **Team Members:**
  * Caio Roberto Farias Saraiva
  * Rodolfo Vinicius Cima Takemoto

---

## Central Research Question

> *"Which K-NN configuration exhibits the best generalization capability on the provided dataset, and what evidence supports that decision?"*

---

## Notebook Structure and Experimental Roadmap

The notebook [`Atividade_Pratica_KNN.ipynb`](Atividade_Pratica_KNN.ipynb) implements a rigorous experimental pipeline structured across the following stages:

1. **Initial Dataset Exploration (EDA):**
   - Loading 752 observations, 12 continuous predictors, and a binary target (`tipo_X`: 59.04%, `tipo_Y`: 40.96%).
   - Confirming zero missing values and identifying features with widely disparate scales and standard deviations.
2. **Stratified Train/Test Split:**
   - 75% train (564 samples) and 25% test (188 samples) split with `stratify=y` and `random_state=42`.
   - Strict isolation to prevent *Data Leakage*.
3. **Baseline Model:**
   - Default K-NN ($k=5$, Euclidean distance, uniform weights) without feature scaling.
   - Test performance: **Accuracy: 60.11%** | **Macro F1: 54.64%** (severely degraded by high-variance features).
4. **Scaler Comparison (`MinMaxScaler` vs. `StandardScaler`):**
   - Direct comparison against raw data.
   - Major jump with Z-score standardization: **Accuracy: 88.30% (+28.19 p.p.)** and **Macro F1: 87.85% (+33.21 p.p.)**.
5. **Hyperparameter $k$ Sweep & Complexity Curve:**
   - Sweeping $k \in \{1, 3, 5, 7, 9, 11, 15, 21, 31\}$.
   - Bias–Variance trade-off diagnosis:
     - $k=1$: Severe overfitting (Train F1 = 100%, Test F1 = 86.75%, Gap = 13.25%).
     - $k=5$: Optimal generalization sweet spot (Test F1 = 87.85%, Gap = 4.38%).
     - $k \ge 15$: Onset of underfitting with overly smoothed boundaries.
6. **Distance Metric (Euclidean vs. Manhattan):**
   - Comparison between $L_2$ norm ($p=2$) and $L_1$ norm ($p=1$).
   - Euclidean distance better matched the spherical/ellipsoidal topology of the standardized clusters.
7. **Neighbor Weighting (`uniform` vs. `distance`):**
   - Noise robustness analysis. Uniform voting (`uniform`) proved more stable and less prone to overfitting than inverse-distance weighting (`distance`).
8. **Dimensionality Effect & Synthetic Noise Injection:**
   - Adding 10 synthetic uniform noise features $\mathcal{U}(0, 1)$ to simulate the Curse of Dimensionality.
   - Observed degradation: macro F1 dropped from **87.85% to 79.93% (−7.92 p.p.)**, confirming that geometric proximity degrades in sparse high-dimensional spaces.
9. **Final Configuration & Conclusive Evaluation:**
   - Detailed validation of the optimal model via Confusion Matrix and `classification_report`.
10. **Required Conceptual Discussion (Final Question):**
    - In-depth comparison of a nearly perfect training model (high overfit / high variance) vs. a minimal-gap model (strong generalization / low variance).

---

## Comprehensive Results Comparison Table

| Section / Experiment | Configuration Evaluated | Train Acc | Test Acc | Train F1 | Test F1 | Train–Test Gap | Diagnosis / Conclusion |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **3. Baseline** | $k=5$, Unscaled | 0.7429 | 0.6011 | 0.7188 | 0.5464 | 0.1724 | Skewed by high-variance features |
| **4. Scaler** | $k=5$, MinMaxScaler | 0.9220 | 0.8670 | 0.9184 | 0.8624 | 0.0560 | Major separability gain |
| **4. Scaler** | **$k=5$, StandardScaler** | **0.9273** | **0.8830** | **0.9223** | **0.8785** | **0.0438** | **Best preprocessing (+33.2 p.p. F1)** |
| **5. Hyperparameter** | $k=1$ (StandardScaler) | 1.0000 | 0.8723 | 1.0000 | 0.8675 | 0.1325 | **Overfitting / High Variance** |
| **5. Hyperparameter** | $k=3$ (StandardScaler) | 0.9415 | 0.8670 | 0.9380 | 0.8624 | 0.0756 | Solid performance, slightly wider gap |
| **5. Hyperparameter** | **$k=5$ (StandardScaler)** | **0.9273** | **0.8830** | **0.9223** | **0.8785** | **0.0438** | **Optimal Generalization Point** |
| **5. Hyperparameter** | $k=7$ (StandardScaler) | 0.9167 | 0.8670 | 0.9110 | 0.8617 | 0.0493 | Smoother decision boundary |
| **5. Hyperparameter** | $k=21$ (StandardScaler) | 0.8883 | 0.8457 | 0.8804 | 0.8385 | 0.0419 | Leaning toward **Underfitting** |
| **6. Distance** | Manhattan ($p=1, k=5$) | 0.9220 | 0.8723 | 0.9168 | 0.8679 | 0.0489 | Solid performance |
| **6. Distance** | **Euclidean ($p=2, k=5$)** | **0.9273** | **0.8830** | **0.9223** | **0.8785** | **0.0438** | **Best distance metric** |
| **7. Weights** | Distance ($k=5, p=2$) | 1.0000 | 0.8777 | 1.0000 | 0.8727 | 0.1273 | Memorized training set (high gap) |
| **7. Weights** | **Uniform ($k=5, p=2$)** | **0.9273** | **0.8830** | **0.9223** | **0.8785** | **0.0438** | **More stable and robust** |
| **8. Dimensionality** | K-NN with 10 noise features | 0.8777 | 0.8085 | 0.8690 | 0.7993 | 0.0697 | **Curse of Dimensionality degradation** |
| **9. Final Model** | **StandardScaler + $k=5$ + $L_2$ + Uniform** | **0.9273** | **0.8830** | **0.9223** | **0.8785** | **0.0438** | **Final Selected Configuration** |

---

## Final Selected Configuration

* **Preprocessing:** `StandardScaler` (Z-score strictly fitted on train and applied to test);
* **Number of Neighbors ($k$):** `5`;
* **Distance Metric:** Minkowski with $p=2$ (Euclidean Distance);
* **Neighbor Weighting:** `weights='uniform'`.

### Test Set Confusion Matrix:
```text
                   Predicted: tipo_X   Predicted: tipo_Y
Actual: tipo_X            98                  13
Actual: tipo_Y             9                  68
```
- **Hit Rate `tipo_X`:** 88.29% (98 / 111)
- **Hit Rate `tipo_Y`:** 88.31% (68 / 77)

---

## Conceptual Discussion (Final Question)

**Scenario:**
> *Consider two models: the first achieves near-perfect performance on training data but suffers a noticeable drop on test data; the second performs slightly lower on training data yet maintains very similar results on test data. Which model is better suited for unseen observations?*

### Grounded Technical Answer:
The **Second Model** is unequivocally better suited for practical deployment and production.

1. **Hyperparameter $k$ and Decision Boundaries:** The first model mirrors a $k=1$ K-NN (hyper-complex, jagged boundaries wrapping around noise). The second represents a balanced $k$ (e.g., $k=5$), yielding smooth boundaries that capture the true underlying distribution.
2. **Bias–Variance Trade-off:** The first model suffers from **high variance** (unstable on new samples). The second operates at the sweet spot of the *bias–variance trade-off* with **low variance** and high stability.
3. **Overfitting vs. Generalization:** The goal of supervised learning is **statistical generalization** to unseen data, not memorizing the training set.
4. **Reliability:** A narrow train–test gap ensures predictability and lower operational risk on new records.

---

## Tools Used

In accordance with academic transparency guidelines:

* **Development Environment:** Google Colaboratory / Antigravity IDE (Python 3.14 / Jupyter Kernel).
* **Core Libraries:** `scikit-learn` (K-NN modeling, scalers, and metrics), `pandas` & `numpy` (data structures and vector operations), `matplotlib` & `seaborn` (charts and heatmaps).
* **AI Assistance (Antigravity / Gemini 3.7 Flash High):** Support with comparative plots, bias–variance statistical review, and Markdown documentation.

---

## How to Run

1. **Clone this repository:**
   ```bash
   git clone https://github.com/aj1no/ML_Atividade_Avaliativa_01_KNN.git
   cd ML_Atividade_Avaliativa_01_KNN
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   # or
   .\venv\Scripts\activate  # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install scikit-learn pandas numpy matplotlib seaborn jupyter
   ```

4. **Launch Jupyter Notebook or open in Google Colab:**
   ```bash
   jupyter notebook Atividade_Pratica_KNN.ipynb
   ```

---

## License

This project is licensed under the [MIT License](LICENSE).
