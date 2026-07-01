<div align="center">

<h1>🧠 BreastNet-DNN</h1>
<h3>Breast Cancer Classification using Deep Learning</h3>

<p>
  A fully connected Deep Neural Network built with TensorFlow/Keras that classifies breast tumors as <b>Benign</b> or <b>Malignant</b> from the Breast Cancer Wisconsin (Diagnostic) Dataset — regularized, early-stopped, and evaluated end to end.
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

<p>
  <a href="#-overview">Overview</a> •
  <a href="#-features">Features</a> •
  <a href="#-tech-stack">Tech Stack</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-model-architecture">Architecture</a> •
  <a href="#-results">Results</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-future-improvements">Roadmap</a> •
  <a href="#-contributors">Contributors</a>
</p>

</div>

---

## 📌 Overview

**BreastNet-DNN** trains a fully connected Deep Neural Network to classify breast tumors as benign or malignant, using 30 numerical features derived from digitized images of fine needle aspirate (FNA) breast masses (Breast Cancer Wisconsin Diagnostic Dataset).

The workflow covers exploratory data analysis, feature scaling, a stratified train/validation/test split, a regularized DNN architecture (L2, Batch Normalization, Dropout), training with early stopping and checkpointing, full evaluation with ROC/AUC, and model persistence for reuse without retraining.

**Result:** The trained DNN reached **98.25% test accuracy**, **100% precision**, and a **0.995 ROC AUC** — misclassifying only 2 of 114 test samples.

---

## ✨ Features

- 📊 **Exploratory Data Analysis** — diagnosis distribution plot and full feature correlation heatmap
- 🧹 **Clean preprocessing** — drops non-predictive columns (`id`, empty `Unnamed: 32`), encodes diagnosis labels (M → 1, B → 0)
- ✂️ **Proper data splitting** — 60% train / 20% validation / 20% test, stratified to preserve class balance
- ⚖️ **Feature scaling** — `StandardScaler` fit on training data, applied to validation/test
- 🧠 **Regularized DNN architecture** — L2 weight regularization, Batch Normalization, and Dropout across three hidden layers
- ⏱️ **Smart training** — `EarlyStopping` (patience=15, restores best weights) and `ModelCheckpoint` to persist the best-performing model
- 📈 **Full evaluation suite** — classification report, confusion matrix, ROC curve with AUC, and a performance-metric bar chart
- 🔍 **Sample-level inspection** — actual vs. predicted labels with output probabilities for random test samples
- 💾 **Model persistence** — trained model saved and reloaded to verify prediction consistency

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.8+ |
| Deep Learning | TensorFlow / Keras |
| Data Handling | `pandas`, `NumPy` |
| Preprocessing & Metrics | `scikit-learn` (`StandardScaler`, `train_test_split`, classification metrics, ROC/AUC) |
| Visualization | `matplotlib`, `seaborn` |
| Environment | Jupyter Notebook |

---

## ⚙️ Installation

**1. Clone the repository**

```bash
git clone https://github.com/ahmedayman2825/breast-cancer-classification-deep-learning.git
cd breast-cancer-classification-deep-learning
```

**2. Create a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

**3. Install dependencies**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow notebook
```

---

## 🚀 Usage

Launch the notebook:

```bash
jupyter notebook Breast_Cancer_DNN.ipynb
```

Then run all cells top to bottom. The notebook will:

1. Load `breast_cancer.csv` (Breast Cancer Wisconsin Diagnostic dataset)
2. Explore the data — class balance and feature correlations
3. Preprocess features and perform a stratified train/validation/test split
4. Scale features with `StandardScaler`
5. Build and compile the DNN (Adam optimizer, binary cross-entropy loss)
6. Train with early stopping and checkpointing, then plot the loss/accuracy curves
7. Evaluate on the test set — classification report, confusion matrix, ROC curve
8. Save the trained model and reload it to verify identical predictions

---

## 🧠 Model Architecture

```
Input (30 features)
   │
   ├─ Dense(64, relu, L2=0.001) → BatchNorm → Dropout(0.30)
   ├─ Dense(32, relu, L2=0.001) → BatchNorm → Dropout(0.20)
   ├─ Dense(16, relu, L2=0.001)
   └─ Dense(1, sigmoid)
```

| Setting | Value |
|---|---|
| Optimizer | Adam (lr = 0.001) |
| Loss | Binary Crossentropy |
| Batch size | 16 |
| Max epochs | 200 (early-stopped) |
| Callbacks | `EarlyStopping` (patience=15, restore best weights), `ModelCheckpoint` |
| Total parameters | 4,993 (4,801 trainable) |

---

## 📊 Results

Evaluated on the held-out test set (114 samples):

| Metric | Score |
|---|---|
| Accuracy | 0.9825 |
| Precision | 1.0000 |
| Recall | 0.9524 |
| F1 Score | 0.9756 |
| ROC AUC | 0.9950 |

The reloaded, persisted model reproduces the exact same test accuracy, confirming successful save/load consistency.

---

## 📁 Project Structure

```
breast-cancer-classification-deep-learning/
│
├── Breast_Cancer_DNN.ipynb          # Main notebook — EDA, preprocessing, training, evaluation
├── breast_cancer.csv                 # Breast Cancer Wisconsin (Diagnostic) dataset
├── breast_cancer_dnn.keras           # Checkpointed model (best val_loss during training)
├── breast_cancer_best_model.keras    # Final saved model after training
├── .gitignore
└── README.md
```

---

## 🔭 Future Improvements

- [ ] Add k-fold cross-validation to verify performance stability across splits
- [ ] Compare against classical ML baselines (Logistic Regression, SVM, KNN) on the same split
- [ ] Try Keras Tuner / Optuna for automated hyperparameter search (layer sizes, dropout, learning rate)
- [ ] Add SHAP or permutation feature importance to interpret which features drive predictions
- [ ] Wrap the trained model in a lightweight inference script or Flask/FastAPI endpoint
- [ ] Log experiments with TensorBoard or MLflow for run comparison

---

## 👤 Contributors

**Ahmed Ayman**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/eng-ahmed-ayman/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/ahmedayman2825)

---

<div align="center">
  <sub>Built with ❤️ by Ahmed Ayman · Alexandria University, Computer Science</sub>
</div>
