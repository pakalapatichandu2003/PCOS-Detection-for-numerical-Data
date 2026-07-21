# 📊 PCOS Clinical Risk Prediction (Tabular Neural Network)

This module provides a deep learning pipeline to predict Polycystic Ovary Syndrome (PCOS) risk using tabular clinical metrics. Built with **TensorFlow/Keras** and **scikit-learn**, it standardizes medical features, trains a binary classification neural network, evaluates model accuracy, and serializes preprocessing artifacts for inference.

---

## 📋 Features & Clinical Metrics

The model analyzes **9 core clinical features** to assess PCOS diagnosis (`Y` / `N` mapped to `1` / `0`):

* **BMI** (Body Mass Index)
* **FSH/LH Ratio** (Follicle Stimulating Hormone / Luteinizing Hormone)
* **Waist:Hip Ratio**
* **Vit D3 (ng/mL)**
* **PRG (ng/mL)** (Progesterone)
* **RBS (mg/dl)** (Random Blood Sugar)
* **Follicle No. (L)** (Left Ovary Follicle Count)
* **Follicle No. (R)** (Right Ovary Follicle Count)
* **Endometrium (mm)**

---

## 🛠️ Requirements & Dependencies

Make sure you have installed the required dependencies:

```bash
pip install pandas numpy scikit-learn tensorflow joblib

📂 Expected Data Format
project-root/
│
├── DataSets/
│   └── Book3.csv
├── Normal_DataSet.py
├── README.md
└── requirements.txt

How to Run 
python Normal_DataSet.py


📈 Output Evaluation
Test accuracy: 0.92
              precision    recall  f1-score   support

           0       0.93      0.95      0.94        60
           1       0.90      0.86      0.88        30

    accuracy                           0.92        90
   macro avg       0.91      0.90      0.91        90
weighted avg       0.92      0.92      0.92        90





