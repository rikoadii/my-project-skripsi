# Project Web — Prediksi DASS-21 (Streamlit)

Aplikasi Streamlit untuk prediksi tingkat **Depresi**, **Kecemasan**, dan **Stres** berdasarkan 21 item DASS-21.

## Model

Untuk setiap target digunakan **model terbaik** dari seluruh 27 kombinasi eksperimen (3 skenario x 3 rasio holdout), yaitu kombinasi dengan **F1-Macro tertinggi** pada data uji:

| Berkas | Target | Skenario | Holdout | C* | γ* | Accuracy | F1-Macro |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `models/Depression.joblib` | Depresi | SVM + SMOTE + Optuna | 80:20 | 88,9216 | 0,002657 | 88,37% | 88,59% |
| `models/Anxiety.joblib` | Kecemasan | SVM + SMOTE + Optuna | 80:20 | 128,7961 | 0,001586 | 81,40% | 72,75% |
| `models/Stress.joblib` | Stres | SVM + SMOTE + Optuna | 70:30 | 396,5823 | 0,003768 | 83,08% | 79,45% |

Sumber:
- Model: `hasil eksperimen/DASS21_SVM_RBF_SHAP_Outputs/models/optuna_<Target>_<holdout>_rbf_svm.joblib`
- Rekapitulasi 27 kombinasi: `hasil eksperimen/DASS21_SVM_RBF_SHAP_Outputs/seluruh_hasil_evaluasi/rekapitulasi_seluruh_27_kombinasi.csv`

## Setup

```powershell
cd E:\skripsi\project-web
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Catatan

Hasil prediksi bersifat **skrining awal** dan tidak menggantikan asesmen klinis profesional.