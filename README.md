# Washington House Price Prediction

Bilingual (**English / Turkish**) Streamlit web application that predicts house prices across **8 Washington cities** using pretrained **Elastic Net** regression models (`scikit-learn`).

## Supported Cities

- Seattle
- Redmond
- Kirkland
- Issaquah
- Renton
- Shoreline
- Woodinville
- Federal Way

## Run Locally

```bash
pip install -r requirements.txt joblib numpy
streamlit run model_deploy/ev_tahmin_washington.py
```

## Project Structure

```text
├── model_deploy/
│   ├── ev_tahmin_washington.py   # Streamlit bilingual inference UI
│   ├── yenidata1.csv             # Dataset used for modeling
│   └── *_model.pkl               # Pretrained per-city Elastic Net models
└── requirements.txt
```
