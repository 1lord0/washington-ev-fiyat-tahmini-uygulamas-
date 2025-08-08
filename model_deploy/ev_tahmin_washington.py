import streamlit as st
import joblib
import numpy as np
import os

model_paths = {
    "Shoreline": "model_deploy/shoreline_model.pkl",
    "Seattle": "model_deploy/seattle_model.pkl",
    "Renton": "model_deploy/renton_model.pkl",
    "Woodinville": "model_deploy/woodinville_model.pkl",
    "Federal Way": "model_deploy/federal_way_model.pkl",
    "Kirkland": "model_deploy/kirkland_model.pkl",
    "Issaquah": 'model_deploy/issaquah_model.pkl',
    "Redmond": 'model_deploy/redmond_model.pkl'
}

# Dil seçimi
language = st.sidebar.selectbox("Dil / Language", ["Türkçe", "English"])

# Metinler - Türkçe ve İngilizce olarak tanımlandı
texts = {
    "title": {
        "Türkçe": "🏠 Ev Fiyat Tahmin Uygulaması",
        "English": "🏠 House Price Prediction App"
    },
    "select_city": {
        "Türkçe": "Şehir Seçiniz",
        "English": "Select City"
    },
    "description": {
        "Türkçe": "Elastic Net modeli kullanarak ev fiyatlarını tahmin edin.",
        "English": "Predict house prices using Elastic Net model."
    },
    "input_header": {
        "Türkçe": "Ev Özelliklerini Girin",
        "English": "Enter House Features"
    },
    "bedrooms": {
        "Türkçe": "Yatak Odası Sayısı",
        "English": "Number of Bedrooms"
    },
    "bathrooms": {
        "Türkçe": "Banyo Sayısı",
        "English": "Number of Bathrooms"
    },
    "sqft_living": {
        "Türkçe": "Yaşam Alanı (sqft)",
        "English": "Living Area (sqft)"
    },
    "sqft_lot": {
        "Türkçe": "Arsa Alanı (sqft)",
        "English": "Lot Area (sqft)"
    },
    "floors": {
        "Türkçe": "Kat Sayısı",
        "English": "Number of Floors"
    },
    "waterfront": {
        "Türkçe": "Su Kenarı mı?",
        "English": "Waterfront?"
    },
    "yes": {
        "Türkçe": "Evet",
        "English": "Yes"
    },
    "no": {
        "Türkçe": "Hayır",
        "English": "No"
    },
    "view": {
        "Türkçe": "Manzara Puanı",
        "English": "View Score"
    },
    "condition": {
        "Türkçe": "Ev Durumu (1-5)",
        "English": "House Condition (1-5)"
    },
    "sqft_above": {
        "Türkçe": "Üst Kat Alanı (sqft)",
        "English": "Above Ground Area (sqft)"
    },
    "sqft_basement": {
        "Türkçe": "Bodrum Alanı (sqft)",
        "English": "Basement Area (sqft)"
    },
    "renovated": {
        "Türkçe": "Ev Yenilendi mi?",
        "English": "Renovated?"
    },
    "predict_button": {
        "Türkçe": "Tahmin Yap",
        "English": "Predict"
    },
    "model_not_found": {
        "Türkçe": "{} modeli bulunamadı. Lütfen model dosyasını kontrol edin.",
        "English": "{} model not found. Please check the model files."
    },
    "prediction_result": {
        "Türkçe": "{} için tahmini ev fiyatı: {:.2f} dolar",
        "English": "Predicted house price for {}: ${:.2f}"
    }
}

st.title(texts["title"][language])
sehir = st.sidebar.selectbox(texts["select_city"][language], list(model_paths.keys()))

st.write(texts["description"][language])

st.sidebar.header(texts["input_header"][language])
bedrooms = st.sidebar.number_input(texts["bedrooms"][language], min_value=0, max_value=10, value=3, step=1)
bathrooms = st.sidebar.number_input(texts["bathrooms"][language], min_value=0.0, max_value=10.0, value=2.0, step=0.5)
sqft_living = st.sidebar.number_input(texts["sqft_living"][language], min_value=100, max_value=10000, value=2000)
sqft_lot = st.sidebar.number_input(texts["sqft_lot"][language], min_value=500, max_value=50000, value=5000)
floors = st.sidebar.number_input(texts["floors"][language], min_value=1, max_value=5, value=1)
waterfront = st.sidebar.selectbox(texts["waterfront"][language], options=[texts["no"][language], texts["yes"][language]])
waterfront = 1 if waterfront == texts["yes"][language] else 0

view = st.sidebar.number_input(texts["view"][language], min_value=0, max_value=5, value=0, step=1)
condition = st.sidebar.number_input(texts["condition"][language], min_value=1, max_value=5, value=3, step=1)
sqft_above = st.sidebar.number_input(texts["sqft_above"][language], min_value=100, max_value=10000, value=1500)
sqft_basement = st.sidebar.number_input(texts["sqft_basement"][language], min_value=0, max_value=5000, value=500)
ev_yenilendi_mi = st.sidebar.selectbox(texts["renovated"][language], options=[texts["no"][language], texts["yes"][language]])
ev_yenilendi_mi = 1 if ev_yenilendi_mi == texts["yes"][language] else 0
ev_yili = st.sidebar.number_input("Ev Yapım Yılı" if language == "Türkçe" else "Year Built", min_value=1800, max_value=2025, value=2000, step=1)

if st.sidebar.button(texts["predict_button"][language]):
    model_path = model_paths[sehir]
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        input_data = np.array([[bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront, view, condition, sqft_above, sqft_basement, ev_yenilendi_mi, ev_yili]])
        tahmin = model.predict(input_data)
        st.success(texts["prediction_result"][language].format(sehir, tahmin[0]))
    else:
        st.error(texts["model_not_found"][language].format(sehir))
