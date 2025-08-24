import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Başlık ve açıklama
st.title("Afet Yardım Öncelik Tahmin Uygulaması")
st.write("Bu uygulama, afet durumunda yardım önceliğini tahmin etmek için bir makine öğrenimi modeli kullanır.")

# Modeli yükleme
try:
    model = joblib.load('eniyi.joblib')
except FileNotFoundError:
    st.error("Model dosyası bulunamadı. Lütfen 'eniyi.joblib' dosyasını doğru dizine koyun.")
    st.stop()

# Yardım seviyeleri açıklamaları
yardim_seviyesi_aciklama = {
    0: "Düşük: Yardım önceliği düşük. Kaynakların tahsis edilmesi acil değil.",
    1: "Orta: Yardım önceliği orta düzeyde. Kaynakların tahsisi değerlendirilmelidir.",
    2: "Yüksek: Yardım önceliği yüksek. Acil müdahale gereklidir."
}

# Kullanıcıdan giriş alımı
afet_turu = st.selectbox("Afet Türü", ['Deprem', 'Sel', 'Yangın'])
nufus = st.number_input("Nüfus", min_value=1000, max_value=50000, step=1000, value=25000)
hasar_orani = st.slider("Hasar Oranı (%)", min_value=0.0, max_value=100.0, step=1.0, value=50.0)
erisim_kolayligi = st.slider("Erişim Kolaylığı (km)", min_value=1.0, max_value=100.0, step=0.1, value=25.0)
yardim_kapasitesi = st.number_input("Yardım Kapasitesi", min_value=0.0, max_value=500.0, step=10.0, value=250.0)

# Girdileri bir veri çerçevesine dönüştürme
input_data = pd.DataFrame({
    'Afet Türü': [afet_turu],
    'Nüfus': [nufus],
    'Hasar Oranı (%)': [hasar_orani],
    'Erişim Kolaylığı (km)': [erisim_kolayligi],
    'Yardım Kapasitesi': [yardim_kapasitesi]
})

# Tahmin yapma
if st.button("Tahmin Yap"):
    try:
        # Tahmin işlemi
        prediction = model.predict(input_data)[0]
        
        # Tahmin açıklamasını göster
        tahmin_aciklama = yardim_seviyesi_aciklama.get(prediction, "Bilinmeyen seviye")
        st.subheader(f"Tahmin Edilen Yardım Seviyesi: {tahmin_aciklama}")
    except Exception as e:
        st.error(f"Tahmin sırasında bir hata oluştu: {e}")

# Ek bilgi: veri setini ve model performansını görüntüleme
if st.sidebar.checkbox("Veri Setini Göster"):
    st.sidebar.write("Örnek veri seti:")
    data = pd.read_csv('veri.csv')
    st.sidebar.dataframe(data.head())

if st.sidebar.checkbox("Model Performansı"):
    st.sidebar.write("Model, eğitim sırasında en iyi doğruluk performansına sahip olarak seçildi.")
