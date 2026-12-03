import streamlit as st
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB

# Konfigurasi halaman Streamlit
st.set_page_config(page_title="Prediksi Kehadiran Mahasiswa - Naive Bayes", layout="wide")

st.title("🎓 Aplikasi Klasifikasi Naive Bayes")
st.write("Studi Kasus Praktikum: Prediksi Status Kehadiran Mahasiswa (Tepat Waktu vs Telat)")

# 1. Membuat DataFrame sesuai studi kasus praktikum (12 mahasiswa)
data = {
    'Cuaca': ['Cerah', 'Hujan', 'Cerah', 'Hujan', 'Hujan', 'Cerah',
              'Hujan', 'Cerah', 'Hujan', 'Cerah', 'Cerah', 'Hujan'],
    'Jarak': ['Dekat', 'Dekat', 'Jauh', 'Jauh', 'Dekat', 'Dekat',
              'Jauh', 'Jauh', 'Dekat', 'Dekat', 'Jauh', 'Jauh'],
    'Bangun': ['Pagi', 'Pagi', 'Pagi', 'Siang', 'Siang', 'Pagi',
               'Pagi', 'Siang', 'Pagi', 'Siang', 'Pagi', 'Siang'],
    'Transport': ['Jalan Kaki', 'Motor', 'Motor', 'Angkot', 'Motor', 'Motor',
                  'Angkot', 'Motor', 'Angkot', 'Jalan Kaki', 'Angkot', 'Jalan Kaki'],
    'Status': ['Tepat Waktu', 'Tepat Waktu', 'Tepat Waktu', 'Telat', 'Telat', 'Tepat Waktu',
               'Tepat Waktu', 'Telat', 'Tepat Waktu', 'Tepat Waktu', 'Telat', 'Telat']
}

df = pd.DataFrame(data)
fitur_cols = ['Cuaca', 'Jarak', 'Bangun', 'Transport']
target_col = 'Status'

# Menampilkan Dataset & Tabel Frekuensi dalam 2 kolom
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Dataset Praktikum (12 Mahasiswa)")
    st.dataframe(df, use_container_width=True)

with col2:
    st.subheader("📊 Tabel Ringkasan Frekuensi")
    ringkasan_frekuensi = []
    for fitur in fitur_cols:
        tabel = pd.crosstab(df[fitur], df[target_col])
        tabel = tabel.reset_index()
        tabel.insert(0, 'Fitur', fitur)
        tabel = tabel.rename(columns={fitur: 'Kategori'})
        ringkasan_frekuensi.append(tabel)

    hasil_frekuensi = pd.concat(ringkasan_frekuensi, ignore_index=True)
    st.dataframe(hasil_frekuensi, use_container_width=True)

# 2. Preprocessing (OrdinalEncoder) & Pelatihan Model CategoricalNB
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(df[fitur_cols])
y = df[target_col]

model = CategoricalNB()
model.fit(X_encoded, y)

# 3. Form Input Prediksi Data Baru
st.divider()
st.subheader("🔮 Simulasi Prediksi Status Kehadiran")

in_col1, in_col2, in_col3, in_col4 = st.columns(4)

with in_col1:
    cuaca = st.selectbox("Cuaca", df['Cuaca'].unique())
with in_col2:
    jarak = st.selectbox("Jarak", df['Jarak'].unique())
with in_col3:
    bangun = st.selectbox("Bangun", df['Bangun'].unique())
with in_col4:
    transport = st.selectbox("Transport", df['Transport'].unique())

if st.button("Prediksi Status", type="primary"):
    input_df = pd.DataFrame([[cuaca, jarak, bangun, transport]], columns=fitur_cols)
    input_encoded = encoder.transform(input_df)
    
    prediksi = model.predict(input_encoded)[0]
    probabilitas = model.predict_proba(input_encoded)[0]
    
    if prediksi == 'Tepat Waktu':
        st.success(f"**Hasil Prediksi:** {prediksi}")
    else:
        st.error(f"**Hasil Prediksi:** {prediksi}")
        
    proba_df = pd.DataFrame({
        'Status': model.classes_,
        'Probabilitas (%)': [round(p * 100, 2) for p in probabilitas]
    })
    st.write("Detail Probabilitas:")
    st.dataframe(proba_df, use_container_width=True)
