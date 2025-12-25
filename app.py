import streamlit as st
import pickle
import nltk
import re
import os
import pandas as pd

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ===============================
# KONFIGURASI NLTK (WAJIB STREAMLIT)
# ===============================
nltk_data_path = os.path.join(os.getcwd(), "nltk_data")
nltk.data.path.append(nltk_data_path)

nltk.download("punkt", download_dir=nltk_data_path)
nltk.download("punkt_tab", download_dir=nltk_data_path)
nltk.download("stopwords", download_dir=nltk_data_path)

# ===============================
# LOAD MODEL
# ===============================
lda_model = pickle.load(open("lda_model.pkl", "rb"))
dictionary = pickle.load(open("dictionary.pkl", "rb"))

# ===============================
# PREPROCESSING BAHASA INDONESIA
# ===============================
stop_words = set(stopwords.words("indonesian"))
stemmer = StemmerFactory().create_stemmer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [
        stemmer.stem(w)
        for w in tokens
        if w not in stop_words and len(w) > 2
    ]
    return tokens

# ===============================
# INFO TOPIK (INTERPRETASI)
# ===============================
topic_info = {
    0: {
        "nama": "Kualitas Pengajaran",
        "keterangan": "Berkaitan dengan metode mengajar guru, kejelasan penyampaian materi, dan proses pembelajaran."
    },
    1: {
        "nama": "Sistem Evaluasi",
        "keterangan": "Membahas sistem ujian, penilaian, dan evaluasi hasil belajar siswa."
    },
    2: {
        "nama": "Kegiatan Ekstrakurikuler",
        "keterangan": "Terkait kegiatan non-akademik dan pengembangan minat serta bakat siswa."
    },
    3: {
        "nama": "Fasilitas Sekolah",
        "keterangan": "Mencakup fasilitas belajar seperti laboratorium, perpustakaan, dan sarana pendukung."
    },
    4: {
        "nama": "Administrasi Sekolah",
        "keterangan": "Berkaitan dengan pelayanan administrasi dan lingkungan sekolah."
    }
}

# ===============================
# TAMPILAN STREAMLIT
# ===============================
st.title("📊 Analisis Topic Modelling Feedback Siswa")
st.write(
    "Aplikasi ini menggunakan **Latent Dirichlet Allocation (LDA)** "
    "untuk mengelompokkan feedback siswa ke dalam 5 topik utama."
)

input_text = st.text_area(
    "Masukkan feedback siswa (Bahasa Indonesia):",
    height=150
)

if st.button("🔍 Analisis Topik"):
    if input_text.strip() == "":
        st.warning("Silakan masukkan teks feedback terlebih dahulu.")
    else:
        tokens = preprocess(input_text)
        bow = dictionary.doc2bow(tokens)
        topics = lda_model.get_document_topics(bow)

        hasil = []
        for topic, prob in topics:
            hasil.append({
                "Topik": f"Topik {topic + 1}",
                "Nama Topik": topic_info[topic]["nama"],
                "Probabilitas (%)": round(prob * 100, 2),
                "Keterangan Singkat": topic_info[topic]["keterangan"]
            })

        df_hasil = pd.DataFrame(hasil)
        df_hasil = df_hasil.sort_values(
            by="Probabilitas (%)", ascending=False
        )

        st.subheader("📌 Hasil Analisis Topik")
        st.dataframe(df_hasil, use_container_width=True)

        top_dominan = df_hasil.iloc[0]
        st.success(
            f"Topik dominan adalah **{top_dominan['Nama Topik']}** "
            f"dengan probabilitas **{top_dominan['Probabilitas (%)']}%**."
        )
