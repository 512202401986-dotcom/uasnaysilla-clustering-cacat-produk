import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

st.set_page_config(page_title="Analisis Clustering Cacat Produk - Injection Molding", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/dataset_hasil_clustering.csv")

@st.cache_resource
def load_model():
    return joblib.load("app/model_cluster.pkl")

df = load_data()
bundle = load_model()
fitur = bundle["features"]

st.title("🏭 Analisis Clustering Cacat Produk — Proses Injection Molding Plastik")
st.markdown("""
Aplikasi ini menampilkan hasil **clustering (KMeans)** terhadap data proses produksi
*injection molding* untuk mengelompokkan kondisi produksi berdasarkan parameter proses
(suhu leleh, tekanan injeksi, waktu siklus, ketebalan produk, kadar kelembaban material,
dan jumlah cacat produk).
""")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset", "🔍 EDA", "🧩 Hasil Clustering", "💡 Interpretasi Bisnis"])

with tab1:
    st.subheader("Dataset Cacat Produk")
    st.write(f"Jumlah observasi: **{len(df)}** | Jumlah fitur: **{len(fitur)}**")
    st.dataframe(df.drop(columns=["pca1","pca2"]), use_container_width=True)
    st.download_button("Download dataset (CSV)", df.to_csv(index=False), "dataset_cacat_produk.csv")

with tab2:
    st.subheader("Exploratory Data Analysis")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        df[fitur].hist(ax=ax, figsize=(8,6))
        plt.tight_layout()
        st.pyplot(fig)
    with col2:
        st.write("Statistik Deskriptif")
        st.dataframe(df[fitur].describe().round(2))

    st.write("Korelasi antar fitur")
    fig2, ax2 = plt.subplots(figsize=(6,5))
    im = ax2.imshow(df[fitur].corr(), cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(fitur))); ax2.set_xticklabels(fitur, rotation=90)
    ax2.set_yticks(range(len(fitur))); ax2.set_yticklabels(fitur)
    fig2.colorbar(im)
    st.pyplot(fig2)

with tab3:
    st.subheader("Hasil Clustering (KMeans)")
    k = df["cluster"].nunique()
    st.write(f"Jumlah cluster optimal (silhouette score): **{k}**")

    fig3, ax3 = plt.subplots(figsize=(7,6))
    for c in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == c]
        ax3.scatter(sub["pca1"], sub["pca2"], label=f"Cluster {c}", alpha=0.65)
    ax3.set_xlabel("PC1"); ax3.set_ylabel("PC2")
    ax3.set_title("Visualisasi Cluster (PCA 2D)")
    ax3.legend()
    st.pyplot(fig3)

    st.write("Rata-rata parameter proses tiap cluster")
    st.dataframe(df.groupby("cluster")[fitur].mean().round(2))

    st.write("Distribusi cluster")
    st.bar_chart(df["cluster"].value_counts().sort_index())

with tab4:
    st.subheader("Interpretasi Hasil & Insight Bisnis")
    summary = df.groupby("cluster")[fitur].mean().round(2)
    for c in sorted(df["cluster"].unique()):
        row = summary.loc[c]
        st.markdown(f"**Cluster {c}** — jumlah cacat rata-rata: `{row['jumlah_cacat_per_1000unit']:.1f}` per 1000 unit")
        if row["jumlah_cacat_per_1000unit"] < 10:
            st.success(f"Cluster {c}: kondisi proses **stabil/normal**, suhu & tekanan berada pada rentang standar. Tingkat cacat rendah — pertahankan parameter ini sebagai acuan (baseline) produksi.")
        elif row["suhu_leleh_C"] > 235:
            st.warning(f"Cluster {c}: terindikasi **overheating** (suhu leleh rata-rata {row['suhu_leleh_C']:.1f}°C). Rekomendasi: turunkan suhu barrel & cek sistem pendingin (cooling system).")
        elif row["tekanan_injeksi_bar"] < 750:
            st.warning(f"Cluster {c}: terindikasi **tekanan injeksi kurang** ({row['tekanan_injeksi_bar']:.0f} bar). Rekomendasi: naikkan tekanan injeksi bertahap & cek kebocoran pada nozzle/mold.")
        elif row["kadar_kelembaban_material_%"] > 0.5:
            st.warning(f"Cluster {c}: terindikasi **material terlalu lembab** ({row['kadar_kelembaban_material_%']:.2f}%). Rekomendasi: lakukan pengeringan (drying) material sebelum proses injeksi, minimal sesuai spesifikasi resin.")
        else:
            st.info(f"Cluster {c}: kondisi campuran, perlu investigasi lebih lanjut pada parameter proses.")

    st.markdown("---")
    st.markdown("""
    **Kesimpulan bisnis:** hasil clustering menunjukkan bahwa penyebab utama cacat produk
    dapat dikelompokkan menjadi beberapa akar masalah (root cause) yang berbeda —
    overheating, tekanan injeksi kurang, dan kelembaban material tinggi. Dengan memantau
    parameter proses secara real-time dan membandingkannya terhadap centroid tiap cluster,
    tim quality control dapat melakukan **deteksi dini** kondisi produksi yang berpotensi
    menghasilkan cacat, sebelum jumlah cacat produk meningkat signifikan.
    """)

st.sidebar.header("Tentang Aplikasi")
st.sidebar.info("""
Aplikasi ini dibuat untuk memenuhi tugas UAS Project Kecerdasan Buatan:
Deployment hasil clustering menggunakan Streamlit.
""")
