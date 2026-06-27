# 🏛️ Jakarta Beres - Smart Governance Decision Support System

**Jakarta Beres** merupakan dashboard analitik spasial berbasis Data Mining dan Artificial Intelligence yang dirancang untuk membantu Pemerintah Provinsi DKI Jakarta dalam memahami pola kepadatan penduduk, distribusi demografi, serta menentukan prioritas kebijakan publik berdasarkan hasil klasterisasi wilayah.

Aplikasi ini mengintegrasikan **K-Means Clustering**, **Spatial Analytics**, dan **Large Language Model (LLM)** untuk menghasilkan insight data, visualisasi interaktif, simulasi prediksi klaster, serta rekomendasi kebijakan otomatis dalam bentuk **AI Policy Brief**.

---

# 🚀 Fitur Utama

## 📍 Filter Spasial Bertingkat

Melakukan eksplorasi data berdasarkan hierarki wilayah administratif DKI Jakarta:

- Kota/Kabupaten
- Kecamatan
- Kelurahan

Filter dapat dikombinasikan dengan rentang kepadatan penduduk untuk menghasilkan analisis yang lebih spesifik.

---

## 🗺️ Interactive Cluster Mapping

Menampilkan persebaran kelurahan menggunakan peta interaktif berbasis Plotly Mapbox dengan:

- Visualisasi titik lokasi setiap kelurahan
- Ukuran bubble berdasarkan tingkat kepadatan penduduk
- Pewarnaan berdasarkan hasil klaster K-Means
- Informasi demografi pada setiap titik wilayah

---

## 📊 Cluster Composition Analytics

Menyajikan distribusi komposisi klaster dalam bentuk Donut Chart sehingga pengguna dapat memahami karakteristik dominan wilayah yang dipilih.

---

## 🤖 AI Policy Brief Generator

Menghasilkan rekomendasi kebijakan publik secara otomatis menggunakan model:

**Llama 3.3 70B Versatile**

yang diakses melalui **Groq API**.

Analisis yang dihasilkan mencakup:

- Analisis kondisi demografi spasial
- Rekomendasi taktis jangka pendek
- Outlook pembangunan 5–10 tahun
- Prioritas sektor strategis

---

## 🚦 Dynamic Urgency Matrix

Sistem secara otomatis menghitung tingkat urgensi pembangunan berdasarkan:

- Rasio wilayah berkepadatan tinggi
- Rasio wilayah berpopulasi sangat tinggi
- Rata-rata kepadatan penduduk
- Karakteristik wilayah kepulauan

Output ditampilkan dalam empat sektor utama:

- Tata Kelola Pemerintahan
- Pendidikan
- Transportasi
- Fasilitas Publik

Status urgensi:

- LOW
- MEDIUM
- CRITICAL

---

## 🔮 Cluster Prediction Simulator

Fitur simulasi untuk memprediksi klaster wilayah baru menggunakan model machine learning yang telah dilatih.

Parameter input:

- Latitude
- Longitude
- Total Penduduk
- Kepadatan Penduduk
- Rasio Jenis Kelamin

Output:

- Nomor Cluster
- Karakteristik Cluster

---

# 📊 Kategori Cluster

Model K-Means menghasilkan 8 kelompok karakteristik wilayah:

| Cluster | Karakteristik |
|----------|-------------|
| Cluster 0 | Populasi kecil (indikasi kepulauan) |
| Cluster 1 | Populasi tinggi, kepadatan menengah |
| Cluster 2 | Populasi menengah, kepadatan rendah |
| Cluster 3 | Kepadatan tinggi |
| Cluster 4 | Populasi menengah, kepadatan menengah |
| Cluster 5 | Populasi sangat tinggi |
| Cluster 6 | Kepadatan ekstrem (prioritas intervensi) |
| Cluster 7 | Populasi tinggi, kepadatan menengah-tinggi |

---

# 📁 Struktur Direktori Proyek

```text
PROJECT-DM206/

├── .streamlit/
│   └── secrets.toml
│
├── data/
│   ├── processed/
│   │   └── dataset_final_clustered.xlsx
│   │
│   └── raw/
│       └── datasetDM.xlsx
│
├── models/
│   ├── kmeans_jakarta_model.pkl
│   └── scaler_jakarta.pkl
│
├── src/
│   └── utils.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

# 📂 Dataset

Sumber data berasal dari:

**Portal Open Data Pemerintah Provinsi DKI Jakarta**

Dataset mencakup data demografi dan kepadatan penduduk tingkat kelurahan yang telah melalui proses:

- Data Cleaning
- Feature Engineering
- Standardisasi Data
- Clustering K-Means

Atribut utama yang digunakan:

- Wilayah
- Kecamatan
- Kelurahan
- Latitude
- Longitude
- Jumlah Penduduk Total
- Kepadatan Penduduk
- Rasio Jenis Kelamin

---

# 🤖 Metode Machine Learning

## Algoritma

K-Means Clustering (Unsupervised Learning)

## Fitur Training

- Latitude
- Longitude
- Jumlah Penduduk Total
- Kepadatan Penduduk
- Rasio Jenis Kelamin

## Artefak Model

```text
models/
├── kmeans_jakarta_model.pkl
└── scaler_jakarta.pkl
```

Model digunakan untuk:

1. Analisis segmentasi wilayah
2. Simulasi prediksi klaster baru

---

# 🛠️ Instalasi

## 1. Clone Repository

```bash
git clone <repository-url>
cd PROJECT-DM206
```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## 3. Konfigurasi Groq API

Buat file:

```text
.streamlit/secrets.toml
```

Isi dengan:

```toml
GROQ_API_KEY = "gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

---

# ▶️ Menjalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan berjalan pada:

```text
http://localhost:8501
```

---

# 🧠 Modul AI Policy Brief

Fitur AI Policy Brief memanfaatkan:

- Groq API
- Llama 3.3 70B Versatile

AI akan menghasilkan laporan kebijakan otomatis berdasarkan:

- Wilayah yang dipilih
- Distribusi cluster
- Rata-rata populasi
- Tingkat kepadatan
- Karakteristik spasial wilayah

Output dapat diunduh dalam format:

```text
.txt
```

---

# 📈 Analisis Urgensi Pembangunan

Sistem menghitung prioritas pembangunan secara heuristik berdasarkan:

### Faktor Penilaian

- Proporsi Cluster 3 (Kepadatan Tinggi)
- Proporsi Cluster 6 (Kepadatan Ekstrem)
- Proporsi Cluster 5 (Populasi Sangat Tinggi)
- Rata-rata Kepadatan Penduduk
- Kondisi Wilayah Kepulauan

### Sektor yang Dievaluasi

- Tata Kelola Pemerintahan
- Pendidikan
- Transportasi
- Fasilitas Publik

---

# 🛠️ Teknologi yang Digunakan

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-Learn
- Joblib
- OpenPyXL
- Groq API
- Llama 3.3 70B Versatile

---

# 🎯 Tujuan Proyek

Jakarta Beres dikembangkan sebagai implementasi Data Mining untuk membantu:

- Analisis spasial wilayah DKI Jakarta
- Segmentasi karakteristik demografi
- Pendukung pengambilan keputusan berbasis data
- Penyusunan rekomendasi kebijakan publik berbantuan AI
- Prioritisasi pembangunan daerah secara lebih objektif

---

# 👨‍💻 Tim Pengembang

Project Data Mining 206 (2026)

Program Studi Teknik Informatika

Sekolah Tinggi Teknologi Terpadu Nurul Fikri

---

# 📄 Lisensi

Proyek ini dikembangkan untuk keperluan akademik dan penelitian pada mata kuliah Data Mining.

Aplikasi dapat digunakan sebagai media pembelajaran terkait:

- Data Mining
- Machine Learning
- Spatial Analytics
- Geographic Information System (GIS)
- Artificial Intelligence for Public Policy