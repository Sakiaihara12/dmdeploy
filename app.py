import os
import joblib
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from src.utils import clean_ai_markdown, calculate_dynamic_urgency

st.set_page_config(
    page_title="Jakarta Beres | Smart Governance Center",
    page_icon="https://cdn-icons-png.flaticon.com/512/10475/10475171.png",
    layout="wide",
)

st.markdown(
    """
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: #F8FAFC;
    }
    .stApp { background-color: #F8FAFC; }
    [data-testid="stSidebar"] {
        background-color: #0F172A !important;
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] h5, [data-testid="stSidebar"] h6,
    [data-testid="stSidebar"] label {
        color: #E2E8F0 !important;
    }
    .bs-card {
        background: #ffffff;
        border: none;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 10px rgba(2, 6, 23, 0.06);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .bs-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(2, 6, 23, 0.10);
    }
    .bs-card-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748B;
        margin-bottom: 0.4rem;
    }
    .bs-card-value {
        font-size: 1.9rem;
        font-weight: 800;
        color: #0F172A;
    }
    .badge-soft {
        background: #E0F2FE;
        color: #0369A1;
        padding: 6px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.80rem;
    }
    hr.soft { opacity: 0.1; }
    .policy-box {
        background: #ffffff;
        border-left: 5px solid #0284C7;
        border-radius: 12px;
        padding: 2rem;
        box-shadow: 0 4px 10px rgba(2,6,23,0.06);
        color: #1E293B;
    }
    .policy-box h3, .policy-box h4 {
        color: #0F172A;
        font-weight: 700;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
    }
    .policy-box h3:first-child { margin-top: 0; }
    .policy-box ul { padding-left: 1.25rem; }
    .policy-box li { margin-bottom: 0.4rem; line-height: 1.65; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data", "processed", "dataset_final_clustered.xlsx")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler_jakarta.pkl")
MODEL_PATH  = os.path.join(BASE_DIR, "models", "kmeans_jakarta_model.pkl")

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    required_cols = [
        "wilayah", "kecamatan", "kelurahan",
        "Latitude", "Longitude",
        "jumlah_penduduk_total", "jumlah_kepadatan",
        "rasio_jenis_kelamin", "cluster",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom dataset kurang: {missing}")
    df["latitude"]  = df["Latitude"]
    df["longitude"] = df["Longitude"]
    df["Peta_Lokasi"] = df.apply(
        lambda r: f"https://www.google.com/maps/search/?api=1&query={r['latitude']},{r['longitude']}",
        axis=1,
    )
    return df

try:
    df = load_data(DATA_PATH)
except FileNotFoundError:
    st.error("File dataset_final_clustered.xlsx tidak ditemukan. Pastikan notebook 02 sudah dijalankan.")
    st.stop()
except Exception as e:
    st.error(f"Gagal load data: {e}")
    st.stop()

cluster_labels = {
    0: "Cluster 0 – Populasi kecil (indikasi kepulauan)",
    1: "Cluster 1 – Populasi tinggi, kepadatan menengah",
    2: "Cluster 2 – Populasi menengah, kepadatan rendah",
    3: "Cluster 3 – Kepadatan tinggi",
    4: "Cluster 4 – Populasi menengah, kepadatan menengah",
    5: "Cluster 5 – Populasi sangat tinggi",
    6: "Cluster 6 – Kepadatan ekstrem (prioritas intervensi)",
    7: "Cluster 7 – Populasi tinggi, kepadatan menengah-tinggi",
}

# Warna semantik: konsisten antara peta dan donut chart
cluster_colors = {
    "Cluster 0 – Populasi kecil (indikasi kepulauan)":          "#94A3B8",  # abu — wilayah unik/kepulauan
    "Cluster 1 – Populasi tinggi, kepadatan menengah":          "#60A5FA",  # biru muda — menengah
    "Cluster 2 – Populasi menengah, kepadatan rendah":          "#34D399",  # hijau — relatif aman
    "Cluster 3 – Kepadatan tinggi":                             "#F97316",  # oranye — waspada
    "Cluster 4 – Populasi menengah, kepadatan menengah":        "#A78BFA",  # ungu — netral
    "Cluster 5 – Populasi sangat tinggi":                       "#FBBF24",  # kuning — perhatian populasi
    "Cluster 6 – Kepadatan ekstrem (prioritas intervensi)":     "#EF4444",  # merah — KRITIS
    "Cluster 7 – Populasi tinggi, kepadatan menengah-tinggi":   "#3B82F6",  # biru tua — menengah-tinggi
}

df["Kategori_Klaster"] = df["cluster"].map(cluster_labels).fillna(df["cluster"].astype(str))

with st.sidebar:
    st.markdown(
        """
        <div class='text-center py-3'>
            <img src='https://cdn-icons-png.flaticon.com/512/10475/10475171.png' width='56'>
            <h3 class='fw-bold' style='margin-top:10px; color:#FFFFFF;'>Jakarta Beres</h3>
            <p style='font-size:0.80rem; opacity:0.7; color:#CBD5E1;'>Smart Governance | Project Data Mining 206</p>
        </div>
        <hr class="soft">
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div style='font-size:0.72rem;font-weight:800;letter-spacing:0.10em;text-transform:uppercase;color:#94A3B8;'>Filter Wilayah</div>",
        unsafe_allow_html=True,
    )
    pilihan_wilayah   = st.selectbox("Kota / Kabupaten", sorted(df["wilayah"].unique().tolist()))
    df_kota           = df[df["wilayah"] == pilihan_wilayah]
    list_kecamatan    = ["Semua Kecamatan"] + sorted(df_kota["kecamatan"].unique().tolist())
    pilihan_kecamatan = st.selectbox("Kecamatan", list_kecamatan)

    if pilihan_kecamatan != "Semua Kecamatan":
        df_kec         = df_kota[df_kota["kecamatan"] == pilihan_kecamatan]
        list_kelurahan = ["Semua Kelurahan"] + sorted(df_kec["kelurahan"].unique().tolist())
    else:
        list_kelurahan = ["Semua Kelurahan"] + sorted(df_kota["kelurahan"].unique().tolist())

    pilihan_kelurahan = st.selectbox("Kelurahan", list_kelurahan)

    st.markdown("<hr class='soft'>", unsafe_allow_html=True)

    st.markdown(
        "<div style='font-size:0.72rem;font-weight:800;letter-spacing:0.10em;text-transform:uppercase;color:#94A3B8;'>Filter Kepadatan</div>",
        unsafe_allow_html=True,
    )
    min_dens = int(df["jumlah_kepadatan"].min())
    max_dens = int(df["jumlah_kepadatan"].max())
    pilihan_densitas = st.slider("Rentang kepadatan (jiwa/km²)", min_dens, max_dens, (min_dens, max_dens))

    st.markdown("<hr class='soft'>", unsafe_allow_html=True)

    st.markdown(
        "<div style='font-size:0.72rem;font-weight:800;letter-spacing:0.10em;text-transform:uppercase;color:#94A3B8;'>AI Policy Brief</div>",
        unsafe_allow_html=True,
    )
    analyze_clicked = st.button("Jalankan Analisis AI", use_container_width=True, type="primary")

    st.markdown("<hr class='soft'>", unsafe_allow_html=True)

    st.markdown(
        "<div style='font-size:0.72rem;font-weight:800;letter-spacing:0.10em;text-transform:uppercase;color:#94A3B8;'>Simulasi Prediksi Cluster</div>",
        unsafe_allow_html=True,
    )
    sim_lat       = st.number_input("Latitude",              value=float(df["latitude"].mean()),  format="%.6f")
    sim_lon       = st.number_input("Longitude",             value=float(df["longitude"].mean()), format="%.6f")
    sim_penduduk  = st.number_input("Total penduduk (jiwa)", min_value=100,  value=20000, step=500)
    sim_kepadatan = st.number_input("Kepadatan (jiwa/km²)",  min_value=100,  value=15000, step=500)
    sim_rasio     = st.number_input("Rasio jenis kelamin",   min_value=80.0, max_value=120.0, value=100.0, step=0.1)
    pred_clicked  = st.button("Prediksi Klaster", use_container_width=True)

    st.markdown("<hr class='soft'>", unsafe_allow_html=True)

df_filtered   = df_kota.copy()
context_label = f"{pilihan_wilayah}"

if pilihan_kecamatan != "Semua Kecamatan":
    df_filtered    = df_filtered[df_filtered["kecamatan"] == pilihan_kecamatan]
    context_label += f" > {pilihan_kecamatan}"

if pilihan_kelurahan != "Semua Kelurahan":
    df_filtered    = df_filtered[df_filtered["kelurahan"] == pilihan_kelurahan]
    context_label += f" > {pilihan_kelurahan}"

df_filtered = df_filtered[
    (df_filtered["jumlah_kepadatan"] >= pilihan_densitas[0])
    & (df_filtered["jumlah_kepadatan"] <= pilihan_densitas[1])
]

if analyze_clicked:
    st.session_state["ai_triggered"] = True
    st.session_state["ai_context"]   = context_label

st.markdown(
    f"""
    <div class="container-fluid pt-3">
        <div class="d-flex justify-content-between align-items-center mb-2">
            <h1 class="fw-bold m-0" style="color:#0F172A; letter-spacing:-1px;">
                Smart Governance Decision Support
            </h1>
            <span class="badge-soft">Project Data Mining-206 2026 | K-Means Clustering</span>
        </div>
        <p class="text-muted mb-3" style="max-width:900px;">
            Dashboard analisis spasial berbasis K-Means Clustering untuk mendukung interpretasi
            pola kepadatan dan demografi DKI Jakarta.
        </p>
        <div class="p-3 bg-white border rounded-3 mb-3 shadow-sm">
            Fokus area: <b style="color:#0369A1;">{context_label}</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        f"""<div class="bs-card">
            <div class="bs-card-title">Cakupan Data</div>
            <div class="bs-card-value">{len(df_filtered)}
                <span style="font-size:0.9rem;font-weight:500;color:#64748B;">Kelurahan</span>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )
with c2:
    pop_mean = float(df_filtered["jumlah_penduduk_total"].mean()) if not df_filtered.empty else 0
    st.markdown(
        f"""<div class="bs-card">
            <div class="bs-card-title">Rata-rata Penduduk</div>
            <div class="bs-card-value">{pop_mean:,.0f}
                <span style="font-size:0.9rem;font-weight:500;color:#64748B;">Jiwa</span>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )
with c3:
    dens_mean = float(df_filtered["jumlah_kepadatan"].mean()) if not df_filtered.empty else 0
    st.markdown(
        f"""<div class="bs-card">
            <div class="bs-card-title">Rata-rata Kepadatan</div>
            <div class="bs-card-value">{dens_mean:,.0f}
                <span style="font-size:0.9rem;font-weight:500;color:#64748B;">/km²</span>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )
with c4:
    luas_sum = float(
        (df_filtered["jumlah_penduduk_total"] / df_filtered["jumlah_kepadatan"]).sum()
    ) if not df_filtered.empty else 0
    st.markdown(
        f"""<div class="bs-card">
            <div class="bs-card-title">Estimasi Luas Total</div>
            <div class="bs-card-value">{luas_sum:,.2f}
                <span style="font-size:0.9rem;font-weight:500;color:#64748B;">km²</span>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<hr class='soft'>", unsafe_allow_html=True)
col_map, col_pie = st.columns([1.8, 1.2])

with col_map:
    st.subheader("Peta Persebaran Cluster")
    if df_filtered.empty:
        st.warning("Tidak ada data yang sesuai filter.")
    else:
        avg_lat    = float(df_filtered["latitude"].mean())
        avg_lon    = float(df_filtered["longitude"].mean())
        zoom_level = (
            12 if pilihan_kelurahan != "Semua Kelurahan"
            else (11 if pilihan_kecamatan != "Semua Kecamatan" else 10)
        )
        fig_map = px.scatter_mapbox(
            df_filtered,
            lat="latitude",
            lon="longitude",
            color="Kategori_Klaster",
            color_discrete_map=cluster_colors,   
            size="jumlah_kepadatan",
            hover_name="kelurahan",
            hover_data={
                "kecamatan": True,
                "jumlah_penduduk_total": True,
                "jumlah_kepadatan": True,
                "rasio_jenis_kelamin": True,
                "latitude": False,
                "longitude": False,
                "Kategori_Klaster": False,
            },
            size_max=20,
            zoom=zoom_level,
            center={"lat": avg_lat, "lon": avg_lon},
        )
        fig_map.update_layout(
            mapbox=dict(style="open-street-map"),
            height=430,
            margin=dict(t=0, b=0, l=0, r=0),
            legend=dict(
                orientation="h",
                yanchor="bottom", y=1.02,
                xanchor="left", x=0,
                title=None,
            ),
        )
        st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})

with col_pie:
    st.subheader("Komposisi Cluster")
    if df_filtered.empty:
        st.info("Tidak ada data untuk ditampilkan.")
    else:
        ringkasan = df_filtered["Kategori_Klaster"].value_counts().reset_index()
        ringkasan.columns = ["Klaster", "Jumlah"]
        fig_pie = px.pie(
            ringkasan,
            values="Jumlah",
            names="Klaster",
            hole=0.55,
            color="Klaster",
            color_discrete_map=cluster_colors,   
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+value")
        fig_pie.update_layout(
            height=430,
            margin=dict(t=0, b=0, l=0, r=0),
            showlegend=False,
        )
        st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})

st.markdown("<hr class='soft'>", unsafe_allow_html=True)
st.subheader("Rekomendasi AI Policy Brief")

groq_api_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""

if st.session_state.get("ai_triggered") and st.session_state.get("ai_context") == context_label:
    if not groq_api_key:
        st.info(
            "Fitur AI Policy Brief memerlukan GROQ_API_KEY. "
            "Tambahkan ke `.streamlit/secrets.toml` untuk mengaktifkan."
        )
    elif df_filtered.empty:
        st.warning("Tidak ada data pada filter saat ini untuk dianalisis.")
    else:
        ringkasan_ai = df_filtered["Kategori_Klaster"].value_counts().reset_index()
        ringkasan_ai.columns = ["Klaster", "Jumlah"]
        stats_summary = "\n".join(
            [f"- {row['Klaster']}: {row['Jumlah']} kelurahan" for _, row in ringkasan_ai.iterrows()]
        )
        avg_kep = df_filtered["jumlah_kepadatan"].mean()
        avg_pop = df_filtered["jumlah_penduduk_total"].mean()
        n_kel   = len(df_filtered)

        is_kepulauan = df_filtered["wilayah"].str.contains("SERIBU", case=False, na=False).any()

        if pilihan_kelurahan != "Semua Kelurahan":
            wilayah_scope = f"Kelurahan {pilihan_kelurahan}, Kecamatan {pilihan_kecamatan}"
            level_dinas   = "Aparatur Kelurahan & Satpel Teknis"
        elif pilihan_kecamatan != "Semua Kecamatan":
            wilayah_scope = f"Kecamatan {pilihan_kecamatan}"
            level_dinas   = "Unit Kerja Perangkat Daerah (UKPD) Tingkat Kecamatan"
        else:
            wilayah_scope = f"Wilayah {pilihan_wilayah}"
            level_dinas   = "Suku Dinas Sektoral & Pemerintah Kota Administrasi"

        konteks_wilayah = (
            f"Wilayah {wilayah_scope} adalah kawasan kepulauan dengan keterbatasan ruang daratan "
            f"dan aksesibilitas antarpulau yang berat. "
            f"Tantangan utama: mobilitas laut, keterbatasan air bersih, risiko kebakaran pesisir, dan rantai birokrasi panjang."
            if is_kepulauan else
            f"Wilayah {wilayah_scope} adalah kawasan daratan DKI Jakarta dengan tekanan kepadatan dan tata ruang. "
            f"Tantangan utama: kemacetan, kapasitas fasilitas publik, kepadatan permukiman, dan banjir perkotaan."
        )

        prompt = f"""Kamu adalah analis kebijakan publik senior Pemerintah Provinsi DKI Jakarta yang bertugas menyusun policy brief eksekutif berbasis data spasial dan demografi.

Buatkan policy brief profesional untuk wilayah: '{context_label}'.

DATA RINGKASAN:
- Total kelurahan ditinjau: {n_kel}
- Rata-rata kepadatan: {avg_kep:,.0f} jiwa/km²
- Rata-rata populasi: {avg_pop:,.0f} jiwa
- Komposisi cluster:
{stats_summary}

KONTEKS WILAYAH:
{konteks_wilayah}

ATURAN PENTING:
- Gunakan data yang tersedia sebagai dasar analisis.
- Jelaskan makna cluster dominan dan dampaknya terhadap pelayanan publik.
- Hindari rekomendasi yang terlalu umum atau generik.
- Berikan rekomendasi yang spesifik terhadap karakter wilayah yang dianalisis.
- Hubungkan rekomendasi dengan kepadatan penduduk, pola permukiman, mobilitas warga, fasilitas publik, tata ruang, risiko banjir perkotaan, atau aksesibilitas wilayah apabila relevan.
- Gunakan gaya bahasa formal seperti dokumen Bappeda atau Pemerintah Daerah.
- Jangan menulis definisi cluster secara mentah. Jelaskan implikasi kebijakan dari kondisi cluster tersebut.
- Hindari kalimat pembuka yang bertele-tele.
- Seluruh isi harus berupa analisis dan rekomendasi yang dapat ditindaklanjuti.

STRUKTUR YANG HARUS DIJAWAB:

## 1. Analisis Kondisi Demografi Spasial
Analisis pola cluster dominan, tingkat kepadatan, karakteristik populasi, serta dampaknya terhadap kebutuhan layanan publik dan pembangunan wilayah di {wilayah_scope}.

## 2. Rekomendasi Taktis Jangka Pendek

### Tata Kelola Pemerintahan
Berikan satu rekomendasi yang paling prioritas.

### Pendidikan
Berikan satu rekomendasi yang paling prioritas.

### Transportasi
Berikan satu rekomendasi yang paling prioritas.

### Fasilitas Publik
Berikan satu rekomendasi yang paling prioritas.

Setiap rekomendasi harus menjelaskan alasan mengapa rekomendasi tersebut penting berdasarkan kondisi wilayah.

## 3. Proyeksi & Outlook 5–10 Tahun
Jelaskan potensi risiko spasial yang mungkin muncul apabila tren kepadatan dan populasi berlanjut, serta strategi jangka panjang yang perlu dipersiapkan pemerintah daerah.

Tulis secara ringkas, tajam, berbasis data, dan berorientasi pada pengambilan keputusan."""

        try:
            from groq import Groq

            client = Groq(api_key=groq_api_key)
            with st.spinner("Memformulasikan analisis kebijakan..."):
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                            "Kamu adalah analis kebijakan publik senior Bappeda DKI Jakarta. Fokus pada analisis berbasis data, implikasi kebijakan, dan rekomendasi yang spesifik terhadap karakter wilayah. Hindari rekomendasi generik dan hindari pengulangan data tanpa interpretasi."                                "Tulis dalam Markdown murni berderet ke bawah. "
                            "DILARANG menggabungkan bab ke dalam satu baris horizontal."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.15,
                    max_tokens=1800,
                )

            ai_content    = response.choices[0].message.content
            clean_content = clean_ai_markdown(ai_content)

            st.markdown('<div class="policy-box">', unsafe_allow_html=True)
            st.markdown(clean_content)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("Matriks Urgensi (Heuristik)")
            urg    = calculate_dynamic_urgency(df_filtered)
            urg_df = pd.DataFrame([
                {"Sektor": "Tata Kelola Pemda",  "Status": urg["pemda"]},
                {"Sektor": "Pendidikan",          "Status": urg["pendidikan"]},
                {"Sektor": "Transportasi",        "Status": urg["transportasi"]},
                {"Sektor": "Fasilitas Publik",    "Status": urg["faspublik"]},
            ])
            st.dataframe(urg_df, use_container_width=True, hide_index=True)

            st.download_button(
                label="Unduh Policy Brief (TXT)",
                data=ai_content,
                file_name=f"PolicyBrief_{context_label.replace(' > ', '_')}.txt",
                mime="text/plain",
                use_container_width=True,
            )

        except ImportError:
            st.error("Package 'groq' belum terinstall. Jalankan: pip install groq")
        except Exception as e:
            st.error(f"Gagal generate AI Policy Brief: {e}")

else:
    if not st.session_state.get("ai_triggered"):
        st.markdown(
            """
            <div class="p-4 rounded-3 text-center"
                 style="background:#ffffff; border:1px dashed #CBD5E1;">
                <p class="text-muted m-0">
                    Pilih filter wilayah lalu tekan <b>Jalankan Analisis AI</b>
                    untuk menghasilkan Policy Brief otomatis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

if not (st.session_state.get("ai_triggered") and st.session_state.get("ai_context") == context_label):
    st.markdown("<hr class='soft'>", unsafe_allow_html=True)
    st.subheader("Matriks Urgensi (Heuristik)")
    if not df_filtered.empty:
        urg    = calculate_dynamic_urgency(df_filtered)
        urg_df = pd.DataFrame([
            {"Sektor": "Tata Kelola Pemda",  "Status": urg["pemda"]},
            {"Sektor": "Pendidikan",          "Status": urg["pendidikan"]},
            {"Sektor": "Transportasi",        "Status": urg["transportasi"]},
            {"Sektor": "Fasilitas Publik",    "Status": urg["faspublik"]},
        ])
        st.dataframe(urg_df, use_container_width=True, hide_index=True)
    else:
        st.info("Tidak ada data untuk dihitung urgensinya.")

st.markdown("<hr class='soft'>", unsafe_allow_html=True)
with st.expander("Lihat tabel kelurahan terfilter"):
    if df_filtered.empty:
        st.info("Tidak ada data.")
    else:
        show_cols = [
            "wilayah", "kecamatan", "kelurahan",
            "cluster", "Kategori_Klaster",
            "jumlah_penduduk_total", "jumlah_kepadatan",
            "rasio_jenis_kelamin", "Peta_Lokasi",
        ]
        st.dataframe(
            df_filtered[show_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "jumlah_penduduk_total": st.column_config.NumberColumn("Total Penduduk", format="%d jiwa"),
                "jumlah_kepadatan":      st.column_config.NumberColumn("Kepadatan",      format="%d /km²"),
                "rasio_jenis_kelamin":   st.column_config.NumberColumn("Rasio Kelamin",  format="%.2f"),
                "Peta_Lokasi":           st.column_config.LinkColumn("Google Maps", display_text="Buka Peta"),
            },
        )

if pred_clicked:
    try:
        scaler = joblib.load(SCALER_PATH)
        model  = joblib.load(MODEL_PATH)
        x_in   = np.array([[sim_lat, sim_lon, sim_penduduk, sim_kepadatan, sim_rasio]], dtype=float)
        x_sc   = scaler.transform(x_in)
        pred   = int(model.predict(x_sc)[0])
        label  = cluster_labels.get(pred, str(pred))
        st.sidebar.success(f"Hasil prediksi:\n\nCluster {pred}\n{label}")
    except FileNotFoundError:
        st.sidebar.error("Model/scaler belum tersedia. Jalankan notebook 02 terlebih dahulu.")
    except Exception as e:
        st.sidebar.error(f"Gagal prediksi: {e}")

st.markdown(
    "<br><p class='text-center text-muted' style='font-size:0.75rem;'>"
    "Jakarta Beres - Dashboard Eksekutif berbasis Data Mining K-Means | Project Data Mining-206 2026</p>",
    unsafe_allow_html=True,
)