import re
import pandas as pd

def clean_ai_markdown(text: str) -> str:
    """
    Membersihkan output LLM: hapus tag HTML, normalkan list bullet,
    beri spasi di sekitar heading agar Streamlit merender Markdown dengan benar.
    """
    if not text:
        return ""
        
    text = re.sub(r"</?p*>", "\n", text)
    text = re.sub(r"<br\s*/?>", "\n", text)
    
    text = text.replace(" * ", "\n- ")
    text = text.replace(" + ", "\n- ")
    
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        s = line.strip()
        if s.startswith("##") or s.startswith("###"):
            cleaned.append("")
            cleaned.append(s)
            cleaned.append("")
        else:
            cleaned.append(line)
            
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned))
    return result.strip()

def calculate_dynamic_urgency(df_filtered: pd.DataFrame) -> dict:
    """
    Menghitung status urgensi spasial secara heuristik berdasarkan:
    - Proporsi cluster berkepadatan tinggi (cluster 3 & 6) dari K=8
    - Rata-rata kepadatan penduduk
    - Deteksi Kepulauan Seribu (override transportasi & fasilitas publik)
    
    Profiling cluster K=8 (referensi dari hasil training):
    - Cluster 6: kepadatan ekstrem (~64.864 /km²) -> kritis
    - Cluster 3: kepadatan tinggi                 -> kritis
    - Cluster 0: populasi kecil (indikasi kepulauan) -> perhatian khusus transport & publik
    - Cluster 5: populasi sangat tinggi            -> menengah-tinggi
    """
    default = {
        "pemda": "LOW",
        "pendidikan": "LOW",
        "transportasi": "LOW",
        "faspublik": "LOW",
    }
    
    if df_filtered.empty:
        return default
        
    total = len(df_filtered)
    
    kritis_high = len(df_filtered[df_filtered["cluster"].isin([3, 6])])
    
    kritis_pop = len(df_filtered[df_filtered["cluster"].isin([5])])
    
    rasio_kritis = kritis_high / total if total > 0 else 0
    rasio_pop = kritis_pop / total if total > 0 else 0
    avg_kepadatan = df_filtered["jumlah_kepadatan"].mean()
    
    if rasio_kritis > 0.5 or avg_kepadatan > 30000:
        status_pemda = "CRITICAL"
        status_edu = "CRITICAL"
        status_trans = "CRITICAL"
        status_pub = "CRITICAL"
    elif rasio_kritis > 0.2 or rasio_pop > 0.3 or avg_kepadatan > 15000:
        status_pemda = "MEDIUM"
        status_edu = "CRITICAL"
        status_trans = "CRITICAL"
        status_pub = "MEDIUM"
    elif avg_kepadatan > 8000:
        status_pemda = "LOW"
        status_edu = "MEDIUM"
        status_trans = "MEDIUM"
        status_pub = "MEDIUM"
    else:
        status_pemda = "LOW"
        status_edu = "LOW"
        status_trans = "LOW"
        status_pub = "LOW"
        
    is_kepulauan = df_filtered["wilayah"].str.contains("SERIBU", case=False, na=False).any()
    if is_kepulauan:
        status_trans = "CRITICAL"
        status_pub = "CRITICAL"
        
    return {
        "pemda": status_pemda,
        "pendidikan": status_edu,
        "transportasi": status_trans,
        "faspublik": status_pub,
    }