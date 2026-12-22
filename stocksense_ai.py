import io
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="StockSense ML - Efisiensi Stok Retail",
    layout="wide"
)


# Format Rupiah dengan pemisah titik
def format_rupiah(angka):
    return f"Rp {int(round(angka)):,}".replace(",", ".")


# 1. TEMPLATE TABEL & CONTOH DATA
def create_empty_table():
    return pd.DataFrame({
        "SKU": pd.Series(dtype="object"),
        "Produk": pd.Series(dtype="object"),
        "Perishable": pd.Series(dtype="bool"),
        "Stok Saat Ini": pd.Series(dtype="Int64"),
        "Harga Modal (Rp)": pd.Series(dtype="Int64"),
        "Masa Simpan (Hari)": pd.Series(dtype="Int64"),
        "Rata-rata Jual/Hari": pd.Series(dtype="float"),
    })


def create_sample_manual_table():
    return pd.DataFrame([
        {"SKU": "SKU-001", "Produk": "Susu UHT 1L", "Perishable": True, "Stok Saat Ini": 12, "Harga Modal (Rp)": 16000, "Masa Simpan (Hari)": 14, "Rata-rata Jual/Hari": 18.0},
        {"SKU": "SKU-002", "Produk": "Roti Tawar", "Perishable": True, "Stok Saat Ini": 8, "Harga Modal (Rp)": 14000, "Masa Simpan (Hari)": 4, "Rata-rata Jual/Hari": 15.0},
        {"SKU": "SKU-003", "Produk": "Minyak Goreng 1L", "Perishable": False, "Stok Saat Ini": 25, "Harga Modal (Rp)": 15500, "Masa Simpan (Hari)": 180, "Rata-rata Jual/Hari": 12.0},
        {"SKU": "SKU-004", "Produk": "Mie Instan Goreng", "Perishable": False, "Stok Saat Ini": 40, "Harga Modal (Rp)": 2800, "Masa Simpan (Hari)": 180, "Rata-rata Jual/Hari": 35.0},
        {"SKU": "SKU-005", "Produk": "Saus Sambal Botol", "Perishable": False, "Stok Saat Ini": 92, "Harga Modal (Rp)": 11000, "Masa Simpan (Hari)": 365, "Rata-rata Jual/Hari": 3.0},
        {"SKU": "SKU-006", "Produk": "Telur Ayam 1Kg", "Perishable": True, "Stok Saat Ini": 10, "Harga Modal (Rp)": 26000, "Masa Simpan (Hari)": 10, "Rata-rata Jual/Hari": 9.5},
    ])


def create_sample_csv_bytes():
    """Membuat contoh CSV riwayat penjualan 30 hari untuk uji coba Mode CSV."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=30, freq="D")
    catalog = [
        ("SKU-001", "Susu UHT 1L", True, 12, 16000, 14, 18.0),
        ("SKU-002", "Roti Tawar", True, 8, 14000, 4, 15.0),
        ("SKU-003", "Minyak Goreng 1L", False, 25, 15500, 180, 12.0),
        ("SKU-004", "Mie Instan Goreng", False, 40, 2800, 180, 35.0),
        ("SKU-005", "Saus Sambal Botol", False, 92, 11000, 365, 3.0),
        ("SKU-006", "Telur Ayam 1Kg", True, 10, 26000, 10, 9.5),
    ]
    rows = []
    for sku, produk, perishable, stok, harga, masa_simpan, base_sales in catalog:
        for dt in dates:
            weekend_boost = 1.2 if dt.dayofweek >= 5 else 1.0
            terjual = max(0, int(round(rng.normal(base_sales * weekend_boost, max(1.0, base_sales * 0.18)))))
            rows.append({
                "Tanggal": dt.strftime("%Y-%m-%d"),
                "SKU": sku,
                "Produk": produk,
                "Terjual": terjual,
                "Stok Saat Ini": stok,
                "Harga Modal (Rp)": harga,
                "Perishable": perishable,
                "Masa Simpan (Hari)": masa_simpan,
            })
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


# 2. MACHINE LEARNING 1: RANDOM FOREST REGRESSOR (UNTUK DATA CSV HISTORIS)
def latih_prediksi_random_forest(raw_df):
    """
    Melatih Random Forest Regressor dari riwayat penjualan harian CSV
    untuk memprediksi kebutuhan penjualan harian tiap SKU.
    """
    df = raw_df.copy()
    df.columns = [c.strip() for c in df.columns]

    wajib = ["Tanggal", "SKU", "Produk", "Terjual"]
    kolom_kurang = [c for c in wajib if c not in df.columns]
    if kolom_kurang:
        raise ValueError(f"Kolom wajib tidak ditemukan di CSV: {', '.join(kolom_kurang)}")

    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    df = df.dropna(subset=["Tanggal", "SKU", "Produk"])
    df["SKU"] = df["SKU"].astype(str).str.strip()
    df["Produk"] = df["Produk"].astype(str).str.strip()
    df["Terjual"] = pd.to_numeric(df["Terjual"], errors="coerce").fillna(0).clip(lower=0)

    # Nilai default jika kolom opsional tidak ada di CSV
    if "Stok Saat Ini" not in df.columns:
        df["Stok Saat Ini"] = 0
    if "Harga Modal (Rp)" not in df.columns:
        df["Harga Modal (Rp)"] = 15000
    if "Perishable" not in df.columns:
        df["Perishable"] = False
    if "Masa Simpan (Hari)" not in df.columns:
        df["Masa Simpan (Hari)"] = 30

    df["Stok Saat Ini"] = pd.to_numeric(df["Stok Saat Ini"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["Harga Modal (Rp)"] = pd.to_numeric(df["Harga Modal (Rp)"], errors="coerce").fillna(15000).clip(lower=100).astype(int)
    df["Perishable"] = df["Perishable"].astype(str).str.strip().str.lower().isin(["true", "1", "ya", "yes"])
    df["Masa Simpan (Hari)"] = pd.to_numeric(df["Masa Simpan (Hari)"], errors="coerce").fillna(30).clip(lower=1).astype(int)

    # Agregasi per SKU per hari jika ada transaksi duplikat pada tanggal yang sama
    daily = (
        df.sort_values(["SKU", "Tanggal"])
        .groupby(["SKU", "Tanggal"], as_index=False)
        .agg({
            "Produk": "last",
            "Terjual": "sum",
            "Stok Saat Ini": "last",
            "Harga Modal (Rp)": "last",
            "Perishable": "last",
            "Masa Simpan (Hari)": "last",
        })
        .sort_values(["SKU", "Tanggal"])
    )

    if daily.empty:
        raise ValueError("Data CSV kosong setelah pembersihan tanggal dan SKU.")

    # Feature engineering berbasis riwayat penjualan
    sku_codes = {sku: idx for idx, sku in enumerate(daily["SKU"].unique())}
    daily["sku_code"] = daily["SKU"].map(sku_codes)
    daily["day_of_week"] = daily["Tanggal"].dt.dayofweek
    daily["day_of_month"] = daily["Tanggal"].dt.day

    grp = daily.groupby("SKU")["Terjual"]
    sku_mean = grp.transform("mean")
    daily["lag_1"] = grp.shift(1).fillna(sku_mean)
    daily["lag_7"] = grp.shift(7).fillna(sku_mean)
    daily["rolling_mean_7"] = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean()).fillna(sku_mean)
    daily["rolling_std_7"] = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=1).std()).fillna(0.0)

    feature_cols = [
        "sku_code",
        "day_of_week",
        "day_of_month",
        "lag_1",
        "lag_7",
        "rolling_mean_7",
        "rolling_std_7",
    ]

    # Latih Random Forest Regressor
    use_rf = len(daily) >= 15
    metrics = {"model_aktif": "Rata-rata Historis (data < 15 baris)", "mae": None, "oob_r2": None, "jumlah_baris": len(daily)}

    if use_rf:
        X = daily[feature_cols]
        y = daily["Terjual"]
        rf = RandomForestRegressor(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=2,
            oob_score=True,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X, y)
        oob_pred = rf.oob_prediction_
        valid_mask = ~np.isnan(oob_pred)
        mae_val = mean_absolute_error(y[valid_mask], oob_pred[valid_mask]) if valid_mask.any() else None
        metrics = {
            "model_aktif": "Random Forest Regressor",
            "mae": round(float(mae_val), 2) if mae_val is not None else None,
            "oob_r2": round(float(rf.oob_score_), 3),
            "jumlah_baris": len(daily),
        }

    # Bangun ringkasan per SKU + prediksi kebutuhan harian berikutnya
    sku_rows = []
    for sku, sub in daily.groupby("SKU"):
        sub = sub.sort_values("Tanggal")
        last_row = sub.iloc[-1]
        avg_hist = float(sub["Terjual"].mean())
        std_hist = float(sub["Terjual"].std(ddof=1)) if len(sub) >= 3 else max(0.5, avg_hist * 0.20)
        std_hist = max(0.5, std_hist)

        if use_rf:
            next_date = last_row["Tanggal"] + pd.Timedelta(days=1)
            lag_1_val = float(sub["Terjual"].iloc[-1])
            lag_7_val = float(sub["Terjual"].iloc[-7]) if len(sub) >= 7 else avg_hist
            roll_mean_7 = float(sub["Terjual"].tail(7).mean())
            roll_std_7 = float(sub["Terjual"].tail(7).std(ddof=1)) if len(sub) >= 2 else 0.0

            X_next = pd.DataFrame([{
                "sku_code": sku_codes[sku],
                "day_of_week": next_date.dayofweek,
                "day_of_month": next_date.day,
                "lag_1": lag_1_val,
                "lag_7": lag_7_val,
                "rolling_mean_7": roll_mean_7,
                "rolling_std_7": 0.0 if np.isnan(roll_std_7) else roll_std_7,
            }])
            pred_daily = max(0.1, float(rf.predict(X_next)[0]))
        else:
            pred_daily = max(0.1, avg_hist)

        sku_rows.append({
            "SKU": sku,
            "Produk": last_row["Produk"],
            "Perishable": bool(last_row["Perishable"]),
            "Stok Saat Ini": int(last_row["Stok Saat Ini"]),
            "Harga Modal (Rp)": int(last_row["Harga Modal (Rp)"]),
            "Masa Simpan (Hari)": int(last_row["Masa Simpan (Hari)"]),
            "Rata-rata Jual/Hari": round(avg_hist, 1),
            "Prediksi Jual/Hari (RF)": round(pred_daily, 1),
            "Std Historis": round(std_hist, 2),
        })

    return pd.DataFrame(sku_rows), metrics


@st.cache_data(show_spinner="Melatih Random Forest dari riwayat CSV...")
def proses_csv_random_forest(file_bytes):
    raw_csv_df = pd.read_csv(io.BytesIO(file_bytes))
    return latih_prediksi_random_forest(raw_csv_df)


# 3. MACHINE LEARNING 2: K-MEANS CLUSTERING (SEGMENTASI PRIORITAS SKU)
def segmentasi_kmeans(df, demand_col):
    """
    Mengelompokkan SKU ke dalam 3 klaster prioritas (Tinggi, Menengah, Rendah)
    menggunakan K-Means Clustering berdasarkan kecepatan jual, nilai modal harian,
    ketahanan stok (days of cover), dan sifat mudah rusak.
    """
    result = df.copy()
    result["days_of_cover"] = result["Stok Saat Ini"] / result[demand_col].clip(lower=0.1)
    result["nilai_jual_harian"] = result[demand_col] * result["Harga Modal (Rp)"]

    if len(result) < 3:
        result["Prioritas_Rank"] = 0
        result["Klaster ML (K-Means)"] = "Prioritas Umum (< 3 SKU)"
        return result

    fitur = pd.DataFrame({
        "demand": result[demand_col].astype(float),
        "nilai_harian": result["nilai_jual_harian"].astype(float),
        "days_of_cover": result["days_of_cover"].clip(upper=90).astype(float),
        "perishable": result["Perishable"].astype(float),
    })

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(fitur)

    n_unique = len(np.unique(np.round(X_scaled, 6), axis=0))
    n_clusters = min(3, n_unique)

    if n_clusters < 2:
        result["Prioritas_Rank"] = 0
        result["Klaster ML (K-Means)"] = "Prioritas Seragam"
        return result

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(X_scaled)
    result["_cluster_id"] = cluster_ids

    # Skor urgensi per klaster: permintaan & nilai modal tinggi, days_of_cover rendah, perishable tinggi
    X_scaled_df = pd.DataFrame(X_scaled, columns=["demand", "nilai_harian", "days_of_cover", "perishable"])
    X_scaled_df["_cluster_id"] = cluster_ids
    centroid_scores = (
        X_scaled_df.groupby("_cluster_id")
        .mean()
        .assign(
            skor_urgensi=lambda d: d["demand"] + 0.8 * d["nilai_harian"] - 1.2 * d["days_of_cover"] + 0.4 * d["perishable"]
        )
        .sort_values("skor_urgensi", ascending=False)
    )

    label_map_3 = {
        0: "Prioritas Tinggi (Kritis / Fast-Moving)",
        1: "Prioritas Menengah (Stabil)",
        2: "Prioritas Rendah (Slow-Moving / Aman)",
    }
    label_map_2 = {
        0: "Prioritas Tinggi (Kritis / Fast-Moving)",
        1: "Prioritas Rendah (Stabil / Aman)",
    }
    active_labels = label_map_3 if n_clusters == 3 else label_map_2

    rank_map = {cid: rank for rank, cid in enumerate(centroid_scores.index)}
    result["Prioritas_Rank"] = result["_cluster_id"].map(rank_map)
    result["Klaster ML (K-Means)"] = result["Prioritas_Rank"].map(active_labels)
    result = result.drop(columns=["_cluster_id"])
    return result


# 4. FUNGSI UTAMA: EFISIENSI STOK & HITUNG RESTOCK
def hitung_efisiensi_stok(
    input_df,
    lead_time,
    moq,
    shelf_capacity,
    total_budget,
    demand_col="Rata-rata Jual/Hari",
    use_hist_std=False
):
    df = input_df.copy()
    df = df.dropna(subset=["Produk"])
    df = df[df["Produk"].astype(str).str.strip() != ""]

    if df.empty:
        return pd.DataFrame()

    df["SKU"] = df["SKU"].fillna("").astype(str)
    df["SKU"] = [s if s.strip() != "" else f"SKU-{i+1:03d}" for i, s in enumerate(df["SKU"])]
    df["Perishable"] = df["Perishable"].fillna(False).astype(bool)
    df["Stok Saat Ini"] = pd.to_numeric(df["Stok Saat Ini"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["Harga Modal (Rp)"] = pd.to_numeric(df["Harga Modal (Rp)"], errors="coerce").fillna(15000).clip(lower=100).astype(int)
    df["Masa Simpan (Hari)"] = pd.to_numeric(df["Masa Simpan (Hari)"], errors="coerce").fillna(30).clip(lower=1).astype(int)
    df["Rata-rata Jual/Hari"] = pd.to_numeric(df["Rata-rata Jual/Hari"], errors="coerce").fillna(10.0).clip(lower=0.1).astype(float)

    if demand_col not in df.columns:
        df[demand_col] = df["Rata-rata Jual/Hari"]
    else:
        df[demand_col] = pd.to_numeric(df[demand_col], errors="coerce").fillna(df["Rata-rata Jual/Hari"]).clip(lower=0.1).astype(float)

    # Segmentasi K-Means untuk menentukan prioritas alokasi anggaran
    df = segmentasi_kmeans(df, demand_col)
    df = df.sort_values(["Prioritas_Rank", "days_of_cover"])

    rows = []
    sisa_anggaran = total_budget
    z_score = 1.65  # Service level 95%
    batas_rak = max(1, int(np.floor(shelf_capacity * 0.85)))

    for _, row in df.iterrows():
        demand = float(row[demand_col])
        if use_hist_std and "Std Historis" in df.columns and pd.notna(row["Std Historis"]):
            std = max(0.5, float(row["Std Historis"]))
        else:
            std = max(0.5, demand * 0.20)

        stok = int(row["Stok Saat Ini"])
        harga = int(row["Harga Modal (Rp)"])
        perishable = bool(row["Perishable"])
        shelf_life = int(row["Masa Simpan (Hari)"])

        safety_stock = int(np.ceil(z_score * std * np.sqrt(lead_time)))
        rop = int(np.ceil((demand * lead_time) + safety_stock))
        batas_perishable = max(1, int(np.floor(demand * shelf_life)))
        batas_overstock = min(batas_perishable, batas_rak) if perishable else batas_rak

        # Rentang stok optimal (di atas ROP dan tidak melewati batas overstock)
        batas_bawah_optimal = rop + 1
        if batas_bawah_optimal < batas_overstock:
            stok_optimal_str = f"{batas_bawah_optimal} - {batas_overstock}"
        elif batas_bawah_optimal == batas_overstock:
            stok_optimal_str = f"{batas_overstock}"
        else:
            stok_optimal_str = f"Maks {batas_overstock}"

        catatan = []
        order_final = 0

        if stok > batas_overstock:
            status = "Overstock"
            catatan.append(f"Stok melebihi batas aman ({batas_overstock} unit). Hentikan order / buat promo.")
        elif stok <= rop:
            status = "Perlu Restock"
            target_stok = int(np.ceil(demand * (lead_time + 3) + safety_stock))
            order_final = max(0, target_stok - stok)

            if 0 < order_final < moq:
                order_final = moq
                catatan.append(f"Disesuaikan ke MOQ ({moq} unit).")

            if perishable:
                maks_perishable = max(0, batas_perishable - stok)
                if order_final > maks_perishable:
                    order_final = maks_perishable
                    catatan.append(f"Dibatasi masa simpan ({shelf_life} hari).")

            ruang_rak = max(0, shelf_capacity - stok)
            if order_final > ruang_rak:
                order_final = ruang_rak
                catatan.append(f"Dibatasi sisa rak ({ruang_rak} unit).")

            maks_budget = int(sisa_anggaran // harga)
            if order_final > maks_budget:
                order_final = maks_budget
                catatan.append("Dibatasi sisa anggaran.")

            if not catatan:
                catatan.append("Sesuai analisis ML & semua aturan inventaris.")
        else:
            status = "Optimal"
            catatan.append(f"Stok aman di rentang optimal ({stok_optimal_str} unit), tidak perlu restock.")

        biaya = order_final * harga
        sisa_anggaran -= biaya

        row_dict = {
            "SKU": row["SKU"],
            "Produk": row["Produk"],
            "Klaster ML (K-Means)": row["Klaster ML (K-Means)"],
            "Perishable": "Ya" if perishable else "Tidak",
            "Stok Saat Ini": stok,
            "Rata-rata Jual/Hari": round(float(row["Rata-rata Jual/Hari"]), 1),
        }
        if demand_col != "Rata-rata Jual/Hari":
            row_dict[demand_col] = round(demand, 1)

        row_dict.update({
            "Days of Cover": round(float(row["days_of_cover"]), 1),
            "ROP": rop,
            "Stok Optimal (Unit)": stok_optimal_str,
            "Status Stok": status,
            "Perlu Restock (Unit)": order_final,
            "Estimasi Biaya_num": biaya,
            "Estimasi Biaya": format_rupiah(biaya),
            "Catatan Efisiensi": " ".join(catatan),
        })
        rows.append(row_dict)

    return pd.DataFrame(rows)


# ANTARMUKA PENGGUNA (UI)
st.title("StockSense ML — Efisiensi Stok Retail")
st.caption("Analisis efisiensi stok berbasis Machine Learning (K-Means Clustering & Random Forest Regressor) dan kontrol inventaris otomatis.")

# SIDEBAR: PARAMETER INVENTARIS
st.sidebar.header("Parameter Inventaris")

if "budget_str" not in st.session_state:
    st.session_state.budget_str = "5.000.000"


def format_budget_input():
    digits = "".join(filter(str.isdigit, st.session_state.budget_str))
    st.session_state.budget_str = f"{int(digits):,}".replace(",", ".") if digits else ""


st.sidebar.text_input(
    "Total Anggaran Belanja (Rp)",
    key="budget_str",
    on_change=format_budget_input,
    placeholder="Contoh: 5.000.000",
    help="Ketik angka lalu tekan Enter (contoh: 5.000.000)"
)
total_budget = int("".join(filter(str.isdigit, st.session_state.budget_str)) or 0)
st.sidebar.caption(f"Anggaran aktif: **{format_rupiah(total_budget)}**")

lead_time = st.sidebar.slider("Lead Time Supplier (hari)", 1, 7, 2)
moq = st.sidebar.number_input("MOQ Supplier (unit)", min_value=1, max_value=50, value=5, step=1)
shelf_capacity = st.sidebar.number_input("Kapasitas Maksimal Rak / SKU", min_value=1, max_value=500, value=100, step=1)

# PILIH MODE INPUT
mode = st.radio(
    "Pilih Metode Input Data",
    [
        "Input Manual (K-Means Clustering)",
        "Unggah CSV Riwayat Penjualan (Random Forest + K-Means)",
    ],
    horizontal=True
)

hasil_df = pd.DataFrame()

if mode == "Input Manual (K-Means Clustering)":
    col_title, col_sample, col_clear = st.columns([3, 1, 1])
    with col_title:
        st.subheader("Input Data Produk Manual")
    with col_sample:
        if st.button("Muat Contoh Data", use_container_width=True):
            st.session_state["manual_base_df"] = create_sample_manual_table()
            st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
    with col_clear:
        if st.button("Kosongkan Tabel", use_container_width=True):
            st.session_state["manual_base_df"] = create_empty_table()
            st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1

    st.caption("Klik **(+)** untuk menambah produk (minimal 3 produk agar klasterisasi K-Means aktif), atau klik **Muat Contoh Data** untuk uji cepat.")

    if "manual_base_df" not in st.session_state:
        st.session_state["manual_base_df"] = create_empty_table()

    editor_key = f"editor_manual_{st.session_state.get('editor_version', 0)}"
    edited_df = st.data_editor(
        st.session_state["manual_base_df"],
        key=editor_key,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "SKU": st.column_config.TextColumn("SKU", help="Contoh: SKU-001"),
            "Produk": st.column_config.TextColumn("Nama Produk", required=True),
            "Perishable": st.column_config.CheckboxColumn("Mudah Rusak?", default=False),
            "Stok Saat Ini": st.column_config.NumberColumn("Stok Saat Ini (unit)", min_value=0, step=1, default=0),
            "Harga Modal (Rp)": st.column_config.NumberColumn("Harga Modal (Rp)", min_value=100, step=500, default=15000),
            "Masa Simpan (Hari)": st.column_config.NumberColumn("Masa Simpan (Hari)", min_value=1, step=1, default=30),
            "Rata-rata Jual/Hari": st.column_config.NumberColumn("Rata-rata Jual/Hari", min_value=0.1, step=0.5, default=5.0),
        }
    )

    hasil_df = hitung_efisiensi_stok(
        edited_df,
        lead_time=lead_time,
        moq=moq,
        shelf_capacity=shelf_capacity,
        total_budget=total_budget,
        demand_col="Rata-rata Jual/Hari",
        use_hist_std=False
    )

else:
    col_head, col_tpl = st.columns([3, 1])
    with col_head:
        st.subheader("Unggah CSV Riwayat Penjualan")
    with col_tpl:
        st.download_button(
            label="Unduh Template CSV",
            data=create_sample_csv_bytes(),
            file_name="template_riwayat_penjualan.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.caption(
        "Kolom wajib CSV: **Tanggal**, **SKU**, **Produk**, **Terjual**. "
        "Kolom opsional: **Stok Saat Ini**, **Harga Modal (Rp)**, **Perishable**, **Masa Simpan (Hari)**."
    )

    uploaded_file = st.file_uploader("Pilih file CSV riwayat penjualan", type=["csv"])

    if uploaded_file is not None:
        try:
            ringkasan_rf_df, rf_metrics = proses_csv_random_forest(uploaded_file.getvalue())

            m1, m2, m3 = st.columns(3)
            m1.metric("Model Permintaan", rf_metrics["model_aktif"])
            m2.metric("Baris Data Latih", f"{rf_metrics['jumlah_baris']:,}".replace(",", "."))
            if rf_metrics["mae"] is not None:
                m3.metric("Akurasi OOB (MAE / R²)", f"MAE {rf_metrics['mae']} unit", f"R²: {rf_metrics['oob_r2']}")
            else:
                m3.metric("Akurasi OOB", "Belum cukup data")

            st.caption("Anda dapat menyesuaikan **Stok Saat Ini**, **Harga Modal**, atau **Masa Simpan** di bawah sebelum hasil restock dihitung:")
            csv_editor_key = f"editor_csv_{uploaded_file.name}_{uploaded_file.size}"
            edited_csv_summary = st.data_editor(
                ringkasan_rf_df,
                key=csv_editor_key,
                use_container_width=True,
                hide_index=True,
                disabled=["SKU", "Produk", "Rata-rata Jual/Hari", "Prediksi Jual/Hari (RF)", "Std Historis"],
                column_config={
                    "Perishable": st.column_config.CheckboxColumn("Mudah Rusak?"),
                    "Stok Saat Ini": st.column_config.NumberColumn("Stok Saat Ini (unit)", min_value=0, step=1),
                    "Harga Modal (Rp)": st.column_config.NumberColumn("Harga Modal (Rp)", min_value=100, step=500),
                    "Masa Simpan (Hari)": st.column_config.NumberColumn("Masa Simpan (Hari)", min_value=1, step=1),
                }
            )

            hasil_df = hitung_efisiensi_stok(
                edited_csv_summary,
                lead_time=lead_time,
                moq=moq,
                shelf_capacity=shelf_capacity,
                total_budget=total_budget,
                demand_col="Prediksi Jual/Hari (RF)",
                use_hist_std=True
            )
        except Exception as e:
            st.error(f"Gagal memproses CSV: {e}")

# BAGIAN HASIL EFISIENSI STOK & RINGKASAN RESTOCK
st.divider()

if hasil_df.empty:
    st.info("Belum ada data untuk dianalisis. Masukkan produk secara manual atau unggah file CSV riwayat penjualan di atas.")
else:
    total_biaya = hasil_df["Estimasi Biaya_num"].sum()
    sisa_budget = max(0, total_budget - total_biaya)
    total_unit_restock = int(hasil_df["Perlu Restock (Unit)"].sum())
    jml_sku_optimal = int((hasil_df["Status Stok"] == "Optimal").sum())
    jml_sku_restock = int((hasil_df["Status Stok"] == "Perlu Restock").sum())
    jml_sku_overstock = int((hasil_df["Status Stok"] == "Overstock").sum())

    # Ringkasan KPI
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Stok Optimal", jml_sku_optimal)
    k2.metric("Perlu Restock", f"{jml_sku_restock} Produk")
    k3.metric("Total Restock", f"{total_unit_restock:,} Unit".replace(",", "."))
    k4.metric("Risiko Overstock", jml_sku_overstock)
    k5.metric("Total Biaya Restock", format_rupiah(total_biaya), f"Sisa: {format_rupiah(sisa_budget)}")

    # Ringkasan Klaster K-Means
    st.subheader("Segmentasi Prioritas SKU (K-Means Clustering)")
    klaster_ringkas = (
        hasil_df.groupby("Klaster ML (K-Means)", as_index=False)
        .agg(
            Jumlah_SKU=("SKU", "count"),
            Total_Restock_Unit=("Perlu Restock (Unit)", "sum"),
            Estimasi_Biaya_num=("Estimasi Biaya_num", "sum"),
        )
    )
    klaster_ringkas["Estimasi Biaya"] = klaster_ringkas["Estimasi_Biaya_num"].apply(format_rupiah)
    klaster_ringkas = klaster_ringkas.drop(columns=["Estimasi_Biaya_num"]).rename(
        columns={"Jumlah_SKU": "Jumlah SKU", "Total_Restock_Unit": "Total Restock (Unit)"}
    )
    st.dataframe(klaster_ringkas, use_container_width=True, hide_index=True)

    # Kotak Ringkasan Daftar Restock
    st.subheader("Ringkasan Kebutuhan Restock")
    perlu_restock_df = hasil_df[hasil_df["Status Stok"] == "Perlu Restock"]
    if perlu_restock_df.empty:
        st.success("Tidak ada produk yang perlu di-restock saat ini. Semua stok aman atau sedang overstock.")
    else:
        if total_budget == 0:
            st.info("Total Anggaran Belanja masih Rp 0. Isi anggaran di sidebar kiri agar jumlah order restock dapat dialokasikan.")
        for _, r in perlu_restock_df.iterrows():
            if r["Perlu Restock (Unit)"] > 0:
                st.warning(
                    f"**{r['Produk']} ({r['SKU']})** [{r['Klaster ML (K-Means)']}] → "
                    f"Perlu restock **{r['Perlu Restock (Unit)']} unit** "
                    f"| Estimasi biaya: **{r['Estimasi Biaya']}** "
                    f"*(Stok saat ini: {r['Stok Saat Ini']}, ROP: {r['ROP']}, Stok optimal: {r['Stok Optimal (Unit)']} unit)*"
                )
            else:
                st.error(
                    f"**{r['Produk']} ({r['SKU']})** [{r['Klaster ML (K-Means)']}] → "
                    f"Perlu restock, tetapi order **0 unit** "
                    f"*(Stok saat ini: {r['Stok Saat Ini']}, ROP: {r['ROP']}, Stok optimal: {r['Stok Optimal (Unit)']} unit — {r['Catatan Efisiensi']})*"
                )

    # Tabel Lengkap & Unduh Hasil
    col_tbl, col_dl = st.columns([3, 1])
    with col_tbl:
        st.subheader("Daftar Status & Rekomendasi Efisiensi Stok")
    tampil_df = hasil_df.drop(columns=["Estimasi Biaya_num"])
    with col_dl:
        st.download_button(
            label="Unduh Hasil (CSV)",
            data=tampil_df.to_csv(index=False).encode("utf-8"),
            file_name="rekomendasi_efisiensi_stok.csv",
            mime="text/csv",
            use_container_width=True
        )
    st.dataframe(tampil_df, use_container_width=True, hide_index=True)