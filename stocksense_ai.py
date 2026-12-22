import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="StockSense - Efisiensi Stok Retail (K-Means)",
    layout="wide"
)


# Format Rupiah titik-titik
def format_rupiah(angka):
    return f"Rp {int(round(angka)):,}".replace(",", ".")


# 1. TEMPLATE TABEL KOSONG UNTUK INPUT USER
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


# 2. SEGMENTASI & PRIORITAS SKU OTOMATIS (K-MEANS CLUSTERING)
def klaster_prioritas_sku(df, n_clusters=3):
    """
    Mengelompokkan SKU berdasarkan urgensi & dampak nilai stok menggunakan K-Means.
    Tidak memerlukan data historis—cukup membaca tabel input aktif.
    """
    hasil = df.copy()
    hasil["nilai_jual_harian"] = hasil["Rata-rata Jual/Hari"] * hasil["Harga Modal (Rp)"]
    hasil["skor_basi"] = np.where(
        hasil["Perishable"],
        1.0 / hasil["Masa Simpan (Hari)"],
        0.0
    )

    fitur = pd.DataFrame({
        "days_of_cover_log": np.log1p(hasil["days_of_cover"]),
        "avg_sales_log": np.log1p(hasil["Rata-rata Jual/Hari"]),
        "nilai_jual_log": np.log1p(hasil["nilai_jual_harian"]),
        "skor_basi": hasil["skor_basi"],
    })

    # Hindari kegagalan K-Means jika baris unik kurang dari jumlah klaster
    n_distinct = len(fitur.drop_duplicates())
    if n_distinct < 2:
        hasil["cluster_rank"] = 0
        hasil["Klaster Prioritas"] = "Prioritas 1 - Tunggal"
        info_klaster = (
            f"K-Means membutuhkan minimal 2 variasi data produk berbeda "
            f"(saat ini {n_distinct}). Semua SKU dikelompokkan dalam 1 prioritas."
        )
        return hasil, info_klaster, 1

    effective_k = min(n_clusters, n_distinct)
    info_klaster = None
    if effective_k < n_clusters:
        info_klaster = (
            f"Jumlah klaster disesuaikan otomatis dari {n_clusters} menjadi {effective_k} "
            f"karena variasi data produk berbeda saat ini berjumlah {n_distinct}."
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(fitur)

    kmeans = KMeans(
        n_clusters=effective_k,
        init="k-means++",
        n_init=10,
        random_state=42
    )
    raw_labels = kmeans.fit_predict(X_scaled)
    hasil["_raw_cluster"] = raw_labels

    # Urutkan klaster dari yang paling mendesak berdasarkan rata-rata z-score fitur
    # Kolom X_scaled: [days_of_cover_log, avg_sales_log, nilai_jual_log, skor_basi]
    skor_klaster = {}
    for cid in sorted(np.unique(raw_labels)):
        mask = (raw_labels == cid)
        mean_z = X_scaled[mask].mean(axis=0)
        urgensi = (-mean_z[0]) + (0.7 * mean_z[1]) + (0.8 * mean_z[2]) + (0.6 * mean_z[3])
        skor_klaster[cid] = urgensi

    ordered_ids = sorted(skor_klaster.keys(), key=lambda c: skor_klaster[c], reverse=True)

    label_map_dict = {
        2: ["Prioritas 1 - Kritis", "Prioritas 2 - Rendah"],
        3: ["Prioritas 1 - Kritis", "Prioritas 2 - Menengah", "Prioritas 3 - Rendah"],
        4: ["Prioritas 1 - Kritis", "Prioritas 2 - Tinggi", "Prioritas 3 - Menengah", "Prioritas 4 - Rendah"],
    }
    label_names = label_map_dict.get(
        effective_k,
        [f"Prioritas {i+1}" for i in range(effective_k)]
    )

    rank_map = {cid: rank for rank, cid in enumerate(ordered_ids)}
    name_map = {cid: label_names[rank] for rank, cid in enumerate(ordered_ids)}

    hasil["cluster_rank"] = hasil["_raw_cluster"].map(rank_map)
    hasil["Klaster Prioritas"] = hasil["_raw_cluster"].map(name_map)
    hasil = hasil.drop(columns=["_raw_cluster"])

    return hasil, info_klaster, effective_k


# 3. FUNGSI UTAMA: EFISIENSI STOK & HITUNG RESTOCK
def hitung_efisiensi_stok(
    input_df,
    lead_time,
    moq,
    shelf_capacity,
    total_budget,
    n_clusters=3
):
    df = input_df.copy()
    df = df.dropna(subset=["Produk"])
    df = df[df["Produk"].astype(str).str.strip() != ""]

    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), None

    df["SKU"] = df["SKU"].fillna("").astype(str)
    df["SKU"] = [s if s.strip() != "" else f"SKU-{i+1:03d}" for i, s in enumerate(df["SKU"])]
    df["Perishable"] = df["Perishable"].astype("boolean").fillna(False).astype(bool)
    df["Stok Saat Ini"] = pd.to_numeric(df["Stok Saat Ini"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["Harga Modal (Rp)"] = pd.to_numeric(df["Harga Modal (Rp)"], errors="coerce").fillna(0).clip(lower=100).astype(int)
    df["Masa Simpan (Hari)"] = pd.to_numeric(df["Masa Simpan (Hari)"], errors="coerce").fillna(0).clip(lower=1).astype(int)
    df["Rata-rata Jual/Hari"] = pd.to_numeric(df["Rata-rata Jual/Hari"], errors="coerce").fillna(0.0).clip(lower=0.1).astype(float)

    df["days_of_cover"] = df["Stok Saat Ini"] / df["Rata-rata Jual/Hari"]

    # Klaster prioritas dengan K-Means
    df, info_klaster, _ = klaster_prioritas_sku(df, n_clusters=n_clusters)

    # Prioritaskan alokasi anggaran berdasarkan peringkat klaster, lalu ketahanan stok terpendek
    df = df.sort_values(["cluster_rank", "days_of_cover"])

    rows = []
    sisa_anggaran = total_budget
    z_score = 1.65  # Service level 95%
    batas_rak = max(1, int(np.floor(shelf_capacity * 0.85)))

    for _, row in df.iterrows():
        avg_sales = float(row["Rata-rata Jual/Hari"])
        std = max(0.5, avg_sales * 0.20)
        stok = int(row["Stok Saat Ini"])
        harga = int(row["Harga Modal (Rp)"])
        perishable = bool(row["Perishable"])
        shelf_life = int(row["Masa Simpan (Hari)"])

        safety_stock = int(np.ceil(z_score * std * np.sqrt(lead_time)))
        rop = int(np.ceil((avg_sales * lead_time) + safety_stock))
        batas_perishable = max(1, int(np.floor(avg_sales * shelf_life)))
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
            target_stok = int(np.ceil(avg_sales * (lead_time + 3) + safety_stock))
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
                catatan.append("Sesuai klaster prioritas & semua aturan inventaris.")
        else:
            status = "Optimal"
            catatan.append(f"Stok aman di rentang optimal ({stok_optimal_str} unit), tidak perlu restock.")

        biaya = order_final * harga
        sisa_anggaran -= biaya

        rows.append({
            "SKU": row["SKU"],
            "Produk": row["Produk"],
            "Klaster Prioritas": row["Klaster Prioritas"],
            "cluster_rank": int(row["cluster_rank"]),
            "Perishable": "Ya" if perishable else "Tidak",
            "Stok Saat Ini": stok,
            "Rata-rata Jual/Hari": round(avg_sales, 1),
            "Days of Cover (Hari)": round(float(row["days_of_cover"]), 1),
            "Nilai Jual/Hari_num": float(row["nilai_jual_harian"]),
            "ROP": rop,
            "Stok Optimal (Unit)": stok_optimal_str,
            "Status Stok": status,
            "Perlu Restock (Unit)": order_final,
            "Estimasi Biaya_num": biaya,
            "Estimasi Biaya": format_rupiah(biaya),
            "Catatan Efisiensi": " ".join(catatan)
        })

    hasil_df = pd.DataFrame(rows)

    ringkasan_klaster = (
        hasil_df.groupby(["cluster_rank", "Klaster Prioritas"], as_index=False)
        .agg(
            Jumlah_SKU=("SKU", "count"),
            Rata_Days_of_Cover=("Days of Cover (Hari)", "mean"),
            Rata_Jual_per_Hari=("Rata-rata Jual/Hari", "mean"),
            Total_Nilai_Jual_Harian=("Nilai Jual/Hari_num", "sum"),
            SKU_Perlu_Restock=("Status Stok", lambda s: int((s == "Perlu Restock").sum())),
            Total_Biaya_Restock=("Estimasi Biaya_num", "sum"),
        )
        .sort_values("cluster_rank")
        .drop(columns=["cluster_rank"])
    )
    ringkasan_klaster["Rata_Days_of_Cover"] = ringkasan_klaster["Rata_Days_of_Cover"].round(1)
    ringkasan_klaster["Rata_Jual_per_Hari"] = ringkasan_klaster["Rata_Jual_per_Hari"].round(1)
    ringkasan_klaster["Total_Nilai_Jual_Harian"] = ringkasan_klaster["Total_Nilai_Jual_Harian"].apply(format_rupiah)
    ringkasan_klaster["Total_Biaya_Restock"] = ringkasan_klaster["Total_Biaya_Restock"].apply(format_rupiah)
    ringkasan_klaster = ringkasan_klaster.rename(columns={
        "Jumlah_SKU": "Jumlah SKU",
        "Rata_Days_of_Cover": "Rata-rata Days of Cover (Hari)",
        "Rata_Jual_per_Hari": "Rata-rata Jual/Hari",
        "Total_Nilai_Jual_Harian": "Total Nilai Jual/Hari",
        "SKU_Perlu_Restock": "SKU Perlu Restock",
        "Total_Biaya_Restock": "Alokasi Biaya Restock",
    })

    return hasil_df, ringkasan_klaster, info_klaster


# ANTARMUKA PENGGUNA (UI)
st.title("StockSense — Efisiensi Stok Retail")
st.caption("Prioritas SKU otomatis berbasis K-Means Clustering dan rekomendasi restock berdasarkan aturan inventaris.")

# SIDEBAR: PARAMETER INVENTARIS & K-MEANS
st.sidebar.header("Parameter Inventaris")

if "budget_str" not in st.session_state:
    st.session_state.budget_str = ""


def format_budget_input():
    digits = "".join(filter(str.isdigit, st.session_state.budget_str))
    st.session_state.budget_str = f"{int(digits):,}".replace(",", ".") if digits else ""


st.sidebar.text_input(
    "Total Anggaran Belanja (Rp)",
    key="budget_str",
    on_change=format_budget_input,
    placeholder="Contoh: 8.000.000",
    help="Ketik angka lalu tekan Enter (contoh: 8.000.000)"
)
total_budget = int("".join(filter(str.isdigit, st.session_state.budget_str)) or 0)
st.sidebar.caption(f"Anggaran aktif: **{format_rupiah(total_budget)}**")

lead_time = st.sidebar.slider("Lead Time Supplier (hari)", 1, 7, 2)
moq = st.sidebar.number_input("MOQ Supplier (unit)", min_value=1, max_value=50, value=1, step=1)
shelf_capacity = st.sidebar.number_input("Kapasitas Maksimal Rak / SKU", min_value=1, max_value=500, value=100, step=1)

st.sidebar.divider()
st.sidebar.header("Pengaturan K-Means Clustering")
n_clusters = st.sidebar.slider(
    "Jumlah Klaster Prioritas (K)",
    min_value=2,
    max_value=4,
    value=3,
    help="Mengelompokkan SKU berdasarkan Days of Cover, kecepatan jual, nilai jual harian, dan risiko masa simpan."
)

# BAGIAN 1: INPUT DATA PRODUK (MULAI KOSONG)
col_title, col_clear = st.columns([4, 1])
with col_title:
    st.subheader("Input Data Produk Anda")
with col_clear:
    if st.button("Kosongkan Tabel"):
        st.session_state["clear_counter"] = st.session_state.get("clear_counter", 0) + 1

st.caption(
    "Klik baris kosong bertanda **(+)** di tabel bawah untuk menambah produk. "
    "Masukkan beberapa produk berbeda agar K-Means dapat membentuk klaster prioritas."
)

editor_key = f"editor_kosong_{st.session_state.get('clear_counter', 0)}"
edited_df = st.data_editor(
    create_empty_table(),
    key=editor_key,
    num_rows="dynamic",
    width="stretch",
    hide_index=True,
    column_config={
        "SKU": st.column_config.TextColumn("SKU", help="Contoh: SKU-001"),
        "Produk": st.column_config.TextColumn("Nama Produk", required=True),
        "Perishable": st.column_config.CheckboxColumn("Mudah Rusak?", default=False),
        "Stok Saat Ini": st.column_config.NumberColumn("Stok Saat Ini (unit)", min_value=0, step=1, default=0),
        "Harga Modal (Rp)": st.column_config.NumberColumn("Harga Modal (Rp)", min_value=100, step=500, default=15000),
        "Masa Simpan (Hari)": st.column_config.NumberColumn("Masa Simpan (Hari)", min_value=1, step=1, default=30),
        "Rata-rata Jual/Hari": st.column_config.NumberColumn("Rata-rata Jual/Hari", min_value=0.1, step=0.5, default=10.0),
    }
)

# BAGIAN 2: HASIL EFISIENSI STOK & KLASTER PRIORITAS
hasil_df, ringkasan_klaster, info_klaster = hitung_efisiensi_stok(
    edited_df,
    lead_time,
    moq,
    shelf_capacity,
    total_budget,
    n_clusters=n_clusters
)

st.divider()

if hasil_df.empty:
    st.info(
        "Tabel masih kosong. Klik tombol **(+)** pada tabel di atas dan masukkan produk "
        "untuk melihat **klaster prioritas K-Means**, **jumlah restock yang dibutuhkan**, dan status efisiensi stok."
    )
else:
    if info_klaster:
        st.info(info_klaster)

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

    # Segmentasi Klaster K-Means
    st.subheader("Segmentasi Prioritas SKU (K-Means Clustering)")
    col_tbl, col_chart = st.columns([3, 2])
    with col_tbl:
        st.dataframe(ringkasan_klaster, width="stretch", hide_index=True)
        st.caption("Urutan alokasi anggaran mengikuti peringkat klaster di atas, lalu `Days of Cover` terpendek di tiap klaster.")
    with col_chart:
        chart_df = hasil_df[
            ["Produk", "Days of Cover (Hari)", "Rata-rata Jual/Hari", "Nilai Jual/Hari_num", "Klaster Prioritas"]
        ].rename(columns={"Nilai Jual/Hari_num": "Nilai Jual/Hari (Rp)"})
        st.scatter_chart(
            chart_df,
            x="Days of Cover (Hari)",
            y="Rata-rata Jual/Hari",
            color="Klaster Prioritas",
            size="Nilai Jual/Hari (Rp)",
            x_label="Days of Cover (Hari)",
            y_label="Rata-rata Jual/Hari (Unit)",
            width="stretch"
        )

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
                    f"**[{r['Klaster Prioritas']}] {r['Produk']} ({r['SKU']})** → Perlu restock **{r['Perlu Restock (Unit)']} unit** "
                    f"| Estimasi biaya: **{r['Estimasi Biaya']}** "
                    f"*(Stok saat ini: {r['Stok Saat Ini']}, ROP: {r['ROP']}, Stok optimal: {r['Stok Optimal (Unit)']} unit)*"
                )
            else:
                st.error(
                    f"**[{r['Klaster Prioritas']}] {r['Produk']} ({r['SKU']})** → Perlu restock, tetapi order **0 unit** "
                    f"*(Stok saat ini: {r['Stok Saat Ini']}, ROP: {r['ROP']}, Stok optimal: {r['Stok Optimal (Unit)']} unit — {r['Catatan Efisiensi']})*"
                )

    # Tabel Lengkap
    st.subheader("Daftar Status & Rekomendasi Efisiensi Stok")
    tampil_df = hasil_df.drop(columns=["cluster_rank", "Nilai Jual/Hari_num", "Estimasi Biaya_num"])
    st.dataframe(tampil_df, width="stretch", hide_index=True)
