import numpy as np
import pandas as pd
import streamlit as st
import lightgbm as lgb

st.set_page_config(
    page_title="StockSense AI - Efisiensi Stok Retail",
    layout="wide"
)

#Format Rupiah Titik titik
def format_rupiah(angka):
    return f"Rp {int(round(angka)):,}".replace(",", ".")



# 1. MESIN PREDIKSI LIGHTGBM (BERBASIS RATA-RATA JUAL/HARI)
@st.cache_resource
def load_lgbm_model():
    """
    Melatih model LightGBM untuk memperkirakan permintaan harian
    berdasarkan rata-rata penjualan harian, sifat perishable, promo,
    serta kondisi kalender (akhir pekan, gajian, libur, pasca-libur).
    """
    np.random.seed(42)
    n_samples = 4000

    # Sebaran seimbang untuk produk slow-moving (0.5-20/hari) & fast-moving (20-250/hari)
    avg_sales = np.concatenate([
        np.random.uniform(0.5, 20, n_samples // 2),
        np.random.uniform(20, 250, n_samples // 2)
    ])
    np.random.shuffle(avg_sales)

    perishable = np.random.randint(0, 2, n_samples)
    onpromotion = np.random.binomial(1, 0.25, n_samples)
    is_weekend = np.random.binomial(1, 2 / 7, n_samples)
    is_payday = np.random.binomial(1, 0.18, n_samples)
    is_holiday = np.random.binomial(1, 0.08, n_samples)
    is_post_holiday = np.where(is_holiday == 1, 0, np.random.binomial(1, 0.08, n_samples))

    multiplier = (
        1.0
        + 0.28 * is_weekend
        + 0.35 * is_payday
        + 0.45 * is_holiday
        + 0.30 * onpromotion
        - 0.25 * is_post_holiday
        - 0.05 * perishable * is_post_holiday
    )
    noise = np.random.normal(0, 0.05, n_samples)
    target_sales = np.maximum(0.1, avg_sales * (multiplier + noise))

    X = pd.DataFrame({
        "avg_sales": avg_sales,
        "perishable": perishable,
        "onpromotion": onpromotion,
        "is_weekend": is_weekend,
        "is_payday": is_payday,
        "is_holiday": is_holiday,
        "is_post_holiday": is_post_holiday
    })

    model = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )
    model.fit(X, target_sales)
    return model


# 2. TEMPLATE TABEL KOSONG UNTUK INPUT USER
def create_empty_table():
    return pd.DataFrame({
        "SKU": pd.Series(dtype="object"),
        "Produk": pd.Series(dtype="object"),
        "Perishable": pd.Series(dtype="bool"),
        "Stok Saat Ini": pd.Series(dtype="Int64"),
        "Harga Modal (Rp)": pd.Series(dtype="Int64"),
        "Masa Simpan (Hari)": pd.Series(dtype="Int64"),
        "Rata-rata Jual/Hari": pd.Series(dtype="float"),
        "Sedang Promo": pd.Series(dtype="bool"),
    })


# 3. FUNGSI UTAMA: EFISIENSI STOK & HITUNG RES
def hitung_efisiensi_stok(
    input_df,
    model,
    lead_time,
    moq,
    shelf_capacity,
    total_budget,
    is_weekend,
    is_payday,
    is_holiday,
    is_post_holiday
):
    df = input_df.copy()
    df = df.dropna(subset=["Produk"])
    df = df[df["Produk"].astype(str).str.strip() != ""]

    if df.empty:
        return pd.DataFrame()

    df["SKU"] = df["SKU"].fillna("").astype(str)
    df["SKU"] = [s if s.strip() != "" else f"SKU-{i+1:03d}" for i, s in enumerate(df["SKU"])]
    df["Perishable"] = df["Perishable"].fillna(False).astype(bool)
    df["Sedang Promo"] = df["Sedang Promo"].fillna(False).astype(bool)
    df["Stok Saat Ini"] = pd.to_numeric(df["Stok Saat Ini"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df["Harga Modal (Rp)"] = pd.to_numeric(df["Harga Modal (Rp)"], errors="coerce").fillna(15000).clip(lower=100).astype(int)
    df["Masa Simpan (Hari)"] = pd.to_numeric(df["Masa Simpan (Hari)"], errors="coerce").fillna(30).clip(lower=1).astype(int)
    df["Rata-rata Jual/Hari"] = pd.to_numeric(df["Rata-rata Jual/Hari"], errors="coerce").fillna(10.0).clip(lower=0.1).astype(float)

    # Prediksi permintaan harian otomatis dengan LightGBM
    X_pred = pd.DataFrame({
        "avg_sales": df["Rata-rata Jual/Hari"].values,
        "perishable": df["Perishable"].astype(int).values,
        "onpromotion": df["Sedang Promo"].astype(int).values,
        "is_weekend": int(is_weekend),
        "is_payday": int(is_payday),
        "is_holiday": int(is_holiday),
        "is_post_holiday": int(is_post_holiday),
    })
    df["Prediksi_LGBM"] = np.maximum(0.1, model.predict(X_pred)).round(1)

    df["days_of_cover"] = df["Stok Saat Ini"] / df["Prediksi_LGBM"]
    df = df.sort_values("days_of_cover")

    rows = []
    sisa_anggaran = total_budget
    z_score = 1.65  # Service level 95%
    batas_rak = max(1, int(np.floor(shelf_capacity * 0.85)))

    for _, row in df.iterrows():
        pred = float(row["Prediksi_LGBM"])
        std = max(0.5, pred * 0.20)
        stok = int(row["Stok Saat Ini"])
        harga = int(row["Harga Modal (Rp)"])
        perishable = bool(row["Perishable"])
        shelf_life = int(row["Masa Simpan (Hari)"])

        safety_stock = int(np.ceil(z_score * std * np.sqrt(lead_time)))
        rop = int(np.ceil((pred * lead_time) + safety_stock))
        batas_perishable = max(1, int(np.floor(pred * shelf_life)))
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
            target_stok = int(np.ceil(pred * (lead_time + 3) + safety_stock))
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
                catatan.append("Sesuai prediksi LightGBM & semua aturan inventaris.")
        else:
            status = "Optimal"
            catatan.append(f"Stok aman di rentang optimal ({stok_optimal_str} unit), tidak perlu restock.")

        biaya = order_final * harga
        sisa_anggaran -= biaya

        rows.append({
            "SKU": row["SKU"],
            "Produk": row["Produk"],
            "Perishable": "Ya" if perishable else "Tidak",
            "Stok Saat Ini": stok,
            "Rata-rata Jual/Hari": round(float(row["Rata-rata Jual/Hari"]), 1),
            "Prediksi/Hari (LightGBM)": pred,
            "ROP": rop,
            "Stok Optimal (Unit)": stok_optimal_str,
            "Status Stok": status,
            "Perlu Restock (Unit)": order_final,
            "Estimasi Biaya_num": biaya,
            "Estimasi Biaya": format_rupiah(biaya),
            "Catatan Efisiensi": " ".join(catatan)
        })

    return pd.DataFrame(rows)


# ANTARMUKA PENGGUNA (UI)
st.title("StockSense AI — Efisiensi Stok Retail")
st.caption("Prediksi permintaan harian berbasis LightGBM dan rekomendasi jumlah restock otomatis.")

model = load_lgbm_model()

#IDEBAR: PARAMETER INVENTARIS & KONDISI KALENDER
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
shelf_capacity = st.sidebar.number_input("Kapasitas Maksimal Rak / SKU", min_value=1, max_value=500, value=1, step=1)

st.sidebar.divider()
st.sidebar.header("Kondisi Kalender (Input LightGBM)")
is_weekend = st.sidebar.checkbox("Akhir Pekan (Sabtu/Minggu)", value=False)
is_payday = st.sidebar.checkbox("Tanggal Gajian (Tgl 15 / Akhir Bulan)", value=False)
is_holiday = st.sidebar.checkbox("Hari Libur Nasional", value=False)
is_post_holiday = st.sidebar.checkbox("Pasca-Libur (H+1 Libur)", value=False)

# BAGIAN 1: INPUT DATA PRODUK (MULAI KOSONG)
col_title, col_clear = st.columns([4, 1])
with col_title:
    st.subheader("Input Data Produk Anda")
with col_clear:
    if st.button("Kosongkan Tabel"):
        st.session_state["clear_counter"] = st.session_state.get("clear_counter", 0) + 1

st.caption("Klik baris kosong bertanda **(+)** di tabel bawah untuk menambah produk. LightGBM otomatis memprediksi permintaan harian dan menghitung jumlah restock yang diperlukan.")

editor_key = f"editor_kosong_{st.session_state.get('clear_counter', 0)}"
edited_df = st.data_editor(
    create_empty_table(),
    key=editor_key,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    column_config={
        "SKU": st.column_config.TextColumn("SKU", help="Contoh: SKU-001"),
        "Produk": st.column_config.TextColumn("Nama Produk", required=True),
        "Perishable": st.column_config.CheckboxColumn("Mudah Rusak?", default=False),
        "Stok Saat Ini": st.column_config.NumberColumn("Stok Saat Ini (unit)", min_value=0, step=1, default=0),
        "Harga Modal (Rp)": st.column_config.NumberColumn("Harga Modal (Rp)", min_value=100, step=500, default=0),
        "Masa Simpan (Hari)": st.column_config.NumberColumn("Masa Simpan (Hari)", min_value=1, step=1, default=0),
        "Rata-rata Jual/Hari": st.column_config.NumberColumn("Rata-rata Jual/Hari", min_value=0.1, step=0.5, default=0.0),
        "Sedang Promo": st.column_config.CheckboxColumn("Sedang Promo?", default=False),
    }
)

# BAGIAN 2: HASIL EFISIENSI STOK & RINGKASAN RESTOCK
hasil_df = hitung_efisiensi_stok(
    edited_df,
    model,
    lead_time,
    moq,
    shelf_capacity,
    total_budget,
    is_weekend,
    is_payday,
    is_holiday,
    is_post_holiday
)

st.divider()

if hasil_df.empty:
    st.info("Tabel masih kosong. Klik tombol **(+)** pada tabel di atas dan masukkan minimal 1 produk untuk melihat **jumlah restock yang dibutuhkan** dan daftar status efisiensi stok.")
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
                    f"**{r['Produk']} ({r['SKU']})** → Perlu restock **{r['Perlu Restock (Unit)']} unit** "
                    f"| Estimasi biaya: **{r['Estimasi Biaya']}** "
                    f"*(Stok saat ini: {r['Stok Saat Ini']}, ROP: {r['ROP']}, Stok optimal: {r['Stok Optimal (Unit)']} unit)*"
                )
            else:
                st.error(
                    f"**{r['Produk']} ({r['SKU']})** → Perlu restock, tetapi order **0 unit** "
                    f"*(Stok saat ini: {r['Stok Saat Ini']}, ROP: {r['ROP']}, Stok optimal: {r['Stok Optimal (Unit)']} unit — {r['Catatan Efisiensi']})*"
                )

    # Tabel Lengkap
    st.subheader("Daftar Status & Rekomendasi Efisiensi Stok")
    tampil_df = hasil_df.drop(columns=["Estimasi Biaya_num"])
    st.dataframe(tampil_df, use_container_width=True, hide_index=True)