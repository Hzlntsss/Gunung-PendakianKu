from flask import Flask, render_template, request, redirect, url_for, flash
from openpyxl import load_workbook
from openpyxl.styles import numbers
import os, glob
import pandas as pd
import numpy as np
import pickle
import joblib
import base64
import matplotlib
matplotlib.use('Agg')
from io import BytesIO
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from datetime import datetime
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

app = Flask(__name__)
app.secret_key = "supersecretkey"

# === Path dasar ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# === Daftar Stasiun dan Variabel ===
stasiun_list = [
    "Stasiun Geofisika Bandung",
    "Stasiun Geofisika Banjarnegara",
    "Stasiun Geofisika Malang",
    "Stasiun Geofisika Nganjuk",
    "Stasiun Geofisika Pasuruan",
    "Stasiun Geofisika Sleman",
    "Stasiun Klimatologi Jawa Barat",
    "Stasiun Klimatologi Jawa Tengah",
    "Stasiun Meteorologi Banyuwangi",
    "Stasiun Meteorologi Citeko",
    "Stasiun Meteorologi Dhoho",
    "Stasiun Meteorologi Kertajati",
    "Stasiun Meteorologi Maritim Serang",
    "Stasiun Meteorologi Maritim Tegal"
]

cols_to_lag = ['TN', 'TX', 'TAVG', 'RH_AVG', 'RR', 'SS', 'FF_X', 'FF_AVG']

# === Fungsi kelayakan sederhana ===
def kelayakan(var, val):
    if var == 'TN': return val > 8
    elif var == 'TX': return val < 35
    elif var == 'TAVG': return 10 < val < 30
    elif var == 'RH_AVG': return 40 <= val <= 90
    elif var == 'RR': return val < 50
    elif var == 'SS': return val > 1.5
    elif var == 'FF_X': return (val * 3.6) < 20
    elif var == 'FF_AVG': return (val * 3.6) < 10
    return False

import glob

all_data = {}
for stasiun in stasiun_list:
    pattern = os.path.join(DATA_DIR, f"{stasiun}*.xlsx")  # bisa tanpa tanggal atau versi lain
    matching_files = glob.glob(pattern)

    if not matching_files:
        continue  # lewati kalau tidak ada file cocok

    # Ambil file terbaru (kalau ada beberapa versi)
    file_path = sorted(matching_files)[-1]
    print(f"📄 Memuat data: {os.path.basename(file_path)}")

    try:
        df = pd.read_excel(file_path)
        if 'Tanggal' in df.columns:
            df['Tanggal'] = pd.to_datetime(df['Tanggal'])
            df = df.sort_values('Tanggal').reset_index(drop=True)
            all_data[stasiun] = df
    except Exception as e:
        print(f"⚠️ Gagal memuat {file_path}: {e}")

# === Preload semua model & scaler ===
all_models = {}
for stasiun in stasiun_list:
    all_models[stasiun] = {}
    for target in cols_to_lag:
        base_name = stasiun.replace(" ", "_") + f"_{target}"
        svr_path = os.path.join(MODEL_DIR, f"{base_name}_svr.pkl")
        xgb_path = os.path.join(MODEL_DIR, f"{base_name}_xgb.pkl")
        scalerX_path = os.path.join(MODEL_DIR, f"{base_name}_scalerX.pkl")
        scalerY_path = os.path.join(MODEL_DIR, f"{base_name}_scalerY.pkl")
        columns_path = os.path.join(MODEL_DIR, f"{base_name}_scalerX_columns.pkl")
        metrics_path = os.path.join(MODEL_DIR, f"{base_name}_metrics.pkl")

        if all(os.path.exists(p) for p in [svr_path, xgb_path, scalerX_path, scalerY_path, columns_path, metrics_path]):
            all_models[stasiun][target] = {
                "svr": joblib.load(svr_path),
                "xgb": joblib.load(xgb_path),
                "scalerX": joblib.load(scalerX_path),
                "scalerY": joblib.load(scalerY_path),
                "columns": joblib.load(columns_path),
                "metrics": joblib.load(metrics_path)
            }

# === Fungsi pembuat grafik perbandingan ===
def generate_comparison_plots(stasiun):
    plots = []
    if stasiun not in all_data or stasiun not in all_models:
        return []

    df = all_data[stasiun].copy()
    df_copy = df.copy()
    lag_days = 7
    window = 30

    # Buat fitur lag/rolling/diff
    for col in cols_to_lag:
        for lag in range(1, lag_days+1):
            df_copy[f'{col}_lag{lag}'] = df_copy[col].shift(lag)
        df_copy[f'{col}_rollmean{window}'] = df_copy[col].shift(1).rolling(window).mean()
        df_copy[f'{col}_diff1'] = df_copy[col].diff(1)
    df_copy = df_copy.dropna().reset_index(drop=True)
    train_end = pd.to_datetime("2024-12-31")
    df_test = df_copy[df_copy["Tanggal"] > train_end]

    for target in cols_to_lag:
        if target not in all_models[stasiun]:
            continue
        model_info = all_models[stasiun][target]
        
        X_test = df_test.drop(columns=['Tanggal', target])
        y_true = df_test[target].values
        dates = df_test["Tanggal"].values
        
        X_scaled = model_info["scalerX"].transform(X_test)
        
        y_pred_svr = model_info["scalerY"].inverse_transform(
            model_info["svr"].predict(X_scaled).reshape(-1,1)
        ).ravel()

        y_pred_xgb = model_info["scalerY"].inverse_transform(
            model_info["xgb"].predict(X_scaled).reshape(-1,1)
        ).ravel()

        r2_svr = model_info["metrics"]["r2_svr"]
        r2_xgb = model_info["metrics"]["r2_xgb"]

        # === Plot SVR (Data uji saja) ===
        fig, ax = plt.subplots(figsize=(6,3))

        # Garis aktual lebih tebal
        ax.plot(dates, y_true, label='Aktual (Test)', color='black', linewidth=2)

        # Garis model dibuat dashed + sedikit transparan + marker
        ax.plot(
            dates, y_pred_svr, 
            label=f'SVR (R²={r2_svr:.3f})',
            color='orange',
            linewidth=1.5,
            linestyle='--',
            alpha=0.9,
            marker='o',
            markersize=2
        )

        ax.set_title(f"{target} - SVR (Data Uji)")
        ax.legend()
        ax.grid(True)

        buf = BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        plot_svr = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()

        # === Plot XGBoost (Data uji saja) ===
        fig, ax = plt.subplots(figsize=(6,3))

        ax.plot(dates, y_true, label='Aktual (Test)', color='black', linewidth=2)

        ax.plot(
            dates, y_pred_xgb,
            label=f'XGB (R²={r2_xgb:.3f})',
            color='green',
            linewidth=1.5,
            linestyle='--',
            alpha=0.9,
            marker='o',
            markersize=2
        )

        ax.set_title(f"{target} - XGBoost (Data Uji)")
        ax.legend()
        ax.grid(True)

        buf = BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        plot_xgb = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()

        plots.append({
            "target": target,
            "svr_plot": plot_svr,
            "xgb_plot": plot_xgb,
            "r2_svr": r2_svr,
            "r2_xgb": r2_xgb
        })

    return plots

# === ROUTES ===
@app.template_filter('datetimeformat')
def datetimeformat(value):
    if not value:
        return ""
    try:
        date_obj = datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return value
    bulan = [
        "Januari", "Februari", "Maret", "April", "Mei", "Juni",
        "Juli", "Agustus", "September", "Oktober", "November", "Desember"
    ]
    return f"{date_obj.day} {bulan[date_obj.month - 1]} {date_obj.year}"


@app.route('/')
def home():
    today = datetime.today().strftime('%Y-%m-%d')
    return render_template('home.html', stasiun_list=stasiun_list, today=today)


@app.route('/gunungbromo')
def gunungbromo_page():
    return render_template('gunungbromo.html')

@app.route('/gunungciremai')
def gunungciremai_page():
    return render_template('gunungciremai.html')

@app.route('/gununggede')
def gununggede_page():
    return render_template('gununggede.html')

@app.route('/gunungijen')
def gunungijen_page():
    return render_template('gunungijen.html')

@app.route('/gunungkelud')
def gunungkelud_page():
    return render_template('gunungkelud.html')

@app.route('/gunungmerapi')
def gunungmerapi_page():
    return render_template('gunungmerapi.html')


@app.route('/gunungpapandayan')
def gunungpapandayan_page():
    return render_template('gunungpapandayan.html')

@app.route('/gunungprau')
def gunungprau_page():
    return render_template('gunungprau.html')

@app.route('/gunungpulosari')
def gunungpulosari_page():
    return render_template('gunungpulosari.html')

@app.route('/gunungsalak')
def gunungsalak_page():
    return render_template('gunungsalak.html')

@app.route('/gunungsemeru')
def gunungsemeru_page():
    return render_template('gunungsemeru.html')

@app.route('/gunungslamet')
def gunungslamet_page():
    return render_template('gunungslamet.html')

@app.route('/gunungungaran')
def gunungungaran_page():
    return render_template('gunungungaran.html')

@app.route('/gunungwilis')
def gunungwilis_page():
    return render_template('gunungwilis.html')

@app.route("/stasiun/<nama_stasiun>")
def detail_stasiun(nama_stasiun):
    nama = nama_stasiun.capitalize()
    return render_template(f"{nama_stasiun}.html", stasiun_nama=nama)


@app.route('/perbandingan', methods=['GET', 'POST'])
def perbandingan():
    selected_stasiun = None
    plots = []
    if request.method == "POST":
        selected_stasiun = request.form["stasiun"]
        plots = generate_comparison_plots(selected_stasiun)
    return render_template("perbandingan.html",
                           stasiun_list=stasiun_list,
                           selected_stasiun=selected_stasiun,
                           plots=plots)

@app.route('/prediksi', methods=['GET', 'POST'])
def prediksi():
    result = None
    selected_stasiun = None
    selected_date = None
    today = datetime.today().strftime('%Y-%m-%d')
    lag_days = 7
    window = 30
    max_days = 30
    LIMITS = {
        "TN": (-5, 30),
        "TX": (10, 40),
        "TAVG": (5, 35),
        "RH_AVG": (0, 100),
        "RR": (0, 100),
        "SS": (0, 12),
        "FF_X": (0, 15),
        "FF_AVG": (0, 10)
    }

    if request.method == 'POST':
        selected_stasiun = request.form['stasiun']
        selected_date = request.form['tanggal']

        # --- KONVERSI tanggal_input menjadi datetime.date ---
        tanggal_input = pd.to_datetime(selected_date).date()

        if selected_stasiun not in all_data or selected_stasiun not in all_models:
            result = {"error": "Data atau model stasiun tidak tersedia."}
        else:
            df = all_data[selected_stasiun].copy()
            
            # --- pastikan kolom 'Tanggal' di df juga datetime.date ---
            df['Tanggal'] = pd.to_datetime(df['Tanggal']).dt.date
            temp_df = df.copy()
            last_date = temp_df['Tanggal'].iloc[-1]

            # inisialisasi pred_day supaya tidak error
            pred_day = {var: {"svr": None, "xgb": None} for var in cols_to_lag}

            if tanggal_input <= last_date:
                # Tanggal masih ada di dataset → ambil data aktual
                row = df[df['Tanggal'] == tanggal_input]
                if row.empty:
                    # cari baris terakhir sebelum tanggal_input
                    prev = df[df['Tanggal'] < tanggal_input]
                    if prev.empty:
                        row = df.iloc[-1:]
                    else:
                        row = prev.iloc[-1:]
                else:
                    row = row.iloc[[0]]

                for var in cols_to_lag:
                    val = row.iloc[0][var]
                    val = 0 if pd.isna(val) else val
                    pred_day[var] = {"svr": round(val, 2), "xgb": round(val, 2)}
            else:
                # Tanggal di luar dataset → lakukan prediksi berulang
                n_days = min(max((tanggal_input - last_date).days, 0), max_days)
                
                temp_df_svr = temp_df.copy()
                temp_df_xgb = temp_df.copy()

                for day in range(1, n_days + 1):
                    current_date = last_date + pd.Timedelta(days=day)
                    this_pred = {}

                    for target in cols_to_lag:
                        if target not in all_models[selected_stasiun]:
                            this_pred[target] = {"svr": None, "xgb": None}
                            continue

                        model_info = all_models[selected_stasiun][target]

                        # === Prediksi SVR ===
                        input_features_svr = {}
                        for col in cols_to_lag:
                            for lag in range(1, lag_days + 1):
                                input_features_svr[f'{col}_lag{lag}'] = (
                                    temp_df_svr[col].iloc[-lag] if len(temp_df_svr[col]) >= lag else 0.0
                                )
                            input_features_svr[f'{col}_rollmean{window}'] = (
                                temp_df_svr[col].iloc[-window:].mean() if len(temp_df_svr[col]) >= window else temp_df_svr[col].mean()
                            )
                            input_features_svr[f'{col}_diff1'] = (
                                temp_df_svr[col].iloc[-1] - temp_df_svr[col].iloc[-2] if len(temp_df_svr[col]) >= 2 else 0.0
                            )

                        X_input_svr = pd.DataFrame([input_features_svr]).reindex(columns=model_info["columns"], fill_value=0)
                        X_scaled_svr = model_info["scalerX"].transform(X_input_svr)
                        y_pred_svr = model_info["scalerY"].inverse_transform(
                            model_info["svr"].predict(X_scaled_svr).reshape(-1, 1)
                        ).ravel()[0]

                        # === Prediksi XGBoost ===
                        input_features_xgb = {}
                        for col in cols_to_lag:
                            for lag in range(1, lag_days + 1):
                                input_features_xgb[f'{col}_lag{lag}'] = (
                                    temp_df_xgb[col].iloc[-lag] if len(temp_df_xgb[col]) >= lag else 0.0
                                )
                            input_features_xgb[f'{col}_rollmean{window}'] = (
                                temp_df_xgb[col].iloc[-window:].mean() if len(temp_df_xgb[col]) >= window else temp_df_xgb[col].mean()
                            )
                            input_features_xgb[f'{col}_diff1'] = (
                                temp_df_xgb[col].iloc[-1] - temp_df_xgb[col].iloc[-2] if len(temp_df_xgb[col]) >= 2 else 0.0
                            )

                        X_input_xgb = pd.DataFrame([input_features_xgb]).reindex(columns=model_info["columns"], fill_value=0)
                        X_scaled_xgb = model_info["scalerX"].transform(X_input_xgb)
                        y_pred_xgb = model_info["scalerY"].inverse_transform(
                            model_info["xgb"].predict(X_scaled_xgb).reshape(-1, 1)
                        ).ravel()[0]
                        
                        low, high = LIMITS.get(target, (None, None))
                        if low is not None and high is not None:
                            y_pred_svr = np.clip(y_pred_svr, low, high)
                            y_pred_xgb = np.clip(y_pred_xgb, low, high)

                        this_pred[target] = {
                            "svr": max(0, round(y_pred_svr, 2)),
                            "xgb": max(0, round(y_pred_xgb, 2))
                        }
                    if this_pred["TN"]["svr"] > this_pred["TX"]["svr"]:
                        this_pred["TN"]["svr"], this_pred["TX"]["svr"] = this_pred["TX"]["svr"], this_pred["TN"]["svr"]
                    if this_pred["TN"]["xgb"] > this_pred["TX"]["xgb"]:
                        this_pred["TN"]["xgb"], this_pred["TX"]["xgb"] = this_pred["TX"]["xgb"], this_pred["TN"]["xgb"]

                    # === Update kedua dataframe secara independen ===
                    new_row_svr = temp_df_svr.iloc[-1:].copy()
                    new_row_svr['Tanggal'] = current_date
                    for col in cols_to_lag:
                        new_row_svr[col] = this_pred[col]["svr"]
                    temp_df_svr = pd.concat([temp_df_svr, new_row_svr], ignore_index=True)

                    new_row_xgb = temp_df_xgb.iloc[-1:].copy()
                    new_row_xgb['Tanggal'] = current_date
                    for col in cols_to_lag:
                        new_row_xgb[col] = this_pred[col]["xgb"]
                    temp_df_xgb = pd.concat([temp_df_xgb, new_row_xgb], ignore_index=True)

                    pred_day = this_pred
            
            result = pred_day

    return render_template(
        'prediksi.html',
        stasiun_list=stasiun_list,
        result=result,
        selected_stasiun=selected_stasiun,
        selected_date=selected_date,
        today=today
    )

@app.route('/peringkat', methods=['GET', 'POST'])
def peringkat():
    selected_date = None
    ranking_svr = []
    ranking_xgb = []
    today = datetime.today().strftime('%Y-%m-%d')

    lag_days = 7
    window = 30
    max_days = 30
    LIMITS = {
        "TN": (-5, 30),
        "TX": (10, 40),
        "TAVG": (5, 35),
        "RH_AVG": (0, 100),
        "RR": (0, 100),
        "SS": (0, 12),
        "FF_X": (0, 15),
        "FF_AVG": (0, 10)
    }

    if request.method == 'POST':
        selected_date = request.form['tanggal']
        tanggal_input = pd.to_datetime(selected_date)
        ranking = []

        for stasiun in stasiun_list:
            if stasiun not in all_data or stasiun not in all_models:
                continue

            df = all_data[stasiun].copy()
            last_date = last_date = pd.to_datetime(df['Tanggal'].iloc[-1])

            pred_day = {var: {"svr": None, "xgb": None} for var in cols_to_lag}

            # === 1️⃣ Ambil data aktual bila tersedia ===
            if tanggal_input <= last_date:
                row = df[df['Tanggal'] == tanggal_input]
                if row.empty:
                    row = df[df['Tanggal'] < tanggal_input].iloc[[-1]] if not df[df['Tanggal'] < tanggal_input].empty else df.iloc[[-1]]
                for var in cols_to_lag:
                    val = row.iloc[0][var]
                    val = 0 if pd.isna(val) else val
                    pred_day[var] = {"svr": max(0, round(val, 2)), "xgb": max(0, round(val, 2))}

            # === 2️⃣ Prediksi berantai jika tanggal di luar data ===
            else:
                n_days = min((tanggal_input - last_date).days, max_days)
                temp_df_svr = df.copy()
                temp_df_xgb = df.copy()

                for day in range(1, n_days + 1):
                    current_date = last_date + pd.Timedelta(days=day)
                    this_pred = {}

                    for target in cols_to_lag:
                        model_info = all_models[stasiun].get(target)
                        if model_info is None:
                            this_pred[target] = {"svr": None, "xgb": None}
                            continue

                        # ===== Prediksi SVR =====
                        input_features_svr = {}
                        for col in cols_to_lag:
                            for lag in range(1, lag_days + 1):
                                input_features_svr[f"{col}_lag{lag}"] = (
                                    temp_df_svr[col].iloc[-lag] if len(temp_df_svr) >= lag else 0.0
                                )
                            input_features_svr[f"{col}_rollmean{window}"] = (
                                temp_df_svr[col].iloc[-window:].mean() if len(temp_df_svr) >= window else temp_df_svr[col].mean()
                            )
                            input_features_svr[f"{col}_diff1"] = (
                                temp_df_svr[col].iloc[-1] - temp_df_svr[col].iloc[-2] if len(temp_df_svr) >= 2 else 0.0
                            )

                        X_input_svr = pd.DataFrame([input_features_svr]).reindex(columns=model_info["columns"], fill_value=0)
                        X_scaled_svr = model_info["scalerX"].transform(X_input_svr)
                        y_pred_svr = model_info["scalerY"].inverse_transform(
                            model_info["svr"].predict(X_scaled_svr).reshape(-1, 1)
                        ).ravel()[0]

                        # ===== Prediksi XGBoost =====
                        input_features_xgb = {}
                        for col in cols_to_lag:
                            for lag in range(1, lag_days + 1):
                                input_features_xgb[f"{col}_lag{lag}"] = (
                                    temp_df_xgb[col].iloc[-lag] if len(temp_df_xgb) >= lag else 0.0
                                )
                            input_features_xgb[f"{col}_rollmean{window}"] = (
                                temp_df_xgb[col].iloc[-window:].mean() if len(temp_df_xgb) >= window else temp_df_xgb[col].mean()
                            )
                            input_features_xgb[f"{col}_diff1"] = (
                                temp_df_xgb[col].iloc[-1] - temp_df_xgb[col].iloc[-2] if len(temp_df_xgb) >= 2 else 0.0
                            )

                        X_input_xgb = pd.DataFrame([input_features_xgb]).reindex(columns=model_info["columns"], fill_value=0)
                        X_scaled_xgb = model_info["scalerX"].transform(X_input_xgb)
                        y_pred_xgb = model_info["scalerY"].inverse_transform(
                            model_info["xgb"].predict(X_scaled_xgb).reshape(-1, 1)
                        ).ravel()[0]

                        low, high = LIMITS.get(target, (None, None))
                        if low is not None and high is not None:
                            y_pred_svr = np.clip(y_pred_svr, low, high)
                            y_pred_xgb = np.clip(y_pred_xgb, low, high)

                        this_pred[target] = {
                            "svr": max(0, round(y_pred_svr, 2)),
                            "xgb": max(0, round(y_pred_xgb, 2))
                        }
                    if this_pred["TN"]["svr"] > this_pred["TX"]["svr"]:
                        this_pred["TN"]["svr"], this_pred["TX"]["svr"] = this_pred["TX"]["svr"], this_pred["TN"]["svr"]
                    if this_pred["TN"]["xgb"] > this_pred["TX"]["xgb"]:
                        this_pred["TN"]["xgb"], this_pred["TX"]["xgb"] = this_pred["TX"]["xgb"], this_pred["TN"]["xgb"]

                    # Update dua jalur prediksi terpisah
                    new_row_svr = temp_df_svr.iloc[[-1]].copy()
                    new_row_svr["Tanggal"] = current_date
                    for col in cols_to_lag:
                        new_row_svr[col] = this_pred[col]["svr"]
                    temp_df_svr = pd.concat([temp_df_svr, new_row_svr], ignore_index=True)

                    new_row_xgb = temp_df_xgb.iloc[[-1]].copy()
                    new_row_xgb["Tanggal"] = current_date
                    for col in cols_to_lag:
                        new_row_xgb[col] = this_pred[col]["xgb"]
                    temp_df_xgb = pd.concat([temp_df_xgb, new_row_xgb], ignore_index=True)

                    pred_day = this_pred

            # Bersihkan nilai sebelum kelayakan
            for var in cols_to_lag:
                for model in ["svr", "xgb"]:
                    val = pred_day[var][model]
                    if val is None or pd.isna(val):
                        pred_day[var][model] = 0
                    if val < 0:
                        pred_day[var][model] = 0

            # Hitung skor kelayakan
            skor_svr = sum(kelayakan(var, pred_day[var]["svr"]) for var in cols_to_lag)
            skor_xgb = sum(kelayakan(var, pred_day[var]["xgb"]) for var in cols_to_lag)

            rr_svr = pred_day["RR"]["svr"]
            rr_xgb = pred_day["RR"]["xgb"]

            ranking.append({
                "stasiun": stasiun,
                "svr": skor_svr,
                "xgb": skor_xgb,
                "rr_svr": rr_svr,
                "rr_xgb": rr_xgb
            })

        # urutin
        ranking_svr = sorted(ranking, key=lambda x: (-x["svr"], x["rr_svr"]))
        ranking_xgb = sorted(ranking, key=lambda x: (-x["xgb"], x["rr_xgb"]))

    return render_template(
        "peringkat.html",
        stasiun_list=stasiun_list,
        selected_date=selected_date,
        ranking_svr=ranking_svr,
        ranking_xgb=ranking_xgb,
        today=today
    )

@app.route('/rekomendasi', methods=['GET', 'POST'])
def rekomendasi():
    result = None
    rekomendasi_lain = []
    selected_stasiun = None
    selected_date = None
    today = datetime.today().strftime('%Y-%m-%d')
    lag_days = 7
    window = 30
    max_days = 30
    LIMITS = {
        "TN": (-5, 30),
        "TX": (10, 40),
        "TAVG": (5, 35),
        "RH_AVG": (0, 100),
        "RR": (0, 100),
        "SS": (0, 12),
        "FF_X": (0, 15),
        "FF_AVG": (0, 10)
    }

    if request.method == 'POST':
        selected_stasiun = request.form['stasiun']
        selected_date = request.form['tanggal']
        tanggal_input = pd.to_datetime(selected_date)

        # === Cek ketersediaan data & model ===
        if selected_stasiun not in all_data or selected_stasiun not in all_models:
            result = {"error": "Data atau model untuk ini tidak tersedia."}
        else:
            df = all_data[selected_stasiun].copy()
            temp_df_svr = df.copy()
            temp_df_xgb = df.copy()
            last_date = pd.to_datetime(df['Tanggal'].iloc[-1])
            pred_day = {var: {"svr": None, "xgb": None} for var in cols_to_lag}

            # === Ambil data aktual atau prediksi ===
            if tanggal_input <= last_date:
                row = df[df['Tanggal'] == tanggal_input]
                if row.empty:
                    prev = df[df['Tanggal'] < tanggal_input]
                    row = prev.iloc[-1:] if not prev.empty else df.iloc[-1:]
                else:
                    row = row.iloc[[0]]

                for var in cols_to_lag:
                    val = row.iloc[0][var]
                    val = 0 if pd.isna(val) else val
                    pred_day[var] = {"svr": round(val, 2), "xgb": round(val, 2)}

            else:
                # === Prediksi multi-hari ===
                n_days = min(max((tanggal_input - last_date).days, 0), max_days)

                for day in range(1, n_days + 1):
                    current_date = last_date + pd.Timedelta(days=day)
                    this_pred = {}

                    for target in cols_to_lag:
                        model_info = all_models[selected_stasiun].get(target)
                        if model_info is None:
                            this_pred[target] = {"svr": None, "xgb": None}
                            continue

                        # === Prediksi SVR ===
                        input_features_svr = {}
                        for col in cols_to_lag:
                            for lag in range(1, lag_days + 1):
                                input_features_svr[f'{col}_lag{lag}'] = (
                                    temp_df_svr[col].iloc[-lag] if len(temp_df_svr[col]) >= lag else 0.0
                                )
                            input_features_svr[f'{col}_rollmean{window}'] = (
                                temp_df_svr[col].iloc[-window:].mean()
                                if len(temp_df_svr[col]) >= window else temp_df_svr[col].mean()
                            )
                            input_features_svr[f'{col}_diff1'] = (
                                temp_df_svr[col].iloc[-1] - temp_df_svr[col].iloc[-2]
                                if len(temp_df_svr[col]) >= 2 else 0.0
                            )

                        X_input_svr = pd.DataFrame([input_features_svr]).reindex(columns=model_info["columns"], fill_value=0)
                        X_scaled_svr = model_info["scalerX"].transform(X_input_svr)
                        y_pred_svr = model_info["scalerY"].inverse_transform(
                            model_info["svr"].predict(X_scaled_svr).reshape(-1, 1)
                        ).ravel()[0]

                        # === Prediksi XGBoost ===
                        input_features_xgb = {}
                        for col in cols_to_lag:
                            for lag in range(1, lag_days + 1):
                                input_features_xgb[f'{col}_lag{lag}'] = (
                                    temp_df_xgb[col].iloc[-lag] if len(temp_df_xgb[col]) >= lag else 0.0
                                )
                            input_features_xgb[f'{col}_rollmean{window}'] = (
                                temp_df_xgb[col].iloc[-window:].mean()
                                if len(temp_df_xgb[col]) >= window else temp_df_xgb[col].mean()
                            )
                            input_features_xgb[f'{col}_diff1'] = (
                                temp_df_xgb[col].iloc[-1] - temp_df_xgb[col].iloc[-2]
                                if len(temp_df_xgb[col]) >= 2 else 0.0
                            )

                        X_input_xgb = pd.DataFrame([input_features_xgb]).reindex(columns=model_info["columns"], fill_value=0)
                        X_scaled_xgb = model_info["scalerX"].transform(X_input_xgb)
                        y_pred_xgb = model_info["scalerY"].inverse_transform(
                            model_info["xgb"].predict(X_scaled_xgb).reshape(-1, 1)
                        ).ravel()[0]

                        low, high = LIMITS.get(target, (None, None))
                        if low is not None and high is not None:
                            y_pred_svr = np.clip(y_pred_svr, low, high)
                            y_pred_xgb = np.clip(y_pred_xgb, low, high)

                        this_pred[target] = {
                            "svr": max(0, round(y_pred_svr, 2)),
                            "xgb": max(0, round(y_pred_xgb, 2))
                        }
                    if this_pred["TN"]["svr"] > this_pred["TX"]["svr"]:
                        this_pred["TN"]["svr"], this_pred["TX"]["svr"] = this_pred["TX"]["svr"], this_pred["TN"]["svr"]
                    if this_pred["TN"]["xgb"] > this_pred["TX"]["xgb"]:
                        this_pred["TN"]["xgb"], this_pred["TX"]["xgb"] = this_pred["TX"]["xgb"], this_pred["TN"]["xgb"]

                    # Update dataframe terpisah
                    new_row_svr = temp_df_svr.iloc[-1:].copy()
                    new_row_svr['Tanggal'] = current_date
                    for col in cols_to_lag:
                        new_row_svr[col] = this_pred[col]["svr"]
                    temp_df_svr = pd.concat([temp_df_svr, new_row_svr], ignore_index=True)

                    new_row_xgb = temp_df_xgb.iloc[-1:].copy()
                    new_row_xgb['Tanggal'] = current_date
                    for col in cols_to_lag:
                        new_row_xgb[col] = this_pred[col]["xgb"]
                    temp_df_xgb = pd.concat([temp_df_xgb, new_row_xgb], ignore_index=True)

                    pred_day = this_pred  # simpan prediksi terakhir

            # === Evaluasi kelayakan SVR & XGBoost ===
            explanation_svr = []
            explanation_xgb = []

            status_svr = "Layak"
            status_xgb = "Layak"

            for var in cols_to_lag:
                val_svr = pred_day[var]["svr"]
                val_xgb = pred_day[var]["xgb"]

                # SVR
                if not kelayakan(var, val_svr):
                    status_svr = "Tidak Layak"
                    if var == "TN":
                        explanation_svr.append(f"Suhu minimum (TN) terlalu rendah: {val_svr:.2f}°C")
                    elif var == "TX":
                        explanation_svr.append(f"Suhu maksimum (TX) terlalu tinggi: {val_svr:.2f}°C")
                    elif var == "TAVG":
                        explanation_svr.append(f"Suhu rata-rata (TAVG) tidak ideal: {val_svr:.2f}°C")
                    elif var == "RH_AVG":
                        explanation_svr.append(f"Kelembapan (RH_AVG) {val_svr:.2f}% di luar batas aman")
                    elif var == "RR":
                        explanation_svr.append(f"Curah hujan (RR) {val_svr:.2f} mm terlalu tinggi")
                    elif var == "SS":
                        explanation_svr.append(f"Lama penyinaran (SS) {val_svr:.2f} jam terlalu rendah")
                    elif var == "FF_X":
                        explanation_svr.append(f"Kecepatan angin maksimum (FF_X) {val_svr*3.6:.2f} km/jam melebihi batas")
                    elif var == "FF_AVG":
                        explanation_svr.append(f"Kecepatan angin rata-rata (FF_AVG) {val_svr*3.6:.2f} km/jam melebihi batas")

                # XGBoost
                if not kelayakan(var, val_xgb):
                    status_xgb = "Tidak Layak"
                    if var == "TN":
                        explanation_xgb.append(f"Suhu minimum (TN) terlalu rendah: {val_xgb:.2f}°C")
                    elif var == "TX":
                        explanation_xgb.append(f"Suhu maksimum (TX) terlalu tinggi: {val_xgb:.2f}°C")
                    elif var == "TAVG":
                        explanation_xgb.append(f"Suhu rata-rata (TAVG) tidak ideal: {val_xgb:.2f}°C")
                    elif var == "RH_AVG":
                        explanation_xgb.append(f"Kelembapan (RH_AVG) {val_xgb:.2f}% di luar batas aman")
                    elif var == "RR":
                        explanation_xgb.append(f"Curah hujan (RR) {val_xgb:.2f} mm terlalu tinggi")
                    elif var == "SS":
                        explanation_xgb.append(f"Lama penyinaran (SS) {val_xgb:.2f} jam terlalu rendah")
                    elif var == "FF_X":
                        explanation_xgb.append(f"Kecepatan angin maksimum (FF_X) {val_xgb*3.6:.2f} km/jam melebihi batas")
                    elif var == "FF_AVG":
                        explanation_xgb.append(f"Kecepatan angin rata-rata (FF_AVG) {val_xgb*3.6:.2f} km/jam melebihi batas")
            
        result = {
        "pred_day": pred_day,
        "status_svr": status_svr,
        "status_xgb": status_xgb,
        "explanation_svr": explanation_svr,
        "explanation_xgb": explanation_xgb
    }
        # === Jika tidak layak, cari alternatif yang layak ===
        if status_svr == "Tidak Layak" or status_xgb == "Tidak Layak":
                for stasiun_nama, df_alt in all_data.items():
                    if stasiun_nama == selected_stasiun:
                        continue

                    row_alt = df_alt[df_alt['Tanggal'] == pd.to_datetime(selected_date)]
                    if row_alt.empty:
                        row_alt = df_alt.iloc[[-1]]

                    kondisi_layak = True
                    for var in cols_to_lag:
                        val = row_alt.iloc[0][var]
                        if not kelayakan(var, val):
                            kondisi_layak = False
                            break

                    if kondisi_layak:
                        rekomendasi_lain.append(stasiun_nama)

                if not rekomendasi_lain:
                    rekomendasi_lain = ["Tidak ada gunung/stasiun lain yang layak pada tanggal tersebut."]

    return render_template(
        'rekomendasi.html',
        stasiun_list=stasiun_list,
        result=result,
        selected_stasiun=selected_stasiun,
        selected_date=selected_date,
        today=today,
        rekomendasi_lain=rekomendasi_lain
    )
    
@app.route('/data', methods=['GET', 'POST'])
def data_page():
    import os
    import pandas as pd
    import numpy as np
    from flask import request, render_template, flash, redirect

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RAW_FOLDER = os.path.join(BASE_DIR, "raw_data")
    CLEAN_FOLDER = os.path.join(BASE_DIR, "data")

    os.makedirs(RAW_FOLDER, exist_ok=True)
    os.makedirs(CLEAN_FOLDER, exist_ok=True)

    if request.method == 'POST':
        station_name = request.form.get('station')
        file = request.files.get('file')

        if not station_name:
            flash("Pilih stasiun terlebih dahulu.", "warning")
            return redirect(request.url)
        if not file:
            flash("Tidak ada file yang dipilih.", "danger")
            return redirect(request.url)

        # Simpan file mentah
        raw_path = os.path.join(RAW_FOLDER, file.filename)
        file.save(raw_path)
        print(f"✅ File mentah disimpan di: {raw_path}")

        try:
            df_raw = pd.read_excel(raw_path, header=None, engine="openpyxl")
            header_row = None
            for i, row in df_raw.iterrows():
                if row.astype(str).str.contains("TANGGAL", case=False).any():
                    header_row = i
                    break
            if header_row is None:
                flash(f"Header 'TANGGAL' tidak ditemukan pada {file.filename}", "danger")
                return redirect(request.url)

            df = pd.read_excel(raw_path, skiprows=header_row, engine="openpyxl")
            df = df[df["TANGGAL"].astype(str).str.contains("KETERANGAN", case=False, na=False) == False]
            df = df.replace(["-", 8888, 9999], np.nan)
            df["TANGGAL"] = pd.to_datetime(df["TANGGAL"], format="%d-%m-%Y", errors="coerce")
            df = df.dropna(subset=["TANGGAL"])

            df = df.set_index("TANGGAL")
            full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq="D")
            df = df.reindex(full_range)
            num_cols = df.select_dtypes(include=[np.number]).columns
            df["bulan"] = df.index.month
            for col in num_cols:
                df[col] = df.groupby("bulan")[col].transform(lambda x: x.interpolate(limit_direction='both'))
                df[col] = df.groupby("bulan")[col].transform(lambda x: x.fillna(x.mean()))
            df = df.drop(columns=["bulan"])
            df[num_cols] = df[num_cols].round(1)

            cols_to_drop = ["DDD_X", "DDD_CAR"]
            df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors="ignore")

            clean_name = "".join(c for c in station_name if c.isalnum() or c in (' ', '_', '-')).strip()
            clean_path = os.path.join(CLEAN_FOLDER, f"{clean_name}.xlsx")

            df_new = df.reset_index().rename(columns={"index": "Tanggal"})
            df_new["Tanggal"] = pd.to_datetime(df_new["Tanggal"]).dt.date

            if os.path.exists(clean_path):
                df_old = pd.read_excel(clean_path)
                df_old["Tanggal"] = pd.to_datetime(df_old["Tanggal"]).dt.date
                df_merge = pd.concat([df_old, df_new], ignore_index=True)
                df_merge = df_merge.drop_duplicates(subset=["Tanggal"], keep="last").sort_values("Tanggal")
                df_merge.to_excel(clean_path, index=False)
            else:
                df_new.to_excel(clean_path, index=False)

            flash(f" Data '{station_name}' berhasil diproses dan disimpan!", "success")

           # === Retrain model untuk stasiun ini ===
            try:
                from train_model import retrain_station_model as train_single_station
                results = train_single_station(station_name, clean_path)
                flash(f"✅ Model '{station_name}' berhasil diperbarui!", "info")
                print(f"🔹 Hasil retrain: {results}")

                # Gunakan global agar bisa update variabel all_data & all_models
                global all_data, all_models

                df_updated = pd.read_excel(clean_path)
                df_updated["Tanggal"] = pd.to_datetime(df_updated["Tanggal"]).dt.date

                # Pastikan semua kolom penting ada
                for col in cols_to_lag:
                    if col not in df_updated.columns:
                        df_updated[col] = 0.0

                df_updated = df_updated[['Tanggal'] + cols_to_lag]
                all_data[station_name] = df_updated
                print(f"✅ all_data['{station_name}'] berhasil diperbarui menggunakan data aktual.")

                # Muat ulang model terbaru untuk stasiun ini
                station_models = {}
                for target in cols_to_lag:
                    base_name = station_name.replace(" ", "_") + f"_{target}"
                    svr_path = os.path.join(MODEL_DIR, f"{base_name}_svr.pkl")
                    xgb_path = os.path.join(MODEL_DIR, f"{base_name}_xgb.pkl")
                    scalerX_path = os.path.join(MODEL_DIR, f"{base_name}_scalerX.pkl")
                    scalerY_path = os.path.join(MODEL_DIR, f"{base_name}_scalerY.pkl")
                    columns_path = os.path.join(MODEL_DIR, f"{base_name}_scalerX_columns.pkl")
                    metrics_path = os.path.join(MODEL_DIR, f"{base_name}_metrics.pkl")

                    if all(os.path.exists(p) for p in [svr_path, xgb_path, scalerX_path, scalerY_path, columns_path, metrics_path]):
                        station_models[target] = {
                            "svr": joblib.load(svr_path),
                            "xgb": joblib.load(xgb_path),
                            "scalerX": joblib.load(scalerX_path),
                            "scalerY": joblib.load(scalerY_path),
                            "columns": joblib.load(columns_path),
                            "metrics": joblib.load(metrics_path)
                        }
                all_models[station_name] = station_models
                print(f"✅ all_models['{station_name}'] berhasil diperbarui.")

            except Exception as e:
                flash(f"⚠️ Model belum dapat diperbarui: {str(e)}", "warning")
                print(f"Error retrain: {e}")

        except Exception as e:
            import traceback
            print(traceback.format_exc())
            flash(f"Terjadi error: {str(e)}", "danger")

    uploaded_files = os.listdir(RAW_FOLDER)
    cleaned_files = []

    for file in os.listdir(CLEAN_FOLDER):
        if file.endswith(".xlsx"):
            try:
                df = pd.read_excel(os.path.join(CLEAN_FOLDER, file))
                if "Tanggal" in df.columns:
                    last_date = pd.to_datetime(df["Tanggal"]).max()
                    formatted_date = last_date.strftime("%d-%m-%Y")
                    cleaned_files.append(f"{file.replace('.xlsx', '')} ({formatted_date})")
                else:
                    cleaned_files.append(file.replace(".xlsx", " (tanpa kolom Tanggal)"))
            except Exception as e:
                cleaned_files.append(f"{file.replace('.xlsx', '')} (error baca: {e})")

    return render_template("data.html", uploaded_files=uploaded_files, cleaned_files=cleaned_files)

if __name__ == '__main__':
    app.run(debug=True)