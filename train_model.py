# app/train_model.py
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.svm import SVR
from xgboost import XGBRegressor

def retrain_station_model(station_name, data_path, output_dir="./models/"):
    """Melatih ulang model untuk 1 stasiun berdasarkan data terbaru"""

    # Parameter model terbaik
    svr_best_params = {'C': 100, 'epsilon': 0.01, 'gamma': 0.001}
    xgb_best_params = {
        'learning_rate': 0.01,
        'n_estimators': 1200,
        'max_depth': 4,
        'min_child_weight': 1,
        'subsample': 0.9,
        'colsample_bytree': 0.9,
        'gamma': 0,
        'reg_alpha': 0,
        'reg_lambda': 1,
        'objective': 'reg:squarederror',
        'random_state': 42
    }

    cols_to_lag = ['TN', 'TX', 'TAVG', 'RH_AVG', 'RR', 'SS', 'FF_X', 'FF_AVG']
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(data_path):
        return f"⚠️ File data {station_name} tidak ditemukan."

    print(f"🚀 Melatih ulang model untuk {station_name} ...")

    df = pd.read_excel(data_path)
    df['Tanggal'] = pd.to_datetime(df['Tanggal'])
    df = df.sort_values('Tanggal').reset_index(drop=True)
    df.columns = df.columns.str.strip()

    # Buat fitur lag, rolling mean, diff
    lag_days = 7
    window = 30
    for col in cols_to_lag:
        for lag in range(1, lag_days + 1):
            df[f'{col}_lag{lag}'] = df[col].shift(lag)
        df[f'{col}_rollmean{window}'] = df[col].shift(1).rolling(window).mean()
        df[f'{col}_diff1'] = df[col].diff(1)

    df = df.dropna().reset_index(drop=True)
    train_end = pd.to_datetime("2024-12-31")

    df_train = df[df["Tanggal"] <= train_end]
    df_test = df[df["Tanggal"] > train_end]

    results = {}
    for target in cols_to_lag:
        X_train = df_train.drop(columns=["Tanggal", target])
        y_train = df_train[target].values.reshape(-1,1)

        X_test = df_test.drop(columns=["Tanggal", target])
        y_test = df_test[target].values.reshape(-1,1)

        scaler_X = MinMaxScaler()
        X_train_scaled = scaler_X.fit_transform(X_train)
        X_test_scaled = scaler_X.transform(X_test)

        scaler_y = MinMaxScaler()
        y_train_scaled = scaler_y.fit_transform(y_train).ravel()

        # SVR
        svr = SVR(**svr_best_params)
        svr.fit(X_train_scaled, y_train_scaled)
        y_pred_svr_scaled = svr.predict(X_test_scaled)
        y_pred_svr = scaler_y.inverse_transform(y_pred_svr_scaled.reshape(-1, 1)).ravel()

        # XGBoost
        xgb = XGBRegressor(**xgb_best_params)
        xgb.fit(X_train_scaled, y_train_scaled)
        y_pred_xgb_scaled = xgb.predict(X_test_scaled)
        y_pred_xgb = scaler_y.inverse_transform(y_pred_xgb_scaled.reshape(-1, 1)).ravel()

        # Koreksi untuk kelembapan
        if target == 'RH_AVG':
            y_pred_svr = np.clip(y_pred_svr, 0, 100)
            y_pred_xgb = np.clip(y_pred_xgb, 0, 100)

        r2_svr = r2_score(y_test, y_pred_svr)
        r2_xgb = r2_score(y_test, y_pred_xgb)

        # Simpan model dan scaler
        base_name = station_name.replace(" ", "_") + f"_{target}"
        joblib.dump(svr, os.path.join(output_dir, f"{base_name}_svr.pkl"))
        joblib.dump(xgb, os.path.join(output_dir, f"{base_name}_xgb.pkl"))
        joblib.dump(scaler_X, os.path.join(output_dir, f"{base_name}_scalerX.pkl"))
        joblib.dump(scaler_y, os.path.join(output_dir, f"{base_name}_scalerY.pkl"))
        joblib.dump(X_train.columns.tolist(), os.path.join(output_dir, f"{base_name}_scalerX_columns.pkl"))
        joblib.dump({"r2_svr": r2_svr, "r2_xgb": r2_xgb}, os.path.join(output_dir, f"{base_name}_metrics.pkl"))

        results[target] = {"SVR": r2_svr, "XGB": r2_xgb}

    print(f"✅ Retrain {station_name} selesai.")
    return results
