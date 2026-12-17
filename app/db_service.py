from datetime import datetime
import os
import sqlite3
import pandas as pd

# Путь к БД относительно корня проекта (работает и локально, и в Docker)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "cardio_project.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создает таблицу для логирования прогнозов веб-приложения, если её еще нет."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            age INTEGER,
            sex TEXT,
            resting_bp INTEGER,
            cholesterol REAL,
            fasting_bs INTEGER,
            max_hr INTEGER,
            exercise_angina TEXT,
            oldpeak REAL,
            chest_pain_type TEXT,
            resting_ecg TEXT,
            st_slope TEXT,
            is_hypertensive INTEGER,
            max_hr_ratio_to_age_limit REAL,
            risk_probability REAL,
            predicted_disease INTEGER,
            triage_category TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(patient_data: dict, result: dict):
    """Сохраняет одиночный или пакетный прогноз в таблицу predictions_log."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO predictions_log (
            created_at, age, sex, resting_bp, cholesterol, fasting_bs,
            max_hr, exercise_angina, oldpeak, chest_pain_type, resting_ecg,
            st_slope, is_hypertensive, max_hr_ratio_to_age_limit,
            risk_probability, predicted_disease, triage_category
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            patient_data["age"],
            patient_data["sex"],
            patient_data["resting_bp"],
            patient_data["cholesterol"],
            patient_data["fasting_bs"],
            patient_data["max_hr"],
            patient_data["exercise_angina"],
            patient_data["oldpeak"],
            patient_data["chest_pain_type"],
            patient_data["resting_ecg"],
            patient_data["st_slope"],
            patient_data["is_hypertensive"],
            patient_data["max_hr_ratio_to_age_limit"],
            result["probability"],
            result["prediction"],
            result["triage_category"],
        ),
    )
    conn.commit()
    conn.close()


def get_recent_predictions(limit: int = 20) -> list[dict]:
    """Возвращает последние N прогнозов для отображения в таблице дашборда."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM predictions_log ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_dashboard_stats() -> dict:
    """Собирает сводную статистику по исторической базе и новым прогнозам."""
    conn = get_connection()

    # Исторические данные из VIEW (Аттестация 1)
    hist_df = pd.read_sql_query("SELECT * FROM v_cardio_prepared_dataset", conn)
    hist_df = hist_df[hist_df["resting_bp"] > 0]

    # Новые прогнозы из веб-приложения
    logs_df = pd.read_sql_query("SELECT * FROM predictions_log", conn)
    conn.close()

    # Распределение по типам боли в исторической базе
    cp_stats = (
        hist_df.groupby("chest_pain_type")["heart_disease"]
        .mean()
        .round(3)
        .to_dict()
    )

    # Распределение новых пациентов по триаж-категориям
    triage_counts = (
        logs_df["triage_category"].value_counts().to_dict()
        if not logs_df.empty
        else {}
    )

    return {
        "total_historical": len(hist_df),
        "historical_disease_rate": round(
            float(hist_df["heart_disease"].mean()) * 100, 1
        ),
        "total_new_predictions": len(logs_df),
        "high_risk_new": int((logs_df["risk_probability"] >= 0.75).sum())
        if not logs_df.empty
        else 0,
        "chest_pain_risk": cp_stats,
        "triage_counts": triage_counts,
    }