from datetime import datetime
import os
import sqlite3
import pandas as pd
import random

# Путь к БД относительно корня проекта (работает и локально, и в Docker)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "cardio_project.db")


MALE_FIRST = ["Александр", "Дмитрий", "Максим", "Сергей", "Андрей", "Алексей", "Артём", "Илья", "Кирилл", "Михаил"]
MALE_LAST = ["Иванов", "Смирнов", "Кузнецов", "Попов", "Васильев", "Петров", "Соколов", "Михайлов", "Новиков", "Фёдоров"]
FEMALE_FIRST = ["Анна", "Мария", "Елена", "Ольга", "Наталья", "Ирина", "Татьяна", "Светлана", "Екатерина", "Юлия"]
FEMALE_LAST = ["Иванова", "Смирнова", "Кузнецова", "Попова", "Васильева", "Петрова", "Соколова", "Михайлова", "Новикова", "Фёдорова"]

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
    existing_cols = [
        row["name"] for row in cursor.execute("PRAGMA table_info(predictions_log)").fetchall()
        ]
    if "patient_name" not in existing_cols:
        cursor.execute("ALTER TABLE predictions_log ADD COLUMN patient_name TEXT")
    conn.commit()
    conn.close()


def save_prediction(patient_data: dict, result: dict):
    """Сохраняет одиночный или пакетный прогноз в таблицу predictions_log."""
    conn = get_connection()
    cursor = conn.cursor()

    patient_name = patient_data.get("patient_name") or generate_name_by_id(
        random.randint(1000, 99999), patient_data["sex"]
    )

    cursor.execute(
        """
        INSERT INTO predictions_log (
            created_at, patient_name, age, sex, resting_bp, cholesterol, fasting_bs,
            max_hr, exercise_angina, oldpeak, chest_pain_type, resting_ecg,
            st_slope, is_hypertensive, max_hr_ratio_to_age_limit,
            risk_probability, predicted_disease, triage_category
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            patient_name,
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
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM predictions_log ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()

    result = []
    for row in rows:
        item = dict(row)
        if not item.get("patient_name"):
            item["patient_name"] = generate_name_by_id(item["id"], item["sex"])
        result.append(item)
    return result


def generate_name_by_id(record_id: int, sex: str = "M") -> str:
    """Детерминированно генерирует имя и фамилию по ID и полу без изменения исходной БД."""
    rng = random.Random(int(record_id))
    if str(sex).upper() == "F":
        return f"{rng.choice(FEMALE_FIRST)} {rng.choice(FEMALE_LAST)}"
    return f"{rng.choice(MALE_FIRST)} {rng.choice(MALE_LAST)}"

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

def clear_predictions():
    """Очищает только таблицу predictions_log (исторические данные остаются нетронутыми)."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions_log")
    try:
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='predictions_log'")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()


def get_export_dataframes() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает DataFrame новых прогнозов и исторической базы для экспорта в Excel."""
    conn = get_connection()
    logs_df = pd.read_sql_query("SELECT * FROM predictions_log ORDER BY id DESC", conn)
    hist_df = pd.read_sql_query("SELECT * FROM v_cardio_prepared_dataset", conn)
    conn.close()

    if not logs_df.empty and "patient_name" in logs_df.columns:
        logs_df["patient_name"] = logs_df.apply(
            lambda r: r["patient_name"]
            if pd.notna(r["patient_name"]) and str(r["patient_name"]).strip()
            else generate_name_by_id(r["id"], r["sex"]),
            axis=1,
        )

    hist_df = hist_df[hist_df["resting_bp"] > 0]
    return logs_df, hist_df