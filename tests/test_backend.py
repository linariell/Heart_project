import pandas as pd
import pytest
from app import db_service
from app.ml_service import CardioMLService


@pytest.fixture(scope="module")
def ml_service():
    """Загружает модель один раз на весь прогон тестов."""
    return CardioMLService()


@pytest.fixture
def high_risk_patient():
    return {
        "age": 58,
        "sex": "M",
        "resting_bp": 145,
        "cholesterol": 260,
        "fasting_bs": 1,
        "max_hr": 115,
        "exercise_angina": "Y",
        "oldpeak": 1.8,
        "chest_pain_type": "ASY",
        "resting_ecg": "ST",
        "st_slope": "Flat",
    }


@pytest.fixture
def low_risk_patient():
    return {
        "age": 35,
        "sex": "F",
        "resting_bp": 115,
        "cholesterol": 195,
        "fasting_bs": 0,
        "max_hr": 175,
        "exercise_angina": "N",
        "oldpeak": 0.0,
        "chest_pain_type": "ATA",
        "resting_ecg": "Normal",
        "st_slope": "Up",
    }


# --- Тесты ML-сервиса ---


def test_prepare_features_edge_cases(ml_service, high_risk_patient):
    """Проверяет расчет производных фич, клиппинг oldpeak и замену нулевого холестерина."""
    raw = high_risk_patient.copy()
    raw["cholesterol"] = 0
    raw["oldpeak"] = -1.5
    raw["resting_bp"] = 140
    raw["age"] = 60
    raw["max_hr"] = 120

    prepared = ml_service.prepare_features(raw)

    assert prepared["cholesterol"] == ml_service.fallback_cholesterol
    assert prepared["oldpeak"] == 0.0
    assert prepared["is_hypertensive"] == 1
    # 120 / (220 - 60) = 0.75
    assert prepared["max_hr_ratio_to_age_limit"] == 0.75


def test_predict_single_high_risk(ml_service, high_risk_patient):
    """Проверяет прогноз и SHAP-вклады для пациента из группы высокого риска."""
    _, result = ml_service.predict_single(high_risk_patient)

    assert 0.75 <= result["probability"] <= 1.0
    assert result["prediction"] == 1
    assert result["badge_color"] == "danger"
    assert len(result["top_factors"]) == 5
    assert all(
        "feature" in f and "impact" in f for f in result["top_factors"]
    )


def test_predict_single_low_risk(ml_service, low_risk_patient):
    """Проверяет прогноз для здорового пациента."""
    _, result = ml_service.predict_single(low_risk_patient)

    assert 0.0 <= result["probability"] < 0.40
    assert result["prediction"] == 0
    assert result["badge_color"] == "success"


def test_predict_batch(ml_service, high_risk_patient, low_risk_patient):
    """Проверяет пакетную обработку DataFrame (имитация загрузки CSV)."""
    df_raw = pd.DataFrame([high_risk_patient, low_risk_patient])
    df_result = ml_service.predict_batch(df_raw)

    assert len(df_result) == 2
    for col in ["risk_probability", "predicted_disease", "triage_category"]:
        assert col in df_result.columns
    assert df_result.iloc[0]["predicted_disease"] == 1
    assert df_result.iloc[1]["predicted_disease"] == 0


# --- Тесты слоя БД (на изолированной временной БД) ---


def test_db_save_and_read(tmp_path, monkeypatch, ml_service, high_risk_patient):
    """Проверяет создание таблицы, запись и чтение прогноза без влияния на рабочую БД."""
    test_db = tmp_path / "test_cardio.db"
    monkeypatch.setattr(db_service, "DB_PATH", str(test_db))

    db_service.init_db()
    prepared, result = ml_service.predict_single(high_risk_patient)
    db_service.save_prediction(prepared, result)

    logs = db_service.get_recent_predictions(limit=5)
    assert len(logs) == 1
    assert logs[0]["age"] == 58
    assert logs[0]["predicted_disease"] == 1
    assert logs[0]["triage_category"] == result["triage_category"]