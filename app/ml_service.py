import os
import joblib
import numpy as np
import pandas as pd
import shap

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cardio_lgbm.joblib")

# Словарь для перевода технических имен фич после ColumnTransformer в понятные врачу
# Понятные названия исходных 13 признаков
ORIG_FEATURE_LABELS = {
    "age": "Возраст",
    "sex": "Пол",
    "resting_bp": "Давление в покое",
    "cholesterol": "Холестерин",
    "fasting_bs": "Сахар натощак > 120",
    "max_hr": "Максимальный пульс",
    "exercise_angina": "Стенокардия напряжения",
    "oldpeak": "Депрессия ST (Oldpeak)",
    "chest_pain_type": "Тип боли в груди",
    "resting_ecg": "ЭКГ в покое",
    "st_slope": "Наклон сегмента ST",
    "is_hypertensive": "Гипертония (АД >= 140)",
    "max_hr_ratio_to_age_limit": "Хронотропный резерв",
}

# Человекочитаемые значения для категориальных/бинарных полей
VALUE_LABELS = {
    "sex": {"M": "Мужской", "F": "Женский"},
    "fasting_bs": {0: "Нет", 1: "Да"},
    "exercise_angina": {"N": "Нет", "Y": "Да"},
    "is_hypertensive": {0: "Нет", 1: "Да"},
}


class CardioMLService:

    def __init__(self):
        artifact = joblib.load(MODEL_PATH)
        self.pipeline = artifact["pipeline"]
        self.features = artifact["features"]
        self.fallback_cholesterol = artifact["fallback_cholesterol"]

        self.preprocessor = self.pipeline.named_steps["prep"]
        self.clf = self.pipeline.named_steps["clf"]
        self.explainer = shap.TreeExplainer(self.clf)
        self.transformed_feature_names = list(
            self.preprocessor.get_feature_names_out()
        )

    def prepare_features(self, raw_data: dict) -> dict:
        """Очищает ввод и рассчитывает производные клинические признаки."""
        age = int(raw_data["age"])
        resting_bp = int(raw_data["resting_bp"])
        max_hr = int(raw_data["max_hr"])
        cholesterol = float(raw_data.get("cholesterol", 0))
        oldpeak = max(0.0, float(raw_data.get("oldpeak", 0.0)))

        # Обработка аномалии нулевого холестерина
        if cholesterol <= 0:
            cholesterol = self.fallback_cholesterol

        # Расчетные признаки (аналогично SQL VIEW)
        is_hypertensive = 1 if resting_bp >= 140 else 0
        age_limit = max(1, 220 - age)
        max_hr_ratio = round(max_hr / age_limit, 2)

        return {
            "age": age,
            "sex": str(raw_data["sex"]),
            "resting_bp": resting_bp,
            "cholesterol": cholesterol,
            "fasting_bs": int(raw_data["fasting_bs"]),
            "max_hr": max_hr,
            "exercise_angina": str(raw_data["exercise_angina"]),
            "oldpeak": oldpeak,
            "chest_pain_type": str(raw_data["chest_pain_type"]),
            "resting_ecg": str(raw_data["resting_ecg"]),
            "st_slope": str(raw_data["st_slope"]),
            "is_hypertensive": is_hypertensive,
            "max_hr_ratio_to_age_limit": max_hr_ratio,
        }

    @staticmethod
    def assign_triage(prob: float) -> tuple[str, str]:
        """Возвращает категорию триажа и CSS-класс цвета для интерфейса."""
        if prob >= 0.75:
            return "Высокий риск (Срочно к кардиологу)", "danger"
        elif prob >= 0.40:
            return "Умеренный риск (Углубленный чекап)", "warning"
        return "Низкий риск (Плановое наблюдение)", "success"

    def predict_single(self, raw_data: dict) -> tuple[dict, dict]:
        """Делает прогноз для одного пациента и возвращает SHAP-объяснение."""
        prepared = self.prepare_features(raw_data)
        df_input = pd.DataFrame([prepared])[self.features]

        prob = float(self.pipeline.predict_proba(df_input)[0, 1])
        # Используем медицинский порог 0.40 для максимизации Recall
        pred = 1 if prob >= 0.40 else 0
        triage_category, badge_color = self.assign_triage(prob)

        # Расчет SHAP-вкладов для конкретного пациента
        X_trans = self.preprocessor.transform(df_input)
        shap_vals = self.explainer.shap_values(X_trans)

        # Совместимость с разными версиями библиотеки shap
        if isinstance(shap_vals, list):
            patient_shap = shap_vals[1][0]
        else:
            patient_shap = shap_vals[0]

        grouped_shap = {feat: 0.0 for feat in self.features}
        for feat_name, val in zip(self.transformed_feature_names, patient_shap):
            # Убираем префикс 'num__' или 'cat__'
            clean_name = feat_name.split("__", 1)[-1]
            for orig_feat in self.features:
                if clean_name == orig_feat or clean_name.startswith(orig_feat + "_"):
                    grouped_shap[orig_feat] += float(val)
                    break

        contributions = []
        for orig_feat, total_val in grouped_shap.items():
            raw_val = prepared[orig_feat]
            display_val = VALUE_LABELS.get(orig_feat, {}).get(raw_val, raw_val)
            label = f"{ORIG_FEATURE_LABELS.get(orig_feat, orig_feat)}: {display_val}"
            contributions.append({
                "feature": label,
                "impact": round(total_val, 3),
                "direction": "Повышает риск" if total_val > 0 else "Снижает риск",
            })

        top_factors = sorted(
            contributions, key=lambda x: abs(x["impact"]), reverse=True
        )[:5]

        # Сортируем по силе влияния (по модулю) и берем топ-5 факторов
        top_factors = sorted(
            contributions, key=lambda x: abs(x["impact"]), reverse=True
        )[:5]

        result = {
            "probability": round(prob, 4),
            "probability_pct": round(prob * 100, 1),
            "prediction": pred,
            "triage_category": triage_category,
            "badge_color": badge_color,
            "top_factors": top_factors,
        }
        return prepared, result

    def predict_batch(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Пакетная обработка CSV-реестра пациентов для триажа клиники."""
        prepared_rows = [
            self.prepare_features(row)
            for row in df_raw.to_dict(orient="records")
        ]
        df_prep = pd.DataFrame(prepared_rows)

        probs = self.pipeline.predict_proba(df_prep[self.features])[:, 1]
        df_prep["risk_probability"] = np.round(probs, 3)
        df_prep["predicted_disease"] = (probs >= 0.40).astype(int)
        df_prep["triage_category"] = [self.assign_triage(p)[0] for p in probs]

        return df_prep