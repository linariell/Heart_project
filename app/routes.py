import io
from app.ml_service import CardioMLService

from app.db_service import (
    clear_predictions,
    get_dashboard_stats,
    get_export_dataframes,
    get_recent_predictions,
    save_prediction,
)
from flask import (
    Blueprint,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
import pandas as pd

bp = Blueprint("main", __name__)
ml_service = CardioMLService()

# Метрики моделей из Part_2.ipynb для страницы /models
MODEL_METRICS = [
    {
        "name": "LightGBM (Выбрана)",
        "features": "Все признаки (13)",
        "roc_auc": 0.9436,
        "recall": 0.8911,
        "precision": 0.9184,
        "f1": 0.9045,
        "is_best": True,
    },
    {
        "name": "Random Forest",
        "features": "Все признаки (13)",
        "roc_auc": 0.9455,
        "recall": 0.8713,
        "precision": 0.9072,
        "f1": 0.8889,
        "is_best": False,
    },
    {
        "name": "Random Forest",
        "features": "Без мультиколлинеарности (11)",
        "roc_auc": 0.9413,
        "recall": 0.8713,
        "precision": 0.8980,
        "f1": 0.8844,
        "is_best": False,
    },
    {
        "name": "LightGBM",
        "features": "Без мультиколлинеарности (11)",
        "roc_auc": 0.9387,
        "recall": 0.8713,
        "precision": 0.9263,
        "f1": 0.8980,
        "is_best": False,
    },
    {
        "name": "Logistic Regression",
        "features": "Без мультиколлинеарности (11)",
        "roc_auc": 0.9355,
        "recall": 0.8515,
        "precision": 0.8866,
        "f1": 0.8687,
        "is_best": False,
    },
    {
        "name": "PyTorch CardioNet (MLP)",
        "features": "Без мультиколлинеарности (11)",
        "roc_auc": 0.9192,
        "recall": 0.8812,
        "precision": "—",
        "f1": 0.8768,
        "is_best": False,
    },
]


@bp.route("/", methods=["GET", "POST"])
def index():
    result = None
    form_data = {}

    if request.method == "POST":
        try:
            form_data = {
                "patient_name": request.form.get("patient_name", "").strip(),
                "age": int(request.form["age"]),
                "sex": request.form["sex"].strip(),
                "resting_bp": int(request.form["resting_bp"]),
                "cholesterol": float(request.form["cholesterol"]),
                "fasting_bs": int(request.form["fasting_bs"]),
                "max_hr": int(request.form["max_hr"]),
                "exercise_angina": request.form["exercise_angina"].strip(),
                "oldpeak": float(request.form["oldpeak"]),
                "chest_pain_type": request.form["chest_pain_type"].strip(),
                "resting_ecg": request.form["resting_ecg"].strip(),
                "st_slope": request.form["st_slope"].strip(),
            }
            prepared, result = ml_service.predict_single(form_data)
            prepared["patient_name"] = form_data["patient_name"]
            save_prediction(prepared, result)
        except Exception as e:
            flash(f"Ошибка при обработке данных: {e}", "danger")

    return render_template("index.html", result=result, form_data=form_data)


@bp.route("/api/simulate", methods=["POST"])
def simulate():
    """JSON-эндпоинт для симулятора What-If (без записи в БД)."""
    try:
        raw_data = request.get_json()
        _, result = ml_service.predict_single(raw_data)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@bp.route("/dashboard")
def dashboard():
    stats = get_dashboard_stats()
    recent_logs = get_recent_predictions(limit=20)
    return render_template(
        "dashboard.html", stats=stats, recent_logs=recent_logs
    )

@bp.route("/dashboard/clear", methods=["POST"])
def clear_logs():
    clear_predictions()
    flash("Таблица новых прогнозов очищена. Историческая база сохранена.", "info")
    return redirect(url_for("main.dashboard"))


@bp.route("/dashboard/export")
def export_excel():
    logs_df, hist_df = get_export_dataframes()

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        logs_df.to_excel(writer, sheet_name="Новые_прогнозы", index=False)
        hist_df.to_excel(writer, sheet_name="Историческая_база", index=False)
    output.seek(0)

    return send_file(
        output,
        as_attachment=True,
        download_name="cardio_database_export.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

@bp.route("/batch", methods=["GET", "POST"])
def batch():
    results_table = None
    summary = None
    csv_export = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("Выберите CSV-файл для загрузки.", "warning")
            return redirect(url_for("main.batch"))

        try:
            df_raw = pd.read_csv(io.StringIO(file.stream.read().decode("utf-8")))
            # Приводим имена колонок к нижнему регистру на случай загрузки сырого heart.csv
            rename_map = {
                "Age": "age",
                "Sex": "sex",
                "RestingBP": "resting_bp",
                "Cholesterol": "cholesterol",
                "FastingBS": "fasting_bs",
                "MaxHR": "max_hr",
                "ExerciseAngina": "exercise_angina",
                "Oldpeak": "oldpeak",
                "ChestPainType": "chest_pain_type",
                "RestingECG": "resting_ecg",
                "ST_Slope": "st_slope",
            }
            df_raw = df_raw.rename(columns=rename_map)

            df_res = ml_service.predict_batch(df_raw)

            # Сохраняем пакетные прогнозы в БД для обновления дашборда
            for row in df_res.to_dict(orient="records"):
                res_dict = {
                    "probability": row["risk_probability"],
                    "prediction": row["predicted_disease"],
                    "triage_category": row["triage_category"],
                }
                save_prediction(row, res_dict)

            summary = df_res["triage_category"].value_counts().to_dict()
            results_table = df_res.head(50).to_dict(orient="records")
            csv_export = df_res.to_csv(index=False)
            flash(
                f"Успешно обработано и сохранено записей: {len(df_res)}",
                "success",
            )
        except Exception as e:
            flash(f"Ошибка при обработке файла: {e}", "danger")

    return render_template(
        "batch.html",
        results_table=results_table,
        summary=summary,
        csv_export=csv_export,
    )


@bp.route("/models")
def models():
    return render_template("models.html", metrics=MODEL_METRICS)