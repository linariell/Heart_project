from flask import Flask
from app.db_service import init_db


def create_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "cardio-cdss-secret-key"

    # Инициализируем таблицу predictions_log при старте
    init_db()

    from app.routes import bp

    app.register_blueprint(bp)

    return app