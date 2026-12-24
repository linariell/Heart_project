![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web-000000?style=flat-square&logo=flask&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-ML-2E8B57?style=flat-square)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-FF4B4B?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-MLP-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-3NF-003B57?style=flat-square&logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Gunicorn-2496ED?style=flat-square&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-Tests-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

# Прогнозирование риска сердечно-сосудистых заболеваний (CDSS)

CARDIO CDSS — веб-приложение для оценки риска сердечно-сосудистой патологии по клинико-демографическим данным и данным ЭКГ. Проект реализует полный путь от анализа и подготовки данных до машинного обучения и интерактивного веб-интерфейса.

Приложение использует модель LightGBM, показывает вероятность патологии и триаж-категорию, объясняет прогноз с помощью SHAP и позволяет проводить однократную или пакетную обработку данных.

> *Система разработана в рамках итогового проекта и предназначена для демонстрации возможностей ML в задачах поддержки принятия решений. Не является медицинским изделием и не заменяет консультацию врача*

## Текущая стадия проекта

На текущем этапе реализованы:

- интерактивный калькулятор риска для одного пациента;
- оценка вероятности патологии порогом решения 0.40 для повышения полноты обнаружения;
- разделение на триаж-категории:
  - высокий риск — вероятность от 75%;
  - умеренный риск — от 40% до 75%;
  - низкий риск — меньше 40%;
- SHAP-объяснение с пятью наиболее значимыми факторами;
- симулятор «Что если?» для изменения АД, холестерина и пульса без сохранения в БД;
- пакетная загрузка пациентов из CSV-файла;
- SQLite-витрина данных с последними прогнозами, статистикой и экспортом в Excel;
- страницы сравнения моделей и метрик;
- Docker-образ для запуска приложения через Gunicorn.

## Возможности приложения

### Калькулятор риска

На главной странице `/` можно заполнить показатели пациента или использовать кнопку рандомизации тестовых данных. После расчета приложение сохраняет прогноз в таблицу `predictions_log`, показывает вероятность, категорию триажа и топ-5 факторов влияния.

### Пакетная обработка

На странице `/batch` загружается CSV-файл. Поддерживаются имена исходного датасета (`Age`, `Sex`, `RestingBP` и другие) и имена в формате `snake_case`. Все обработанные записи сохраняются в SQLite.

Обязательные поля:

```text
Age (age)
Sex (sex): M/F
ChestPainType (chest_pain_type): ASY/ATA/NAP/TA
RestingBP (resting_bp)
Cholesterol (cholesterol)
FastingBS (fasting_bs): 0/1
RestingECG (resting_ecg): Normal/ST/LVH
MaxHR (max_hr)
ExerciseAngina (exercise_angina): Y/N
Oldpeak (oldpeak)
ST_Slope (st_slope): Up/Flat/Down
```

Пример файла:

```csv
Age,Sex,ChestPainType,RestingBP,Cholesterol,FastingBS,RestingECG,MaxHR,ExerciseAngina,Oldpeak,ST_Slope
40,M,ATA,140,289,0,Normal,172,N,0.0,Up
49,F,NAP,160,180,0,Normal,156,N,1.0,Flat
58,M,ASY,145,260,1,ST,115,Y,1.8,Flat
```

### Витрина данных

Страница `/dashboard` содержит сводную статистику исторической базы, распределение новых прогнозов по триаж-категориям, последние 20 результатов и управление сохраненными логами. Из витрины можно скачать базы новых прогнозов и исторических данных в один Excel-файл.

### Модели и метрики

Страница `/models` показывает сравнение LightGBM, Random Forest, Logistic Regression и PyTorch CardioNet.

Выбрана LightGBM на полном наборе из 13 признаков:

| Модель | Набор признаков | ROC-AUC | Recall | Precision | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LightGBM** | Все признаки (13) | **0.9436** | **0.8911** | 0.9184 | **0.9045** |
| Random Forest | Все признаки (13) | **0.9455** | 0.8713 | 0.9072 | 0.8889 |
| LightGBM | Без мультиколлинеарности (11) | 0.9387 | 0.8713 | 0.9263 | 0.8980 |
| Logistic Regression | Без мультиколлинеарности (11) | 0.9355 | 0.8515 | 0.8866 | 0.8687 |
| PyTorch CardioNet (MLP) | Без мультиколлинеарности (11) | 0.9192 | 0.8812 | — | 0.8768 |

Модель сохранена в `models/cardio_lgbm.joblib`. Производные признаки `is_hypertensive` и `max_hr_ratio_to_age_limit` рассчитываются сервисом во время инференса.

Для обучения модели был использован открытый датасет Kaggle Heart Failure Prediction:
https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

## Структура репозитория
```text
Heart_project/
├── app/                                  # Веб-приложение (Flask)
│   ├── templates/                        # HTML-шаблоны (Bootstrap 5 + Chart.js)
│   │   ├── base.html                     # Базовый макет и навигация
│   │   ├── index.html                    # Калькулятор риска, SHAP и симулятор «Что если?»
│   │   ├── dashboard.html                # Витрина данных, KPI, экспорт в Excel и очистка логов
│   │   ├── batch.html                    # Пакетная обработка реестров (CSV)
│   │   └── models.html                   # Сравнение метрик моделей и нейросети
│   ├── __init__.py                       # Фабрика Flask-приложения
│   ├── routes.py                         # Маршруты страниц и API (/api/simulate)
│   ├── ml_service.py                     # Предобработка, инференс LightGBM и SHAP
│   └── db_service.py                     # Работа с SQLite, логирование и экспорт
├── models/
│   └── cardio_lgbm.joblib                # Сериализованный пайплайн (Monotonic LightGBM)
├── notebooks/                            # Исследовательские ноутбуки и отчеты
│   ├── Part_1.ipynb                      # Проектирование БД (3NF), SQL VIEW, EDA и гипотезы
│   ├── Part_2.ipynb                      # Обучение ML-моделей, PyTorch MLP и экспорт модели
│   ├── Промежуточная аттестация 1.docx   # Отчет по этапу 1 (Word)
│   └── Промежуточная аттестация 1.pdf    # Отчет по этапу 1 (PDF)
├── tests/
│   └── test_backend.py                   # Модульные тесты ML-сервиса и БД (pytest)
├── cardio_project.db                     # База данных SQLite (3NF + predictions_log)
├── heart.csv                             # Исходный датасет (Heart Failure Prediction)
├── run.py                                # Точка входа для запуска приложения
├── Dockerfile                            # Контейнеризация (Python 3.10 + Gunicorn)
├── requirements.txt                      # Зафиксированные зависимости проекта
├── pytest.ini                            # Конфигурация pytest
├── .dockerignore                         # Исключения для сборки Docker-образа
├── .gitignore                            # Исключения для Git
└── README.md                             # Документация проекта
```
## Схема взаимодействия модулей

```mermaid
flowchart LR
    UI["Веб-интерфейс<br/>(Flask + Bootstrap + Chart.js)"] <--> Routes["routes.py<br/>(Страницы + /api/simulate)"]
    Routes --> ML["ml_service.py<br/>(LightGBM + SHAP)"]
    Routes --> DB["db_service.py<br/>(SQLite + Excel Export)"]
    ML --- Model[("cardio_lgbm.joblib")]
    DB --- SQLite[("cardio_project.db<br/>3NF + predictions_log")]
```
## Требования

Для локального запуска нужен Python 3.10 или совместимая версия Python с установленным `pip`.

Для запуска через Docker нужен Docker Desktop или Docker Engine.

## Запуск локально

Из корня проекта создайте виртуальное окружение и установите зависимости:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Запустите приложение:

```powershell
python run.py
```

Откройте в браузере:

```text
http://localhost:5000
```

Таблица `predictions_log` создается автоматически при первом запуске. Прогнозы сохраняются в `cardio_project.db`.

## Запуск через Docker

Соберите образ из корня проекта:

```powershell
docker build -t cardio-cdss .
```

Запустите контейнер:

```powershell
docker run -d -p 5000:5000 --name cardio-app cardio-cdss
```

Приложение будет доступно по адресу:

```text
http://localhost:5000
```

Посмотреть логи контейнера:

```powershell
docker logs cardio-app
```

Остановить контейнер:
```powershell
docker stop cardio-app && docker rm cardio-app
```

## Использование приложения

1. Откройте главную страницу.
2. Введите данные пациента или нажмите `Рандомизировать`.
3. Нажмите `Рассчитать риск и сохранить в БД`.
4. Просмотрите вероятность, триаж-категорию и SHAP-факторы.
5. Для оценки динамики риска изменяйте ползунки в блоке `Что если?`. Симуляция не сохраняется в БД.
6. На странице `Пакетная обработка` загрузите CSV-файл для расчета реестра пациентов.
7. На странице `Витрина данных` просмотрите результаты, экспортируйте Excel или очистите логи новых прогнозов.
8. На странице `Модели и метрики` изучите качество и состав набора признаков.

## Тестирование

Запуск тестов ML-сервиса и изолированного SQLite-слоя:

```powershell
pytest -q
```
---
## Автор

**Полина Витковская**

[![Telegram](https://img.shields.io/badge/Telegram-Написать-26A5E4?style=flat-square&logo=telegram&logoColor=white)](https://t.me/linariell)