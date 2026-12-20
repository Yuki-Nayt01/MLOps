# Airbnb MLOps
Курсовой проект ML/DLOps.
Данные: Inside Airbnb.
Предсказывает цену за ночь (price) по характеристикам объявления.

## Д31. ML-пайплайн и Docker
Данные читаются из S3 через boto3 (pip install boto3).
CSV читается из Yandex Object Storage.
Предобработка и модель объединяются в sklearn Pipeline.

В Docker Compose сервис train обучает модель и сохраняет model.pkl
в общий том. Сервис api загружает модель из этого тома и возвращает
предсказание через POST /predict.

### Часть 1. Ноутбуки
01_read_data.ipynb - проверка чтения из S3
02_training.ipynb - обучение и выбор модели
03_pipeline.ipynb - обучение и выбор модели в виде пайплайна, сохранение модели в model.pkl, проверка модели после загрузки 

Каждый построен на базе предыдущего.
Для запуска необходим файл secretkeys.py с ключами от S3 (положить в ту же папку)

### Часть 2. Docker

train.py содержит загрузку данных, обучение и выбор модели, записывает модель в model.pkl для дальнейшего использования.
app.py позволяет сделать предсказание (загрузив подготовленную train.py модель).

Для запуска использовать docker compose up --build из корня проекта. Дождаться завершения train с кодом 0 и сообщения Application startup complete от api.

Переменные для доступа к S3 в файле .env.s3. Перед запуском необходимо подставить ключи из secretkeys.py
Пример .env.s3 (положить в папку проекта):
```
AWS_ACCESS_KEY_ID=<ID ВАШЕГО КЛЮЧА>
AWS_SECRET_ACCESS_KEY=<ВАШ СЕКРЕТНЫЙ КЛЮЧ>
AWS_DEFAULT_REGION=ru-central1
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/train.csv
```

Пример запроса (PowerShell)
```
$body = @'
{
  "latitude": 51.43411,
  "longitude": -0.16102,
  "accommodates": 2,
  "bathrooms": 1.0,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 1,
  "neighbourhood_cleansed": "Wandsworth",
  "property_type": "Entire serviced apartment",
  "room_type": "Entire home/apt"
}
'@

invoke-restmethod -method post -uri 'http://127.0.0.1:8000/predict' -contenttype 'application/json' -body $body
```

при успехе API возвращает HTTP 200 и предсказание цены (число) в поле predicted_price

## ДЗ2. MLflow, тесты, CI и Streamlit

По возможности переиспользовала или вызывала код из задания Д31
Зависимости дл MLflow и Streamlit в файле requirements-dev.txt
Зависимости для тестов в файле requirements-test.txt

### 1. MLflow

В `04_mlflow.ipynb` проверяю, как изменится MAE, если ограничить глубину деревьев
в случайном лесе до 8 вместо 14. Разбиение данных и остальные параметры одинаковые.
Для запуска нужен тот же `secretkeys.py`, что и в Д31.

В последней ячейке оставила таблицу двух запусков, отсортированную по MAE на validation, остальные следы запуска удалила.
Параметры и метрики MLflow хранит в `mlflow.db`, модели — в `mlruns/`.

### 2. Тестирование

```powershell
.\.venv\Scripts\python.exe -m pytest
```

В `tests/test_project.py` четыре теста. Проверяю чтение и подготовку данных,
преобразование признаков и число прогнозов, совпадение прогнозов после загрузки
модели и ответ `POST /predict`. В тесте Mock вместо S3, для API — TestClient

### 3. CI. GitHub Actions

При каждом `push` и `pull_request` GitHub запускает те же тесты на Ubuntu с Python 3.11.
Настройки лежат в `.github/workflows/tests.yml` 
Результат можно посмотреть во вкладке **Actions → Tests**.

### 4. Streamlit

Запускать:
```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Для сравнения брала из `X_test` до 100 объявлений о сдаче жилья целиком
и столько же об отдельных комнатах. Если CSV уже готовы, достаточно загрузить
их в приложение. Нужна колонка `predicted_price`.

Сама для теста использовала `03_pipeline.ipynb` с дополнительной ячейкой

```python
output_dir = Path('data')
output_dir.mkdir(exist_ok=True)

for name, room_type in [('baseline', 'Entire home/apt'), ('new', 'Private room')]:
    sample = X_test.loc[X_test['room_type'] == room_type].head(100)
    predictions = pd.DataFrame({'predicted_price': loaded_model.predict(sample)})
    predictions.to_csv(output_dir / f'{name}_predictions.csv', index=False)
```

## Дополнительное задание. Статистика

В 05_statistics.ipynb - выбрала статистику (мне показались задания неравноценными, и статистика проще).
Проверяла, насколько случайный лес точнее Ridge на одних и тех же объявлениях из тестовой выборки.

У случайного леса MAE оказалась на 12,6% ниже, чем у Ridge (90,45 против 103,47).
Для разницы MAE (Ridge минус лес) парным бутстрэпом получила 95%-й доверительный
интервал от 6,03 до 19,47. По парному t-тесту разница статистически значима
(p-value = 0,000135).



