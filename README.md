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