# Airbnb MLOps
Курсовой проект ML/DLOps.
Данные: Inside Airbnb.

# Д31. ML-пайплайн и Docker
Данные читаются из S3 через boto3 (pip install boto3).
Предобработка и модель объединяются в sklearn Pipeline.

В Docker Compose сервис train обучает модель и сохраняет model.pkl
в общий том. Сервис api загружает модель из этого тома и возвращает
предсказание через POST /predict.
