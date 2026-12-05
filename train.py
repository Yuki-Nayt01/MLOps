import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def read_s3_csv(bucket, key):
    s3 = boto3.client('s3', endpoint_url=os.environ['S3_ENDPOINT_URL'])
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response['Body']).copy()


def metric_row(name, model, features, target):
    predicted = model.predict(features)
    return {
        'Модель': name,
        'MAE': mean_absolute_error(target, predicted),
        'RMSE': mean_squared_error(target, predicted) ** 0.5,
        'R²': r2_score(target, predicted)
    }


def prepare_dataset(df_s3):
    dataset = df_s3.drop(columns=['listing_id', 'snapshot_date'], errors='ignore') # для регрессии не нужны, не будем же мы по API ожидать номер объявления и дату парсинга.

    numeric_columns = ['latitude', 'longitude', 'accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights']
    category_columns = ['neighbourhood_cleansed', 'property_type', 'room_type']

    price = pd.to_numeric(dataset['price'], errors='coerce')
    has_price = price.gt(0) & price.lt(np.inf) # чистим строки, где мусор в целевой переменной.

    X = dataset.loc[has_price, numeric_columns + category_columns].copy()
    y = price.loc[has_price].astype(float)

    X[numeric_columns] = X[numeric_columns].replace([np.inf, -np.inf], np.nan)

    print('Размер X:', X.shape)
    print('Исключено строк по цене:', len(dataset) - len(y))
    print('Пропуски по колонкам:\n', X.isna().sum().to_string())

    return X, y, numeric_columns, category_columns


def build_preprocessor(numeric_columns, category_columns):
    numeric_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('fill', SimpleImputer(missing_values=pd.NA, strategy='constant', fill_value='missing')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('numbers', numeric_pipeline, numeric_columns),
        ('category', categorical_pipeline, category_columns)
    ], remainder='drop')

    return preprocessor


def train_model(df_s3):
    X, y, numeric_columns, category_columns = prepare_dataset(df_s3)

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=42
    )

    print('train / validation / test:', len(X_train), len(X_val), len(X_test))
    assert set(X_train.index).isdisjoint(X_val.index)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_val.index).isdisjoint(X_test.index)
    assert len(X_train) + len(X_val) + len(X_test) == len(X)

    preprocessor = build_preprocessor(numeric_columns, category_columns)

    models = {
        'Медиана': DummyRegressor(strategy='median'),
        'Ridge': Ridge(alpha=1.0),
        'Случайный лес': RandomForestRegressor(n_estimators=80, max_depth=14, min_samples_leaf=5, random_state=42, n_jobs=-1)
    }

    candidates = {
        name: Pipeline([
            ('prepare', clone(preprocessor)),
            ('model', model)
        ])
        for name, model in models.items()
    }

    validation_rows = []
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        validation_rows.append(metric_row(name, model, X_val, y_val))

    validation_results = pd.DataFrame(validation_rows).sort_values(['MAE', 'RMSE', 'Модель'])
    print('Validation')
    print(validation_results.round(3).to_string(index=False))

    best_name = validation_results.iloc[0]['Модель']
    best_model = candidates[best_name]
    print('Выбрана модель:', best_name)

    test_results = pd.DataFrame([metric_row(best_name, best_model, X_test, y_test)])
    print('Test')
    print(test_results.round(3).to_string(index=False))

    return best_model


def save_model(model, model_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Меняем готовый файл только после успешной записи новой модели.
    with TemporaryDirectory(dir=model_path.parent) as staging_dir:
        pending_path = Path(staging_dir) / model_path.name
        with pending_path.open('wb') as file:
            pickle.dump(model, file)
        pending_path.replace(model_path)


def main():
    df_s3 = read_s3_csv(os.environ['S3_BUCKET'], os.environ['S3_KEY'])
    print('Размер таблицы:', df_s3.shape)
    print('Колонки:', df_s3.columns.tolist())
    model = train_model(df_s3)
    model_path = Path(os.getenv('MODEL_PATH', 'model.pkl'))
    save_model(model, model_path)
    print('Сохранена модель:', model_path)


if __name__ == '__main__':
    main()
