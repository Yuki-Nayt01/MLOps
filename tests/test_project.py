import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

import app as api
import train


@pytest.fixture
def listing():
    return {
        'latitude': 51.43,
        'longitude': -0.16,
        'accommodates': 2,
        'bathrooms': 1.0,
        'bedrooms': 1,
        'beds': 1,
        'minimum_nights': 1,
        'neighbourhood_cleansed': 'Wandsworth',
        'property_type': 'Entire rental unit',
        'room_type': 'Entire home/apt',
    }


@pytest.fixture
def sample_data(listing):
    return pd.DataFrame([
        dict(listing, listing_id=1, snapshot_date='2026-03-21', price=130),
        dict(
            listing, listing_id=2, snapshot_date='2026-03-21', price=200,
            accommodates=4, bedrooms=2, beds=np.inf, neighbourhood_cleansed='Westminster',
        ),
        dict(
            listing, listing_id=3, snapshot_date='2026-03-21', price=95,
            bathrooms=None, property_type='Private room in home', room_type='Private room',
        ),
        dict(listing, listing_id=4, snapshot_date='2026-03-21', price=0),
    ])


@pytest.fixture
def trained_pipeline(sample_data):
    X, y, numeric_columns, category_columns = train.prepare_dataset(sample_data)
    pipeline = Pipeline([
        ('prepare', train.build_preprocessor(numeric_columns, category_columns)),
        ('model', Ridge(alpha=1.0)),
    ])
    return pipeline.fit(X, y)


def test_read_and_prepare_s3_csv(monkeypatch, sample_data, listing):
    body = BytesIO(sample_data.to_csv(index=False).encode('utf-8'))
    s3 = Mock()
    s3.get_object.return_value = {'Body': body}
    monkeypatch.setenv('S3_ENDPOINT_URL', 'https://storage.example')
    monkeypatch.setattr(train.boto3, 'client', Mock(return_value=s3))

    data = train.read_s3_csv('test-bucket', 'train.csv')
    X, y, _, _ = train.prepare_dataset(data)

    s3.get_object.assert_called_once_with(Bucket='test-bucket', Key='train.csv')
    assert data.shape == sample_data.shape
    assert X.columns.tolist() == list(listing)
    assert y.tolist() == [130.0, 200.0, 95.0]
    assert X['beds'].isna().sum() == 1


def test_pipeline_transforms_and_predicts(trained_pipeline, listing):
    X = pd.DataFrame([
        listing,
        dict(listing, bathrooms=None, neighbourhood_cleansed='Новый район'),
    ])

    prepared = trained_pipeline.named_steps['prepare'].transform(X)
    predictions = trained_pipeline.predict(X)

    assert prepared.shape[0] == len(X)
    assert prepared.shape[1] > X.shape[1]
    assert np.isfinite(prepared).all()
    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()


def test_saved_pipeline_predictions_match(trained_pipeline, listing, tmp_path):
    path = tmp_path / 'model.pkl'
    train.save_model(trained_pipeline, path)

    with path.open('rb') as file:
        restored = pickle.load(file)

    X = pd.DataFrame([listing])
    np.testing.assert_allclose(restored.predict(X), trained_pipeline.predict(X))


def test_post_predict(trained_pipeline, listing, tmp_path, monkeypatch):
    path = tmp_path / 'model.pkl'
    train.save_model(trained_pipeline, path)
    monkeypatch.setattr(api, 'MODEL_PATH', path)

    with TestClient(api.app) as client:
        response = client.post('/predict', json=listing)

    expected = trained_pipeline.predict(pd.DataFrame([listing]))[0]
    assert response.status_code == 200
    assert response.json() == {'predicted_price': pytest.approx(expected)}
