import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, FiniteFloat


MODEL_PATH = Path(os.getenv('MODEL_PATH', 'model.pkl'))


@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open('rb') as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title='Airbnb Price API', lifespan=lifespan)


class ListingInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: int
    bathrooms: FiniteFloat | None
    bedrooms: int | None
    beds: int | None
    minimum_nights: int | None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PredictionOutput(BaseModel):
    predicted_price: float


@app.post('/predict', response_model=PredictionOutput)
def predict(data: ListingInput):
    row = pd.DataFrame([data.model_dump()])
    result = app.state.model.predict(row)
    return {'predicted_price': float(result[0])}
