import os

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from redis import Redis
from redis.exceptions import RedisError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


FEATURE_NAMES = ["feature_1", "feature_2"]
CLASS_NAMES = {0: "low_value", 1: "high_value"}
RANDOM_STATE = 122331

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
PREDICTION_COUNTER_KEY = os.getenv(
    "PREDICTION_COUNTER_KEY",
    "ntpd_lab04:prediction_count",
)


def prepare_training_data():
    X = np.array(
        [
            [0.8, 1.1],
            [1.0, 1.4],
            [1.3, 1.2],
            [1.5, 1.7],
            [1.9, 1.4],
            [2.0, 1.8],
            [3.2, 3.5],
            [3.5, 3.1],
            [3.8, 3.9],
            [4.2, 3.7],
            [4.5, 4.1],
            [5.0, 4.8],
        ],
        dtype=float,
    )
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=int)
    return X, y


def train_model():
    X, y = prepare_training_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = LogisticRegression(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    return model, test_accuracy, X.shape[0]


model, test_accuracy, training_samples = train_model()
redis_client = Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    db=REDIS_DB,
    decode_responses=True,
    socket_connect_timeout=1,
    socket_timeout=1,
)


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_1: float = Field(..., examples=[4.0])
    feature_2: float = Field(..., examples=[3.8])


class PredictionOutput(BaseModel):
    prediction: int
    prediction_label: str
    probabilities: dict[str, float]
    prediction_count: int | None


app = FastAPI(
    title="NTPD LAB04 ML API",
    description="API do serwowania modelu ML w kontenerze Docker.",
    version="1.0.0",
)


def get_redis_status():
    try:
        redis_client.ping()
        return {
            "status": "ok",
            "host": REDIS_HOST,
            "port": REDIS_PORT,
        }
    except RedisError as error:
        return {
            "status": "unavailable",
            "host": REDIS_HOST,
            "port": REDIS_PORT,
            "error": str(error),
        }


def increment_prediction_count():
    try:
        return int(redis_client.incr(PREDICTION_COUNTER_KEY))
    except RedisError:
        return None


def get_prediction_count():
    try:
        value = redis_client.get(PREDICTION_COUNTER_KEY)
        return int(value) if value is not None else 0
    except RedisError:
        return None


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    details = []
    for error in exc.errors():
        field_path = ".".join(str(part) for part in error["loc"] if part != "body")
        details.append(
            {
                "field": field_path or "body",
                "message": error["msg"],
            }
        )

    return JSONResponse(
        status_code=422,
        content={
            "error": "invalid_input",
            "details": details,
        },
    )


@app.get("/")
def read_root():
    return {
        "message": "API do serwowania modelu ML jest uruchomione.",
        "docs": "/docs",
        "health": "/health",
        "info": "/info",
        "predict": "/predict",
        "stats": "/stats",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "redis": get_redis_status(),
    }


@app.get("/info")
def info():
    return {
        "model_type": type(model).__name__,
        "feature_count": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
        "classes": CLASS_NAMES,
        "training_samples": training_samples,
        "test_accuracy": round(test_accuracy, 4),
        "redis_counter_key": PREDICTION_COUNTER_KEY,
    }


@app.get("/stats")
def stats():
    return {
        "prediction_count": get_prediction_count(),
        "redis": get_redis_status(),
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):
    features = np.array([[data.feature_1, data.feature_2]], dtype=float)
    predicted_class = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    prediction_count = increment_prediction_count()

    return {
        "prediction": predicted_class,
        "prediction_label": CLASS_NAMES[predicted_class],
        "probabilities": {
            CLASS_NAMES[class_id]: round(float(probability), 4)
            for class_id, probability in zip(model.classes_, probabilities)
        },
        "prediction_count": prediction_count,
    }
