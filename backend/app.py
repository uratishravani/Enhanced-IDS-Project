from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from typing import Any, Dict
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import jwt, JWTError
from datetime import datetime, timedelta, timezone
import sqlite3
import bcrypt
import re
import secrets
from contextlib import contextmanager
import numpy as np
import joblib
import os
import shap

app = FastAPI(
    title="Enhanced IDS API",
    description="REST API for CNN-BiGRU-Attention intrusion detection and SHAP explanations.",
    version="1.0.0",
)

# Allow the React frontend to call this API during local and Docker execution.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "final_cnn_bigru_attention_alo.keras"
)
ENCODER_PATH = os.path.join(BASE_DIR, "data", "encoder.pkl")
MEAN_PATH = os.path.join(BASE_DIR, "data", "train_mean.npy")
RANGE_PATH = os.path.join(BASE_DIR, "data", "train_range.npy")
MVO_PATH = os.path.join(BASE_DIR, "data", "selected_feature_indices.npy")

# ============================================================
# LOAD MODEL AND PREPROCESSING FILES
# ============================================================

print("Loading model and preprocessing files...")

model = load_model(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)
train_mean = np.load(MEAN_PATH)
train_range = np.load(RANGE_PATH)
selected_indices = np.load(MVO_PATH)

print("Model loaded successfully!")
print("Model input shape:", model.input_shape)
print("Encoder features:", len(encoder.get_feature_names_out()))
print("Mean shape:", train_mean.shape)
print("Range shape:", train_range.shape)
print("MVO selected features:", len(selected_indices))

# ============================================================
# NUMERICAL FEATURES
# ============================================================

numerical_features = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

# ============================================================
# FEATURE NAMES
# ============================================================

encoder_feature_names = list(
    encoder.get_feature_names_out(["protocol_type", "service", "flag"])
)
all_feature_names = numerical_features + encoder_feature_names
selected_feature_names = [
    all_feature_names[int(index)] for index in selected_indices
]

print("Total feature names:", len(all_feature_names))
print("Selected feature names:", len(selected_feature_names))

# ============================================================
# PREPROCESSING FUNCTION
# ============================================================

def preprocess_input(data: Dict[str, Any]):
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")

    numerical_values = []
    for feature in numerical_features:
        if feature not in data:
            raise ValueError(f"Missing feature: {feature}")
        try:
            numerical_values.append(float(data[feature]))
        except (TypeError, ValueError):
            raise ValueError(f"Feature '{feature}' must be numeric.")

    protocol_type = data.get("protocol_type")
    service = data.get("service")
    flag = data.get("flag")

    if protocol_type is None:
        raise ValueError("Missing feature: protocol_type")
    if service is None:
        raise ValueError("Missing feature: service")
    if flag is None:
        raise ValueError("Missing feature: flag")

    numerical_array = np.array(
        numerical_values, dtype=np.float32
    ).reshape(1, -1)

    categorical_array = encoder.transform(
        [[protocol_type, service, flag]]
    )

    combined_features = np.hstack(
        [numerical_array, categorical_array]
    )

    if combined_features.shape[1] != 122:
        raise ValueError(
            f"Expected 122 features, got {combined_features.shape[1]}"
        )

    normalized_features = (
        combined_features - train_mean
    ) / train_range

    selected_features = normalized_features[:, selected_indices]
    model_input = selected_features.reshape(1, 33, 1)

    return model_input



# ============================================================
# USER AUTHENTICATION (SQLite + bcrypt + JWT)
# ============================================================

# Set IDS_JWT_SECRET in your environment before deployment.
# The fallback is intended only for local development.
JWT_SECRET = os.getenv("IDS_JWT_SECRET") or secrets.token_urlsafe(48)
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = 60 * 8
DATABASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "userdata")
os.makedirs(DATABASE_DIR, exist_ok=True)
DATABASE_PATH = os.path.join(DATABASE_DIR, "users.db")
bearer_scheme = HTTPBearer(auto_error=False)


@contextmanager
def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_auth_database():
    with get_db_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                password_hash BLOB NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


initialize_auth_database()


def create_access_token(user_id: int, email: str):
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_MINUTES)
    payload = {"sub": str(user_id), "email": email, "exp": expires_at}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
):
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Please log in to continue.")

    try:
        payload = jwt.decode(
            credentials.credentials,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
        )
        user_id = int(payload.get("sub", ""))
        email = payload.get("email")
        if not email:
            raise ValueError("Missing email")
    except (JWTError, ValueError, TypeError):
        raise HTTPException(status_code=401, detail="Your session is invalid or expired. Please log in again.")

    with get_db_connection() as connection:
        user = connection.execute(
            "SELECT id, email FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()

    if user is None:
        raise HTTPException(status_code=401, detail="User account not found. Please log in again.")

    return {"id": user["id"], "email": user["email"]}


@app.post("/auth/register")
def register(data: Dict[str, Any]):
    email = str(data.get("email", "")).strip().lower()
    password = data.get("password", "")

    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    if not isinstance(password, str) or len(password) < 8:
        raise HTTPException(status_code=400, detail="Password must contain at least 8 characters.")
    if len(password.encode("utf-8")) > 72:
        raise HTTPException(status_code=400, detail="Password is too long. Use 72 bytes or fewer.")

    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())

    try:
        with get_db_connection() as connection:
            connection.execute(
                "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                (email, password_hash, datetime.now(timezone.utc).isoformat()),
            )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    return {"message": "Registration successful. You can now log in."}


@app.post("/auth/login")
def login(data: Dict[str, Any]):
    email = str(data.get("email", "")).strip().lower()
    password = data.get("password", "")

    if not isinstance(password, str):
        raise HTTPException(status_code=400, detail="Enter your password.")

    with get_db_connection() as connection:
        user = connection.execute(
            "SELECT id, email, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()

    if user is None or not bcrypt.checkpw(
        password.encode("utf-8"),
        bytes(user["password_hash"]),
    ):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")

    token = create_access_token(user["id"], user["email"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user["id"], "email": user["email"]},
    }


@app.get("/auth/me")
def get_my_account(current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"user": current_user}


# ============================================================
# HOME / HEALTH CHECK
# ============================================================

@app.get("/")
def home():
    return {"message": "Enhanced IDS FastAPI backend is running!"}

# ============================================================
# PREDICTION API
# ============================================================

@app.post("/predict")
def predict(data: Dict[str, Any], current_user: Dict[str, Any] = Depends(get_current_user)):
    try:
        model_input = preprocess_input(data)
        prediction = float(
            model.predict(model_input, verbose=0)[0][0]
        )
        result = "Attack" if prediction >= 0.5 else "Normal"

        return {
            "prediction": prediction,
            "result": result,
            "total_features": 122,
            "selected_features": 33,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        )

# ============================================================
# SHAP EXPLANATION FUNCTION
# ============================================================

def model_predict_for_shap(X):
    X = np.asarray(X)
    X = X.reshape(X.shape[0], 33, 1)
    predictions = model.predict(X, verbose=0)
    return predictions.reshape(-1)

# ============================================================
# SHAP API
# ============================================================

@app.post("/explain")
def explain(data: Dict[str, Any], current_user: Dict[str, Any] = Depends(get_current_user)):
    try:
        model_input = preprocess_input(data)
        shap_input = model_input.reshape(1, 33)

        background = np.zeros((1, 33), dtype=np.float32)
        explainer = shap.KernelExplainer(
            model_predict_for_shap, background
        )
        shap_values = explainer.shap_values(
            shap_input, nsamples=50
        )

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_values = np.asarray(shap_values).reshape(-1)

        explanations = []
        for i in range(33):
            explanations.append({
                "feature": selected_feature_names[i],
                "shap_value": float(shap_values[i]),
                "feature_value": float(shap_input[0][i]),
            })

        explanations.sort(
            key=lambda item: abs(item["shap_value"]),
            reverse=True,
        )
        top_features = explanations[:10]

        prediction = float(
            model.predict(model_input, verbose=0)[0][0]
        )
        result = "Attack" if prediction >= 0.5 else "Normal"

        return {
            "prediction": prediction,
            "result": result,
            "top_features": top_features,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        print("SHAP ERROR:", exc)
        raise HTTPException(
            status_code=500,
            detail=f"SHAP explanation failed: {str(exc)}",
        )
