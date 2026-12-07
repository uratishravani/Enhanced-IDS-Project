from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from typing import Any, Dict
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
# HOME / HEALTH CHECK
# ============================================================

@app.get("/")
def home():
    return {"message": "Enhanced IDS FastAPI backend is running!"}

# ============================================================
# PREDICTION API
# ============================================================

@app.post("/predict")
def predict(data: Dict[str, Any]):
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
def explain(data: Dict[str, Any]):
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
