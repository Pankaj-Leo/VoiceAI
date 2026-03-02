import os
import numpy as np
import joblib
import tensorflow as tf
from dotenv import load_dotenv
from app.services.audio import get_mfcc, build_embedding_model

load_dotenv()
MODEL_DIR = os.getenv("MODEL_DIR", "app/models")

# ==================== LOAD MODELS ====================
# Load RandomForest model for deepfake detection
deepfake_model = joblib.load(os.path.join(MODEL_DIR, "best_random_forest_model.pkl"))

# Load Wave-U-Net denoising model (TFLite)
denoise_interpreter = tf.lite.Interpreter(model_path=os.path.join(MODEL_DIR, "waveunet_denoising.tflite"))
denoise_interpreter.allocate_tensors()

# Load ResNet-based embedding model
embed_model = build_embedding_model()
embed_model.load_weights(os.path.join(MODEL_DIR, "resnet50_voice.h5"))

# ==================== INFERENCE FUNCTIONS ====================
def run_deepfake(audio: np.ndarray) -> (bool, float):
    """Returns is_real, confidence"""
    mfcc = get_mfcc(audio)  # shape: (128, 300, 1)
    flat = mfcc.reshape(-1)[:2048]
    flat = np.pad(flat, (0, max(0, 2048 - len(flat))), mode='constant')
    prob = deepfake_model.predict_proba([flat])[0]
    is_real = int(np.argmax(prob)) == 0  # Class 0 = real
    confidence = float(prob[0])  # Confidence it's real
    return is_real, confidence

def run_denoising(audio: np.ndarray) -> np.ndarray:
    input_details = denoise_interpreter.get_input_details()
    output_details = denoise_interpreter.get_output_details()

    x = audio.astype(np.float32)[None, ...]
    if len(x.shape) == 2:
        x = x[..., None]

    denoise_interpreter.set_tensor(input_details[0]['index'], x)
    denoise_interpreter.invoke()
    return denoise_interpreter.get_tensor(output_details[0]['index'])[0]

def get_embedding(audio: np.ndarray) -> np.ndarray:
    mfcc = get_mfcc(audio)  # (128, 300, 1)
    emb = embed_model.predict(mfcc[None])[0]
    return emb
