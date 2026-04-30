"""
Respiratory Sound Inference Pipeline
======================================
Production-ready inference for respiratory sound classification.

Model: RespiratoryClassifier (ResNet-style CNN with SE blocks)
Checkpoint: best_model.pth
Classes: Normal, Wheeze, Crackle, Crackle_Wheeze
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
import logging
import tempfile
import wave
import struct

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from respiratory_classifier.model import RespiratoryClassifier

SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
TARGET_SHAPE = (64, 313)
MAX_AUDIO_SEC = 10

CLASS_NAMES = ["Normal", "Wheeze", "Crackle", "Crackle_Wheeze"]

DEVICE = torch.device("cpu")

_model_instance = None
_model_loaded = False


def load_model(checkpoint_path=None):
    global _model_instance, _model_loaded
    
    if _model_loaded and _model_instance is not None:
        return _model_instance
    
    try:
        logger.info("Loading RespiratoryClassifier model...")
        
        model = RespiratoryClassifier(num_classes=4, dropout=0.0)
        
        if checkpoint_path is None:
            checkpoint_path = PROJECT_ROOT / "exported_checkpoints" / "best_model.pth"
        
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        model.to(DEVICE)
        
        _model_instance = model
        _model_loaded = True
        
        logger.info(f"Model loaded successfully from {checkpoint_path}")
        logger.info(f"Classes: {CLASS_NAMES}")
        
        return model
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


def audio_to_mel_spectrogram(audio_data, sample_rate=SAMPLE_RATE):
    try:
        import librosa
        
        audio_float = audio_data.astype(np.float32)
        
        if audio_float.ndim > 1:
            audio_float = audio_float.mean(axis=1)
        
        audio_float = audio_float / (np.abs(audio_float).max() + 1e-8)
        
        mel = librosa.feature.melspectrogram(
            y=audio_float,
            sr=sample_rate,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            fmin=50,
            fmax=4000
        )
        
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        mel_db = np.clip(mel_db, -80, 0)
        
        mel_min = mel_db.min()
        mel_max = mel_db.max()
        if mel_max - mel_min > 1e-6:
            mel_norm = (mel_db - mel_min) / (mel_max - mel_min)
        else:
            mel_norm = np.zeros_like(mel_db)
        
        h, w = mel_norm.shape
        target_h, target_w = TARGET_SHAPE
        
        if h > target_h:
            mel_norm = mel_norm[:target_h, :]
        if w > target_w:
            mel_norm = mel_norm[:, :target_w]
        
        if h < target_h or w < target_w:
            pad_h = max(0, target_h - h)
            pad_w = max(0, target_w - w)
            mel_norm = np.pad(mel_norm, ((0, pad_h), (0, pad_w)), mode='constant')
        
        return torch.FloatTensor(mel_norm).unsqueeze(0).unsqueeze(0)
        
    except ImportError:
        logger.error("librosa not installed. Using scipy fallback.")
        return audio_to_mel_scipy(audio_data, sample_rate)
    except Exception as e:
        logger.error(f"Mel spectrogram conversion failed: {e}")
        raise


def audio_to_mel_scipy(audio_data, sample_rate=SAMPLE_RATE):
    try:
        from scipy import signal
        
        audio_float = audio_data.astype(np.float32)
        
        if audio_float.ndim > 1:
            audio_float = audio_float.mean(axis=1)
        
        audio_float = audio_float / (np.abs(audio_float).max() + 1e-8)
        
        frequencies, times, spec = signal.spectrogram(
            audio_float,
            fs=sample_rate,
            nperseg=1024,
            noverlap=512,
            mode='magnitude'
        )
        
        spec_resized = np.zeros((64, 313))
        min_h = min(spec.shape[0], 64)
        min_w = min(spec.shape[1], 313)
        spec_resized[:min_h, :min_w] = spec[:min_h, :min_w]
        
        spec_resized = np.clip(spec_resized, 0, spec_resized.max())
        
        if spec_resized.max() > 1e-6:
            spec_norm = spec_resized / spec_resized.max()
        else:
            spec_norm = spec_resized
        
        return torch.FloatTensor(spec_norm).unsqueeze(0).unsqueeze(0)
        
    except Exception as e:
        logger.error(f"Scipy spectrogram conversion failed: {e}")
        raise


def read_wav_file(file_path):
    try:
        with wave.open(str(file_path), 'rb') as wav:
            if wav.getnchannels() != 1:
                raise ValueError("Only mono audio supported")
            
            sample_width = wav.getsampwidth()
            num_frames = wav.getnframes()
            sample_rate = wav.getframerate()
            
            raw_data = wav.readframes(num_frames)
            
            if sample_width == 2:
                audio_data = np.frombuffer(raw_data, dtype=np.int16)
            elif sample_width == 4:
                audio_data = np.frombuffer(raw_data, dtype=np.int32)
            else:
                audio_data = np.frombuffer(raw_data, dtype=np.int8)
            
            audio_data = audio_data.astype(np.float32)
            audio_data = audio_data / (2 ** (8 * sample_width - 1))
            
            if len(audio_data) > sample_rate * MAX_AUDIO_SEC:
                audio_data = audio_data[:sample_rate * MAX_AUDIO_SEC]
            
            return audio_data, sample_rate
            
    except Exception as e:
        logger.error(f"Failed to read WAV file: {e}")
        raise


def predict(audio_path, checkpoint_path=None):
    """
    Predict respiratory sound classification from audio file.
    
    Args:
        audio_path: Path to audio file (.wav)
        checkpoint_path: Optional path to model checkpoint
    
    Returns:
        dict: {"prediction": str, "confidence": float, "probabilities": list}
    """
    global DEVICE
    
    try:
        model = load_model(checkpoint_path)
        
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        logger.info(f"Processing audio file: {audio_path}")
        
        audio_data, sample_rate = read_wav_file(audio_path)
        
        mel_spectrogram = audio_to_mel_spectrogram(audio_data, sample_rate)
        
        mel_spectrogram = mel_spectrogram.to(DEVICE)
        
        with torch.no_grad():
            logits = model(mel_spectrogram)
            
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                logger.error("NaN or Inf detected in model output")
                return {
                    "prediction": "Error",
                    "confidence": 0.0,
                    "probabilities": [0.0] * 4,
                    "error": "Model produced invalid output"
                }
            
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted_class = torch.max(probabilities, dim=1)
        
        prediction = CLASS_NAMES[predicted_class.item()]
        confidence_value = confidence.item()
        probs = probabilities[0].cpu().numpy().tolist()
        
        result = {
            "prediction": prediction,
            "confidence": round(confidence_value, 4),
            "probabilities": {
                CLASS_NAMES[i]: round(probs[i], 4) for i in range(len(CLASS_NAMES))
            }
        }
        
        logger.info(f"Prediction: {prediction}, Confidence: {confidence_value:.4f}")
        
        return result
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return {
            "prediction": "Error",
            "confidence": 0.0,
            "probabilities": {name: 0.0 for name in CLASS_NAMES},
            "error": str(e)
        }


def predict_from_bytes(audio_bytes, sample_rate=SAMPLE_RATE):
    """
    Predict from audio bytes.
    
    Args:
        audio_bytes: Raw audio bytes
        sample_rate: Sample rate of audio
    
    Returns:
        dict: Prediction result
    """
    global DEVICE
    
    try:
        model = load_model()
        
        audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
        audio_data = audio_data.astype(np.float32) / 32768.0
        
        if len(audio_data) > sample_rate * MAX_AUDIO_SEC:
            audio_data = audio_data[:sample_rate * MAX_AUDIO_SEC]
        
        mel_spectrogram = audio_to_mel_spectrogram(audio_data, sample_rate)
        
        mel_spectrogram = mel_spectrogram.to(DEVICE)
        
        with torch.no_grad():
            logits = model(mel_spectrogram)
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted_class = torch.max(probabilities, dim=1)
        
        prediction = CLASS_NAMES[predicted_class.item()]
        confidence_value = confidence.item()
        probs = probabilities[0].cpu().numpy().tolist()
        
        return {
            "prediction": prediction,
            "confidence": round(confidence_value, 4),
            "probabilities": {
                CLASS_NAMES[i]: round(probs[i], 4) for i in range(len(CLASS_NAMES))
            }
        }
        
    except Exception as e:
        logger.error(f"Prediction from bytes failed: {e}")
        return {
            "prediction": "Error",
            "confidence": 0.0,
            "probabilities": {name: 0.0 for name in CLASS_NAMES},
            "error": str(e)
        }


def get_model_info():
    """Get model information."""
    return {
        "model_name": "RespiratoryClassifier",
        "model_type": "ResNet-style CNN with SE blocks",
        "num_classes": 4,
        "classes": CLASS_NAMES,
        "input_shape": TARGET_SHAPE,
        "sample_rate": SAMPLE_RATE,
        "n_mels": N_MELS,
        "device": str(DEVICE)
    }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
        result = predict(audio_file)
        print(f"\nPrediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"\nProbabilities:")
        for cls, prob in result['probabilities'].items():
            print(f"  {cls}: {prob:.2%}")
    else:
        print("Usage: python inference.py <audio_file.wav>")
        print(f"\nAvailable classes: {CLASS_NAMES}")