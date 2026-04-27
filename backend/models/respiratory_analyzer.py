"""
Respiratory Sound Analyzer - Production Model
=====================================
Binary classification: Healthy vs Respiratory Condition
Model: MedicalAudioClassifier (CNN + CBAM, ~6.6M params)
Checkpoint: best_model_binary.pth
Classes: Healthy, Respiratory_Condition
"""

import os
import sys
import time
import json
import torch
import numpy as np
from pathlib import Path
import logging
import tempfile
import wave

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "medical_audio_classifier" / "src"))

from model import MedicalAudioClassifier

# Model config (MUST match training)
SAMPLE_RATE = 16000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 512
TARGET_SHAPE = (128, 313)
MAX_AUDIO_SEC = 10

CLASS_NAMES = ["Healthy", "Respiratory_Condition"]
NUM_CLASSES = 2
UNCERTAINTY_THRESHOLD = 0.25
ENTROPY_RATIO_THRESHOLD = 0.95

THRESHOLD_CONFIG_PATH = PROJECT_ROOT / "medical_audio_classifier" / "config_threshold.json"

# Device: GPU if available, else CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Treatment recommendations for binary classes
TREATMENT_RECOMENDATIONS = {
    "Healthy": {
        "severity": "none",
        "treatment": "No respiratory abnormalities detected.",
        "recommendations": [
            "Continue regular monitoring",
            "Maintain good respiratory hygiene",
            "Practice deep breathing exercises"
        ]
    },
    "Respiratory_Condition": {
        "severity": "moderate",
        "treatment": "Respiratory condition detected - possible infection or abnormality.",
        "recommendations": [
            "Consult a pulmonologist for further evaluation",
            "Consider chest X-ray or CT scan",
            "Monitor temperature for fever",
            "Stay hydrated and rest",
            "Seek emergency care if breathing difficulty worsens"
        ]
    }
}

class RespiratoryAnalyzer:
    """
    Respiratory sound analyzer using trained binary model.
    
    Features:
    - File-based analysis (WAV)
    - Direct numpy array input
    - GPU/CPU fallback
    - Medical recommendations based on findings
    """
    
    MODEL_NAME = "MedicalAudioClassifier"
    MODEL_VERSION = "v2.0.0"
    MODEL_TYPE = "CNN + CBAM (~6.6M params)"
    device = DEVICE  # String representation of device
    
    def __init__(self):
        self.model = None
        self.load_time_ms = 0
        self.inference_count = 0
        self.loaded = False
        self.checkpoint_hash = "unknown"
        self.device = DEVICE
        self.calibrated_threshold = 0.5
        self._load_threshold_config()
        
    def load_model(self, checkpoint_path=None):
        """Load the trained binary model (load once at startup)."""
        if self.loaded and self.model is not None:
            return
        
        start_time = time.time()
        
        try:
            logger.info("Loading MedicalAudioClassifier binary model...")
            
            # Build model with 2 output classes
            self.model = MedicalAudioClassifier(num_classes=NUM_CLASSES, dropout=0.0)
            
            if checkpoint_path is None:
                checkpoint_path = PROJECT_ROOT / "medical_audio_classifier" / "checkpoints" / "best_model_binary.pth"
            
            checkpoint_path = Path(checkpoint_path)
            
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
            
            ckpt_num_classes = checkpoint.get('num_classes', None)
            if ckpt_num_classes is not None and ckpt_num_classes == NUM_CLASSES:
                self.model.load_state_dict(state_dict, strict=True)
            else:
                filtered_dict = {}
                for k, v in state_dict.items():
                    if 'classifier.5' not in k:
                        filtered_dict[k] = v
                self.model.load_state_dict(filtered_dict, strict=False)
            
            self.model.eval()
            self.model.to(DEVICE)
            
            self.load_time_ms = (time.time() - start_time) * 1000
            self.loaded = True
            self.checkpoint_hash = checkpoint.get('checkpoint_hash', 'unknown')
            
            logger.info(f"Model loaded successfully in {self.load_time_ms:.2f}ms")
            logger.info(f"Classes: {CLASS_NAMES}")
            logger.info(f"Device: {DEVICE}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _load_threshold_config(self):
        try:
            if THRESHOLD_CONFIG_PATH.exists():
                with open(THRESHOLD_CONFIG_PATH, 'r') as f:
                    cfg = json.load(f)
                self.calibrated_threshold = cfg.get('threshold', 0.5)
                logger.info(f"Loaded calibrated threshold: {self.calibrated_threshold:.2f}")
        except Exception:
            self.calibrated_threshold = 0.5
    
    def _check_uncertainty(self, probabilities):
        confidence, pred_class = torch.max(probabilities, dim=1)
        conf = confidence.item()
        entropy = -(probabilities * torch.log(probabilities + 1e-8)).sum(dim=1).item()
        max_entropy = np.log(NUM_CLASSES)
        entropy_ratio = entropy / max_entropy
        is_uncertain = conf < UNCERTAINTY_THRESHOLD or entropy_ratio > ENTROPY_RATIO_THRESHOLD
        return bool(is_uncertain), conf, round(entropy_ratio, 3)
    
    def _audio_to_mel(self, audio_data, sample_rate=SAMPLE_RATE):
        """Convert audio to mel spectrogram (MUST match training preprocessing)."""
        try:
            import librosa
            
            audio_float = audio_data.astype(np.float32)
            
            if audio_float.ndim > 1:
                audio_float = audio_float.mean(axis=1)
            
            # Normalize
            max_val = np.max(np.abs(audio_float))
            if max_val > 1e-6:
                audio_float = audio_float / (max_val + 1e-8)
            
            # Generate mel spectrogram (128 mel bins)
            mel = librosa.feature.melspectrogram(
                y=audio_float,
                sr=sample_rate,
                n_mels=N_MELS,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH
            )
            
            # Convert to dB
            mel_db = librosa.power_to_db(mel, ref=np.max)
            mel_db = np.clip(mel_db, -80, 0)
            
            # Normalize to [0, 1]
            mel_min = mel_db.min()
            mel_max = mel_db.max()
            if mel_max - mel_min > 1e-6:
                mel_norm = (mel_db - mel_min) / (mel_max - mel_min)
            else:
                mel_norm = np.zeros_like(mel_db)
            
            mel_norm = np.clip(mel_norm, 0.0, 1.0)
            
            # Resize to target shape (128, 313)
            h, w = mel_norm.shape
            target_h, target_w = TARGET_SHAPE
            
            if h != target_h or w != target_w:
                from scipy.ndimage import zoom
                zoom_h = target_h / h
                zoom_w = target_w / w
                mel_norm = zoom(mel_norm, (zoom_h, zoom_w), order=1)
            
            if mel_norm.shape != TARGET_SHAPE:
                padded = np.zeros(TARGET_SHAPE, dtype=np.float32)
                h = min(mel_norm.shape[0], TARGET_SHAPE[0])
                w = min(mel_norm.shape[1], TARGET_SHAPE[1])
                padded[:h, :w] = mel_norm[:h, :w]
                mel_norm = padded
            
            return torch.FloatTensor(mel_norm).unsqueeze(0).unsqueeze(0)
            
        except ImportError:
            logger.warning("librosa not available, using scipy fallback")
            return self._audio_to_mel_scipy(audio_data, sample_rate)
    
    def _audio_to_mel_scipy(self, audio_data, sample_rate=SAMPLE_RATE):
        """Fallback using scipy."""
        from scipy import signal
        
        audio_float = audio_data.astype(np.float32)
        if audio_float.ndim > 1:
            audio_float = audio_float.mean(axis=1)
        
        audio_float = audio_float / (np.max(np.abs(audio_float)) + 1e-8)
        
        frequencies, times, spec = signal.spectrogram(
            audio_float, fs=sample_rate, nperseg=N_FFT, noverlap=HOP_LENGTH, mode='magnitude'
        )
        
        # Resize to target
        spec_resized = np.zeros((N_MELS, 313))
        min_h = min(spec.shape[0], N_MELS)
        min_w = min(spec.shape[1], 313)
        spec_resized[:min_h, :min_w] = spec[:min_h, :min_w]
        
        if spec_resized.max() > 1e-6:
            spec_resized = spec_resized / spec_resized.max()
        
        return torch.FloatTensor(spec_resized).unsqueeze(0).unsqueeze(0)
    
    def _read_audio(self, filepath):
        """Read WAV file."""
        try:
            with wave.open(str(filepath), 'rb') as wav:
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
            logger.error(f"Failed to read audio: {e}")
            raise
    
    def analyze(self, audio_path, save_path=None):
        """
        Analyze respiratory sound from file.
        
        Args:
            audio_path: Path to audio file
            save_path: Optional path to save processed audio
        
        Returns:
            dict: Analysis result with diagnosis and recommendations
        """
        if not self.loaded:
            self.load_model()
        
        start_time = time.time()
        
        try:
            audio_path = Path(audio_path)
            
            if not audio_path.exists():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            
            audio_data, sample_rate = self._read_audio(audio_path)
            
            mel_spectrogram = self._audio_to_mel(audio_data, sample_rate)
            mel_spectrogram = mel_spectrogram.to(DEVICE)
            
            with torch.no_grad():
                logits = self.model(mel_spectrogram)
                
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    raise ValueError("Model produced invalid output")
                
                probabilities = torch.softmax(logits, dim=1)
                is_uncertain, confidence_value, entropy_ratio = self._check_uncertainty(probabilities)
                predicted_class = probabilities.argmax(1)
            
            prediction = CLASS_NAMES[predicted_class.item()]
            
            if is_uncertain:
                logger.warning(f"Uncertain audio prediction: {prediction} ({confidence_value*100:.1f}%) entropy_ratio={entropy_ratio}")
            
            probs = probabilities[0].cpu().numpy()
            
            inference_time = (time.time() - start_time) * 1000
            self.inference_count += 1
            
            treatment_info = TREATMENT_RECOMENDATIONS.get(prediction, TREATMENT_RECOMENDATIONS["Respiratory_Condition"])
            
            result = {
                "classification": prediction if not is_uncertain else f"Uncertain - {prediction}",
                "diagnosis": f"Respiratory condition: {prediction}" if not is_uncertain else "Classification uncertain",
                "is_uncertain": bool(is_uncertain),
                "entropy_ratio": entropy_ratio,
                "confidence": round(confidence_value * 100, 2),
                "severity": treatment_info["severity"] if not is_uncertain else "unknown",
                "treatment_recommendations": treatment_info["treatment"] if not is_uncertain else "Classification uncertain. Consult a pulmonologist for proper evaluation.",
                "recommendations": treatment_info["recommendations"] if not is_uncertain else ["Consult a pulmonologist for proper evaluation"],
                "inference_time_ms": round(inference_time, 2),
                "model_name": self.MODEL_NAME,
                "model_version": self.MODEL_VERSION,
                "device": str(DEVICE),
                "audio_features": {
                    "sample_rate": sample_rate,
                    "duration_sec": round(len(audio_data) / sample_rate, 2),
                    "probabilities": {
                        CLASS_NAMES[i]: round(float(probs[i]) * 100, 2) for i in range(len(CLASS_NAMES))
                    }
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            return {
                "classification": "Error",
                "diagnosis": "Analysis failed",
                "confidence": 0,
                "severity": "unknown",
                "treatment_recommendations": f"Unable to analyze audio: {str(e)}",
                "recommendations": ["Please try again with a valid audio recording"],
                "error": str(e)
            }
    
    def analyze_array(self, audio_data, sample_rate=SAMPLE_RATE, save_path=None):
        """
        Analyze respiratory sound from numpy array.
        
        Args:
            audio_data: Audio samples as numpy array
            sample_rate: Sample rate of audio
            save_path: Optional path to save audio
        
        Returns:
            dict: Analysis result
        """
        if audio_data is None or len(audio_data) == 0:
            return {
                "classification": "Error",
                "diagnosis": "No audio data",
                "confidence": 0,
                "severity": "unknown",
                "treatment_recommendations": "Unable to analyze - no audio data provided.",
                "recommendations": ["Please provide valid audio data"]
            }
        
        if not self.loaded:
            self.load_model()
        
        start_time = time.time()
        
        try:
            audio_float = np.asarray(audio_data, dtype=np.float32)
            
            if len(audio_float) > sample_rate * MAX_AUDIO_SEC:
                audio_float = audio_float[:sample_rate * MAX_AUDIO_SEC]
            
            mel_spectrogram = self._audio_to_mel(audio_float, sample_rate)
            mel_spectrogram = mel_spectrogram.to(DEVICE)
            
            with torch.no_grad():
                logits = self.model(mel_spectrogram)
                
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    raise ValueError("Model produced invalid output")
                
                probabilities = torch.softmax(logits, dim=1)
                is_uncertain, confidence_value, entropy_ratio = self._check_uncertainty(probabilities)
                predicted_class = probabilities.argmax(1)
            
            prediction = CLASS_NAMES[predicted_class.item()]
            probs = probabilities[0].cpu().numpy()
            
            inference_time = (time.time() - start_time) * 1000
            self.inference_count += 1
            
            treatment_info = TREATMENT_RECOMENDATIONS.get(prediction, TREATMENT_RECOMENDATIONS["Respiratory_Condition"])
            
            result = {
                "classification": prediction if not is_uncertain else f"Uncertain - {prediction}",
                "diagnosis": f"Respiratory condition: {prediction}" if not is_uncertain else "Classification uncertain",
                "is_uncertain": bool(is_uncertain),
                "entropy_ratio": entropy_ratio,
                "confidence": round(confidence_value * 100, 2),
                "severity": treatment_info["severity"] if not is_uncertain else "unknown",
                "treatment_recommendations": treatment_info["treatment"] if not is_uncertain else "Classification uncertain. Consult a pulmonologist for proper evaluation.",
                "recommendations": treatment_info["recommendations"] if not is_uncertain else ["Consult a pulmonologist for proper evaluation"],
                "inference_time_ms": round(inference_time, 2),
                "model_name": self.MODEL_NAME,
                "model_version": self.MODEL_VERSION,
                "device": str(DEVICE),
                "audio_features": {
                    "sample_rate": sample_rate,
                    "duration_sec": round(len(audio_float) / sample_rate, 2),
                    "probabilities": {
                        CLASS_NAMES[i]: round(float(probs[i]) * 100, 2) for i in range(len(CLASS_NAMES))
                    }
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Array analysis failed: {e}")
            return {
                "classification": "Error",
                "diagnosis": "Analysis failed",
                "confidence": 0,
                "severity": "unknown",
                "treatment_recommendations": f"Unable to analyze audio: {str(e)}",
                "recommendations": ["Please try again with valid audio data"],
                "error": str(e)
            }
