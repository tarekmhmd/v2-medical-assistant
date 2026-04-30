import sys
import torch
import librosa
import numpy as np
from pathlib import Path
import io

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from config import BEST_MODEL_PATH, NUM_CLASSES, CLASS_NAMES, SAMPLE_RATE, N_MELS, N_FFT, HOP_LENGTH, MAX_AUDIO_SEC, TARGET_SHAPE
from model import build_model
from utils import get_device


class RespiratoryInference:
    def __init__(self, checkpoint_path=BEST_MODEL_PATH):
        self.device, _, _ = get_device()
        self.model = build_model(num_classes=NUM_CLASSES, device=self.device)
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.target_len = int(SAMPLE_RATE * MAX_AUDIO_SEC)

    def preprocess_audio(self, audio_input):
        if isinstance(audio_input, (str, Path)):
            audio, _ = librosa.load(audio_input, sr=SAMPLE_RATE, duration=MAX_AUDIO_SEC, mono=True)
        else:
            with io.BytesIO(audio_input) as f:
                audio, _ = librosa.load(f, sr=SAMPLE_RATE, duration=MAX_AUDIO_SEC, mono=True)
        if len(audio) < self.target_len:
            audio = np.pad(audio, (0, self.target_len - len(audio)), mode="reflect")
        else:
            audio = audio[:self.target_len]
        max_val = np.max(np.abs(audio))
        if max_val > 1e-6:
            audio = audio / max_val
        mel = librosa.feature.melspectrogram(
            y=audio, sr=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
        )
        mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
        mel_min = mel_db.min()
        mel_max = mel_db.max()
        rng = mel_max - mel_min
        if rng > 1e-6:
            mel_norm = (mel_db - mel_min) / rng
        else:
            mel_norm = np.zeros_like(mel_db)
        mel_norm = np.clip(mel_norm, 0.0, 1.0)
        from scipy.ndimage import zoom
        mel_norm = zoom(mel_norm, (TARGET_SHAPE[0] / mel_norm.shape[0], TARGET_SHAPE[1] / mel_norm.shape[1]), order=1)
        return torch.from_numpy(mel_norm).unsqueeze(0).unsqueeze(0).float().to(self.device)

    def predict(self, audio_input):
        mel_tensor = self.preprocess_audio(audio_input)
        with torch.no_grad():
            outputs = self.model(mel_tensor)
            probs = torch.softmax(outputs, dim=1)
            class_idx = outputs.argmax(1).item()
            confidence = probs[0, class_idx].item()
        return {
            "class": CLASS_NAMES[class_idx],
            "class_idx": class_idx,
            "confidence": confidence,
            "probabilities": {CLASS_NAMES[i]: probs[0, i].item() for i in range(NUM_CLASSES)}
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=str, required=True, help="Path to audio file (.wav)")
    args = parser.parse_args()

    inferencer = RespiratoryInference()
    result = inferencer.predict(args.audio)
    print(f"Prediction: {result['class']}")
    print(f"Confidence: {result['confidence']:.2f}")
    print(f"Probabilities: {result['probabilities']}")
