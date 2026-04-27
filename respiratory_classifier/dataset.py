import numpy as np
import librosa
import torch
import pandas as pd
from torch.utils.data import Dataset
from pathlib import Path
from scipy.ndimage import zoom
from config import (
    SAMPLE_RATE,
    N_MELS,
    N_FFT,
    HOP_LENGTH,
    MAX_AUDIO_SEC,
    TARGET_SHAPE,
    NUM_CLASSES,
    CLASS_NAMES,
    ANNOTATION_DIR,
    COSWARA_AUDIO_DIR,
)


class RespiratoryDataset(Dataset):
    def __init__(
        self,
        audio_dir,
        annotation_dir=None,
        augment=False,
        sample_rate=SAMPLE_RATE,
        n_mels=N_MELS,
        target_shape=TARGET_SHAPE,
    ):
        self.audio_dir = Path(audio_dir)
        self.annotation_dir = Path(annotation_dir) if annotation_dir else ANNOTATION_DIR
        self.augment = augment
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.target_shape = target_shape
        self.samples = []
        self.corrupted_files = []
        self._scan()
        self._log_stats()

    def _scan(self):
        if not self.audio_dir.exists():
            print(f"[WARN] Audio dir not found: {self.audio_dir}")
            return
        for wav_file in sorted(self.audio_dir.glob("*.wav")):
            label = self._get_label(wav_file)
            if label is not None:
                self.samples.append({"path": str(wav_file), "label": label, "name": wav_file.name})

    def _get_label(self, wav_file):
        txt_file = self.annotation_dir / (wav_file.stem + ".txt")
        if not txt_file.exists():
            return 0
        try:
            has_crackle = 0
            has_wheeze = 0
            with open(txt_file, "r") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 4:
                        has_crackle = max(has_crackle, int(parts[2]))
                        has_wheeze = max(has_wheeze, int(parts[3]))
            if has_crackle and has_wheeze:
                return 3
            elif has_wheeze:
                return 1
            elif has_crackle:
                return 2
            else:
                return 0
        except Exception:
            return None

    def _log_stats(self):
        from collections import Counter

        counts = Counter(s["label"] for s in self.samples)
        print(f"[Dataset] {self.audio_dir.name}: {len(self.samples)} samples")
        for i in range(NUM_CLASSES):
            print(f"  {CLASS_NAMES[i]}: {counts.get(i, 0)}")
        if self.corrupted_files:
            print(f"  Corrupted files skipped: {len(self.corrupted_files)}")

    def __len__(self):
        return len(self.samples)

    def _load_audio(self, path):
        target_len = int(self.sample_rate * MAX_AUDIO_SEC)
        try:
            audio, sr = librosa.load(path, sr=self.sample_rate, duration=MAX_AUDIO_SEC, mono=True)
        except Exception as e:
            self.corrupted_files.append(path)
            print(f"[WARN] Corrupted audio, using silence: {path} - {e}")
            return np.zeros(target_len, dtype=np.float32)

        if len(audio) == 0:
            return np.zeros(target_len, dtype=np.float32)

        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)), mode="reflect")
        else:
            audio = audio[:target_len]

        max_val = np.max(np.abs(audio))
        if max_val > 1e-6:
            audio = audio / max_val
        else:
            audio = np.zeros_like(audio)

        return audio.astype(np.float32)

    def _augment(self, audio):
        if not self.augment:
            return audio

        r = np.random.random()
        if r < 0.2:
            factor = np.random.uniform(0.9, 1.1)
            try:
                audio = librosa.effects.time_stretch(audio, rate=factor)
                target_len = int(self.sample_rate * MAX_AUDIO_SEC)
                if len(audio) < target_len:
                    audio = np.pad(audio, (0, target_len - len(audio)), mode="reflect")
                else:
                    audio = audio[:target_len]
            except Exception:
                pass
        elif r < 0.4:
            try:
                steps = np.random.randint(-2, 3)
                audio = librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=steps)
            except Exception:
                pass
        elif r < 0.6:
            noise = np.random.randn(len(audio)) * np.random.uniform(0.001, 0.01)
            audio = audio + noise.astype(np.float32)
        elif r < 0.75:
            gain = np.random.uniform(0.7, 1.3)
            audio = audio * gain

        max_val = np.max(np.abs(audio))
        if max_val > 1e-6:
            audio = audio / max_val
        return audio.astype(np.float32)

    def _audio_to_mel(self, audio):
        try:
            mel = librosa.feature.melspectrogram(
                y=audio, sr=self.sample_rate, n_mels=self.n_mels, n_fft=N_FFT, hop_length=HOP_LENGTH
            )
            mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)

            if np.isnan(mel_db).any() or np.isinf(mel_db).any():
                mel_db = np.nan_to_num(mel_db, nan=0.0, posinf=0.0, neginf=-80.0)

            mel_min = mel_db.min()
            mel_max = mel_db.max()
            rng = mel_max - mel_min
            if rng > 1e-6:
                mel_norm = (mel_db - mel_min) / rng
            else:
                mel_norm = np.zeros_like(mel_db)

            mel_norm = np.clip(mel_norm, 0.0, 1.0)

            if mel_norm.shape != self.target_shape:
                mel_norm = zoom(
                    mel_norm,
                    (self.target_shape[0] / mel_norm.shape[0], self.target_shape[1] / mel_norm.shape[1]),
                    order=1,
                )

            if mel_norm.shape != self.target_shape:
                padded = np.zeros(self.target_shape, dtype=np.float32)
                h = min(mel_norm.shape[0], self.target_shape[0])
                w = min(mel_norm.shape[1], self.target_shape[1])
                padded[:h, :w] = mel_norm[:h, :w]
                mel_norm = padded

        except Exception as e:
            print(f"[WARN] Mel extraction failed, using zeros: {e}")
            mel_norm = np.zeros(self.target_shape, dtype=np.float32)

        return mel_norm.astype(np.float32)

    def __getitem__(self, idx):
        s = self.samples[idx]
        audio = self._load_audio(s["path"])
        audio = self._augment(audio)
        mel = self._audio_to_mel(audio)
        mel_tensor = torch.from_numpy(mel).unsqueeze(0).float()
        label_tensor = torch.tensor(s["label"], dtype=torch.long)
        return {"mel": mel_tensor, "label": label_tensor, "name": s["name"]}


def collate_fn(batch):
    mels = torch.stack([item["mel"] for item in batch])
    labels = torch.stack([item["label"] for item in batch])
    names = [item["name"] for item in batch]
    return {"mel": mels, "label": labels, "name": names}


class CoswaraDataset(Dataset):
    def __init__(self, split="train", target_shape=TARGET_SHAPE, sample_rate=SAMPLE_RATE, augment=False):
        self.split = split
        self.target_shape = target_shape
        self.sample_rate = sample_rate
        self.augment = augment
        self.n_mels = N_MELS
        self.samples = []
        self._scan()

    def _scan(self):
        audio_dir = COSWARA_AUDIO_DIR / self.split
        if not audio_dir.exists():
            print(f"[WARN] Coswara {self.split} audio dir not found: {audio_dir}")
            return
        # Load all parquet files in the split directory
        parquet_files = sorted(audio_dir.glob("*.parquet"))
        for pq_file in parquet_files:
            try:
                df = pd.read_parquet(pq_file)
                for _, row in df.iterrows():
                    audio_entry = row["audio"]
                    if audio_entry is None or audio_entry.get("bytes") is None:
                        continue
                    # Get label (assumes 'label' column exists; map to 0-3 per CLASS_NAMES)
                    # If no label column, use mapping from covid_status + audio_type (placeholder)
                    label = self._get_label(row)
                    if label is None:
                        continue
                    self.samples.append({
                        "audio_bytes": audio_entry["bytes"],
                        "label": label,
                        "participant_id": row["participant_id"],
                        "audio_type": row["audio_type"]
                    })
            except Exception as e:
                print(f"[WARN] Failed to load {pq_file}: {e}")
        print(f"[Coswara {self.split}] Loaded {len(self.samples)} samples")

    def _get_label(self, row):
        # Placeholder label mapping: adjust based on your Coswara label convention
        # Assumes 'label' column exists with values matching CLASS_NAMES indices
        if "label" in row:
            return int(row["label"])
        # Fallback: map covid_status + audio_type to 4 classes (override this as needed)
        covid_status = row.get("covid_status", "healthy")
        audio_type = row.get("audio_type", "")
        if covid_status == "healthy":
            return 0  # Normal
        # Placeholder: adjust based on actual crackle/wheeze annotations
        return 0

    def _load_audio_from_bytes(self, audio_bytes):
        import io
        try:
            # Audio bytes are WAV format (starts with RIFF)
            with io.BytesIO(audio_bytes) as f:
                audio, sr = librosa.load(f, sr=self.sample_rate, duration=MAX_AUDIO_SEC, mono=True)
            # Pad/trim to fixed length
            target_len = int(self.sample_rate * MAX_AUDIO_SEC)
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)), mode="reflect")
            else:
                audio = audio[:target_len]
            return audio, sr
        except Exception as e:
            print(f"[WARN] Failed to load audio from bytes: {e}")
            return np.zeros(int(self.sample_rate * MAX_AUDIO_SEC), dtype=np.float32), self.sample_rate

    def _augment(self, audio):
        if not self.augment:
            return audio
        r = np.random.random()
        if r < 0.2:
            factor = np.random.uniform(0.9, 1.1)
            try:
                audio = librosa.effects.time_stretch(audio, rate=factor)
                target_len = int(self.sample_rate * MAX_AUDIO_SEC)
                if len(audio) < target_len:
                    audio = np.pad(audio, (0, target_len - len(audio)), mode="reflect")
                else:
                    audio = audio[:target_len]
            except Exception:
                pass
        elif r < 0.4:
            try:
                steps = np.random.randint(-2, 3)
                audio = librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=steps)
            except Exception:
                pass
        elif r < 0.6:
            noise = np.random.randn(len(audio)) * np.random.uniform(0.001, 0.01)
            audio = audio + noise.astype(np.float32)
        elif r < 0.75:
            gain = np.random.uniform(0.7, 1.3)
            audio = audio * gain
        max_val = np.max(np.abs(audio))
        if max_val > 1e-6:
            audio = audio / max_val
        return audio.astype(np.float32)

    def _audio_to_mel(self, audio):
        try:
            mel = librosa.feature.melspectrogram(
                y=audio, sr=self.sample_rate, n_mels=self.n_mels, n_fft=N_FFT, hop_length=HOP_LENGTH
            )
            mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
            if np.isnan(mel_db).any() or np.isinf(mel_db).any():
                mel_db = np.nan_to_num(mel_db, nan=0.0, posinf=0.0, neginf=-80.0)
            mel_min = mel_db.min()
            mel_max = mel_db.max()
            rng = mel_max - mel_min
            if rng > 1e-6:
                mel_norm = (mel_db - mel_min) / rng
            else:
                mel_norm = np.zeros_like(mel_db)
            mel_norm = np.clip(mel_norm, 0.0, 1.0)
            if mel_norm.shape != self.target_shape:
                from scipy.ndimage import zoom
                mel_norm = zoom(
                    mel_norm,
                    (self.target_shape[0] / mel_norm.shape[0], self.target_shape[1] / mel_norm.shape[1]),
                    order=1,
                )
            if mel_norm.shape != self.target_shape:
                padded = np.zeros(self.target_shape, dtype=np.float32)
                h = min(mel_norm.shape[0], self.target_shape[0])
                w = min(mel_norm.shape[1], self.target_shape[1])
                padded[:h, :w] = mel_norm[:h, :w]
                mel_norm = padded
        except Exception as e:
            print(f"[WARN] Mel extraction failed: {e}")
            mel_norm = np.zeros(self.target_shape, dtype=np.float32)
        return mel_norm.astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        audio, sr = self._load_audio_from_bytes(s["audio_bytes"])
        audio = self._augment(audio)
        mel = self._audio_to_mel(audio)
        mel_tensor = torch.from_numpy(mel).unsqueeze(0).float()
        label_tensor = torch.tensor(s["label"], dtype=torch.long)
        return {"mel": mel_tensor, "label": label_tensor, "name": s["participant_id"]}
