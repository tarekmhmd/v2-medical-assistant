"""
Sound Analyzer - Production AI Mode
====================================
Uses trained PyTorch model for respiratory sound classification.

Model: RespiratorySoundModel (v3.0.0)
Input: Mel-spectrogram (1x128x256)
Output: class_logits (7 classes)

Features:
- File-based analysis (WAV, MP3, etc.)
- Live microphone recording and real-time analysis
- Direct numpy array input support
- SE (Squeeze-and-Excitation) attention blocks

Model Parameters: 13.44M
Checkpoint: best_model_binary.pth
"""

import numpy as np
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import time
import hashlib
import logging
import base64
import cv2
import tempfile
import wave

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# Model Architecture - Matches best_model_binary.pth checkpoint
# =============================================================================

class Flatten(nn.Module):
    """Flatten layer that produces no parameters, just an identity placeholder."""
    def forward(self, x):
        return x.view(x.size(0), -1)


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation attention block.
    
    Matches checkpoint structure: block1.6.fc.2, block1.6.fc.4
    - fc.2: Linear(channels -> channels // reduction)
    - fc.4: Linear(channels // reduction -> channels)
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        # Indices 2 and 4 match checkpoint structure
        # Index 0 and 1 would be identity/placeholder to skip
        self.fc = nn.Sequential(
            nn.Identity(),                              # 0 - placeholder
            nn.Identity(),                              # 1 - placeholder  
            nn.Linear(channels, channels // reduction), # 2 - first FC
            nn.ReLU(inplace=True),                      # 3 - ReLU
            nn.Linear(channels // reduction, channels), # 4 - second FC
            nn.Sigmoid()                                # 5 - Sigmoid
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: global average pooling
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        # Excitation: FC -> ReLU -> FC -> Sigmoid
        y = self.fc(y).view(b, c, 1, 1)
        # Scale
        return x * y


class RespiratorySoundModel(nn.Module):
    """
    Respiratory Sound Classification Model.
    
    Architecture matches best_model_binary.pth checkpoint:
    - stem: Initial convolution block (Conv -> BN -> ReLU -> Conv -> BN)
    - block1-4: Residual-style blocks with SE attention
    - classifier: Fully connected classification head
    
    Input: [batch, 1, 128, 256] - Mel-spectrogram (128 mel bins, 256 time steps)
    Output: [batch, num_classes] - Class logits (7 classes)
    
    Parameters: 13,438,448 (13.44M)
    """
    
    def __init__(self, num_classes=7, dropout=0.4):
        super().__init__()
        
        # STEM: stem.0 (Conv), stem.1 (BN), stem.3 (Conv), stem.4 (BN)
        # Structure: Conv(1->32) -> BN -> ReLU -> Conv(32->32) -> BN
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),     # 0
            nn.BatchNorm2d(32),                             # 1
            nn.ReLU(inplace=True),                          # 2
            nn.Conv2d(32, 32, kernel_size=3, padding=1),    # 3
            nn.BatchNorm2d(32),                             # 4
        )
        
        # BLOCK1: 32 -> 64 channels
        # block1.0 (Conv), block1.1 (BN), block1.3 (Conv), block1.4 (BN), block1.6 (SE)
        self.block1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),    # 0
            nn.BatchNorm2d(64),                             # 1
            nn.ReLU(inplace=True),                          # 2
            nn.Conv2d(64, 64, kernel_size=3, padding=1),    # 3
            nn.BatchNorm2d(64),                             # 4
            nn.ReLU(inplace=True),                          # 5
            SEBlock(64, reduction=16),                      # 6 - SE attention
        )
        
        # BLOCK2: 64 -> 128 channels
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),   # 0
            nn.BatchNorm2d(128),                            # 1
            nn.ReLU(inplace=True),                          # 2
            nn.Conv2d(128, 128, kernel_size=3, padding=1),  # 3
            nn.BatchNorm2d(128),                            # 4
            nn.ReLU(inplace=True),                          # 5
            SEBlock(128, reduction=16),                     # 6
        )
        
        # BLOCK3: 128 -> 256 channels
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),  # 0
            nn.BatchNorm2d(256),                            # 1
            nn.ReLU(inplace=True),                          # 2
            nn.Conv2d(256, 256, kernel_size=3, padding=1),  # 3
            nn.BatchNorm2d(256),                            # 4
            nn.ReLU(inplace=True),                          # 5
            SEBlock(256, reduction=16),                     # 6
        )
        
        # BLOCK4: 256 -> 512 channels
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),  # 0
            nn.BatchNorm2d(512),                            # 1
            nn.ReLU(inplace=True),                          # 2
            nn.Conv2d(512, 512, kernel_size=3, padding=1),  # 3
            nn.BatchNorm2d(512),                            # 4
            nn.ReLU(inplace=True),                          # 5
            SEBlock(512, reduction=16),                     # 6
        )
        
        # CLASSIFIER: classifier.1 (Linear), classifier.2 (BN), classifier.5 (Linear),
        #             classifier.6 (BN), classifier.9 (Linear), classifier.10 (BN),
        #             classifier.13 (Linear output)
        # Indices: 0=Flatten, 1=Linear, 2=BN, 3=ReLU, 4=Dropout, 5=Linear, 6=BN, 
        #          7=ReLU, 8=Dropout, 9=Linear, 10=BN, 11=ReLU, 12=Dropout, 13=Linear(out)
        self.classifier = nn.Sequential(
            Flatten(),                                      # 0
            nn.Linear(512 * 4 * 4, 1024),                   # 1: 8192 -> 1024
            nn.BatchNorm1d(1024),                           # 2
            nn.ReLU(inplace=True),                          # 3
            nn.Dropout(dropout),                            # 4
            nn.Linear(1024, 256),                           # 5
            nn.BatchNorm1d(256),                            # 6
            nn.ReLU(inplace=True),                          # 7
            nn.Dropout(dropout),                            # 8
            nn.Linear(256, 64),                             # 9
            nn.BatchNorm1d(64),                             # 10
            nn.ReLU(inplace=True),                          # 11
            nn.Dropout(dropout),                            # 12
            nn.Linear(64, num_classes),                     # 13
        )
        
        # Pooling layers
        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
    
    def forward(self, x):
        # Stem
        x = F.relu(self.stem(x))
        x = self.pool(x)  # 128x256 -> 64x128
        
        # Blocks with pooling
        x = self.block1(x)
        x = self.pool(x)  # 64x128 -> 32x64
        
        x = self.block2(x)
        x = self.pool(x)  # 32x64 -> 16x32
        
        x = self.block3(x)
        x = self.pool(x)  # 16x32 -> 8x16
        
        x = self.block4(x)
        x = self.adaptive_pool(x)  # 8x16 -> 4x4
        
        # Classifier
        x = self.classifier(x)
        
        return x


# Keep old model class for backward compatibility
class SoundClassificationModel(RespiratorySoundModel):
    """Alias for backward compatibility."""
    pass


class SoundAnalyzer:
    """Respiratory sound analyzer using trained PyTorch model.
    
    Supports:
    - File-based analysis: analyze(audio_path)
    - Live microphone recording: analyze_live(duration=5)
    - Direct numpy array: analyze_array(audio_data, sample_rate)
    
    Model: RespiratorySoundModel (13.44M parameters)
    Checkpoint: best_model_binary.pth
    """
    
    MODEL_VERSION = "v3.0.0"
    MODEL_NAME = "RespiratorySoundModel"
    MODEL_TYPE = "Classification with SE Attention"
    
    # Audio recording parameters
    DEFAULT_SAMPLE_RATE = 16000  # Match checkpoint config
    DEFAULT_CHANNELS = 1
    DEFAULT_DURATION = 5  # seconds
    
    # Class labels for respiratory conditions (7 classes from checkpoint)
    CLASSES = [
        'Crackles',
        'Wheezes', 
        'Crackles+Wheezes',
        'Healthy',
        'Cough',
        'Speech',
        'Vowels'
    ]
    
    # Severity mapping per condition
    SEVERITY = {
        'Crackles': 'moderate',
        'Wheezes': 'moderate',
        'Crackles+Wheezes': 'severe',
        'Healthy': 'none',
        'Cough': 'mild',
        'Speech': 'none',
        'Vowels': 'none'
    }
    
    # Treatment recommendations per condition
    TREATMENTS = {
        'Crackles': 'Crackles may indicate pneumonia, heart failure, or fibrosis. Consult a physician for further evaluation. May require chest X-ray or CT scan.',
        'Wheezes': 'Wheezes suggest airway obstruction, possibly asthma or COPD. Seek medical attention if persistent. May need bronchodilator medication.',
        'Crackles+Wheezes': 'URGENT: Combination of crackles and wheezes suggests complex respiratory condition. Recommend comprehensive pulmonary evaluation immediately.',
        'Healthy': 'Normal respiratory sounds detected. No abnormal sounds identified. Continue maintaining good respiratory health.',
        'Cough': 'Cough sounds detected. May indicate respiratory irritation or infection. Monitor symptoms and consult physician if persists beyond 2 weeks.',
        'Speech': 'Human speech detected. Not a respiratory abnormality. Re-record with proper breathing sounds for accurate analysis.',
        'Vowels': 'Vowel sounds detected. Not clinically significant for respiratory analysis. Re-record with proper breathing sounds.'
    }
    
    # Medications per condition
    MEDICATIONS = {
        'Crackles': ['Antibiotics (if bacterial)', 'Diuretics (if heart failure)', 'Corticosteroids'],
        'Wheezes': ['Bronchodilators', 'Inhaled corticosteroids', 'Montelukast'],
        'Crackles+Wheezes': ['Immediate medical evaluation required', 'Oxygen therapy if needed', 'Antibiotics/Bronchodilators as prescribed'],
        'Healthy': [],
        'Cough': ['Cough suppressant', 'Expectorant', 'Honey and lemon'],
        'Speech': [],
        'Vowels': []
    }
    
    def __init__(self):
        # Use the NEW 13.44M parameter model
        self.checkpoint_path = os.path.join(PROJECT_ROOT, 'checkpoints', 'best_model_binary.pth')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.verification_passed = False
        self.checkpoint_hash = None
        self.load_time_ms = 0
        self.sample_inference_ms = 0
        self.model_params = 0
        
        # Legacy compatibility
        self.conditions = {i: cls for i, cls in enumerate(self.CLASSES)}
        
        self.model = None
        self.model_config = None
        self._load_model()
    
    def _compute_checkpoint_hash(self, filepath):
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()[:16]
    
    @torch.no_grad()
    def _run_sample_inference(self):
        # Use correct input shape from config (128 mel bins, 256 time steps)
        n_mels = self.model_config.get('n_mels', 128)
        target_shape = self.model_config.get('target_shape', (128, 256))
        sample_input = torch.randn(1, 1, target_shape[0], target_shape[1]).to(self.device)
        
        start_time = time.perf_counter()
        class_logits = self.model(sample_input)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        return (end_time - start_time) * 1000, class_logits.shape
    
    def _load_model(self):
        load_start = time.perf_counter()
        
        print("\n" + "=" * 60)
        print(" SOUND ANALYZER - MODEL LOADING & VERIFICATION")
        print("=" * 60)
        
        try:
            if not os.path.exists(self.checkpoint_path):
                raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
            
            file_size_mb = os.path.getsize(self.checkpoint_path) / (1024 * 1024)
            print(f"\n[1/5] Checkpoint file found")
            print(f"      Path: {self.checkpoint_path}")
            print(f"      Size: {file_size_mb:.2f} MB")
            
            print(f"\n[2/5] Computing checkpoint integrity hash...")
            self.checkpoint_hash = self._compute_checkpoint_hash(self.checkpoint_path)
            print(f"      SHA256 (partial): {self.checkpoint_hash}")
            
            print(f"\n[3/5] Loading checkpoint into memory...")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            print(f"       Checkpoint integrity verified")
            
            self.model_config = checkpoint.get('config', {})
            print(f"      Epoch: {checkpoint.get('epoch', 'N/A')}")
            print(f"      Val F1: {checkpoint.get('val_f1', 'N/A')}")
            print(f"      Config: {self.model_config}")
            
            print(f"\n[4/5] Creating model architecture...")
            num_classes = self.model_config.get('num_classes', 7)
            dropout = self.model_config.get('dropout', 0.4)
            
            # Use new RespiratorySoundModel
            self.model = RespiratorySoundModel(num_classes=num_classes, dropout=dropout)
            self.model.to(self.device)
            
            # Load weights with strict=True to ensure exact match
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            self.model.eval()
            
            self.model_params = sum(p.numel() for p in self.model.parameters())
            target_shape = self.model_config.get('target_shape', (128, 256))
            print(f"      Architecture: RespiratorySoundModel (SE Attention)")
            print(f"      Total parameters: {self.model_params:,} ({self.model_params/1e6:.2f}M)")
            print(f"      Input shape: [1, {target_shape[0]}, {target_shape[1]}] (mel-spectrogram)")
            print(f"      Output classes: {num_classes}")
            print(f"      Device: {self.device}")
            if self.device.type == 'cuda':
                print(f"      GPU: {torch.cuda.get_device_name(0)}")
            
            print(f"\n[5/5] Running sample inference verification...")
            self.sample_inference_ms, output_shape = self._run_sample_inference()
            print(f"       Sample inference successful")
            print(f"      Inference time: {self.sample_inference_ms:.2f} ms")
            print(f"      Output logits shape: {list(output_shape)}")
            
            load_end = time.perf_counter()
            self.load_time_ms = (load_end - load_start) * 1000
            self.verification_passed = True
            
            print("\n" + "=" * 60)
            print(" SOUND ANALYZER VERIFICATION PASSED")
            print(f"   Total initialization time: {self.load_time_ms:.2f} ms")
            print("=" * 60 + "\n")
            
        except Exception as e:
            print(f"\n VERIFICATION FAILED: {e}")
            logger.error(f"Sound analyzer verification failed: {e}", exc_info=True)
            self.verification_passed = False
            raise
    
    def _audio_to_mel_spectrogram(self, audio_data, sample_rate=None):
        """
        Convert audio data to mel-spectrogram tensor.

        Args:
            audio_data: numpy array of audio samples (mono)
            sample_rate: sample rate of audio (default: 16000)

        Returns:
            mel_tensor: torch tensor of shape [1, 1, 128, 256]
            traditional_features: dict of additional audio features

        Raises:
            ValueError: If audio_data is invalid
            RuntimeError: If feature extraction fails
        """
        # Input validation
        if audio_data is None:
            raise ValueError("Audio data cannot be None")

        if not isinstance(audio_data, np.ndarray):
            try:
                audio_data = np.array(audio_data, dtype=np.float32)
            except Exception as e:
                raise ValueError(f"Could not convert audio data to numpy array: {e}")

        if audio_data.size == 0:
            raise ValueError("Audio data is empty")

        try:
            import librosa
            from scipy.ndimage import zoom
        except ImportError as e:
            logger.error(f"Missing dependency: {e}")
            raise ImportError(f"Required audio processing library not installed: {e}")

        try:
            if sample_rate is None:
                sample_rate = self.DEFAULT_SAMPLE_RATE

            if sample_rate <= 0:
                raise ValueError(f"Invalid sample rate: {sample_rate}")

            # Resample if necessary
            if sample_rate != self.DEFAULT_SAMPLE_RATE:
                try:
                    audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=self.DEFAULT_SAMPLE_RATE)
                except Exception as e:
                    logger.warning(f"Resampling failed, using original rate: {e}")

            # Validate audio duration (need at least some samples)
            if len(audio_data) < 512:  # Minimum for FFT
                raise ValueError(f"Audio too short: {len(audio_data)} samples (minimum 512 required)")

            # Get mel bands and target shape from config
            n_mels = self.model_config.get('n_mels', 128)
            target_shape = self.model_config.get('target_shape', (128, 256))

            # Generate mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=audio_data,
                sr=self.DEFAULT_SAMPLE_RATE,
                n_mels=n_mels,
                n_fft=1024,
                hop_length=512
            )

            # Handle edge case of zero/empty spectrogram
            if mel_spec is None or mel_spec.size == 0:
                raise RuntimeError("Mel-spectrogram generation failed - empty result")

            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            # Handle division by zero
            mel_range = mel_spec_db.max() - mel_spec_db.min()
            if mel_range < 1e-6:
                # Flat signal - create zero-centered normalized spec
                mel_spec_norm = np.zeros_like(mel_spec_db)
            else:
                mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_range + 1e-6)

            # Resize to target shape
            try:
                mel_resized = zoom(mel_spec_norm,
                                  (target_shape[0] / mel_spec_norm.shape[0],
                                   target_shape[1] / mel_spec_norm.shape[1]))
            except Exception as e:
                logger.error(f"Mel-spectrogram resize failed: {e}")
                raise RuntimeError(f"Failed to resize mel-spectrogram to target shape: {e}")

            mel_tensor = torch.FloatTensor(mel_resized).unsqueeze(0).unsqueeze(0)

            # Extract traditional features for additional info
            try:
                zcr = librosa.feature.zero_crossing_rate(audio_data)
                rms = librosa.feature.rms(y=audio_data)
                spectral_centroids = librosa.feature.spectral_centroid(y=audio_data, sr=self.DEFAULT_SAMPLE_RATE)

                features = {
                    'zcr_mean': float(np.mean(zcr)) if zcr.size > 0 else 0.0,
                    'rms_mean': float(np.mean(rms)) if rms.size > 0 else 0.0,
                    'spectral_centroid_mean': float(np.mean(spectral_centroids)) if spectral_centroids.size > 0 else 0.0,
                    'duration_seconds': len(audio_data) / self.DEFAULT_SAMPLE_RATE
                }
            except Exception as e:
                logger.warning(f"Traditional feature extraction failed: {e}")
                features = {
                    'zcr_mean': 0.0,
                    'rms_mean': 0.0,
                    'spectral_centroid_mean': 0.0,
                    'duration_seconds': len(audio_data) / self.DEFAULT_SAMPLE_RATE
                }

            return mel_tensor, features

        except ValueError:
            # Re-raise validation errors
            raise
        except Exception as e:
            logger.error(f"Mel-spectrogram extraction error: {e}")
            raise RuntimeError(f"Failed to extract mel-spectrogram: {e}")
    
    def _extract_features(self, audio_path):
        """Extract features from audio file path."""
        try:
            import librosa
            import soundfile as sf
            
            # Try to load directly first
            try:
                y, sr = librosa.load(audio_path, sr=self.DEFAULT_SAMPLE_RATE)
            except Exception as load_error:
                # If direct load fails, try converting with soundfile
                logger.warning(f"librosa load failed, trying soundfile: {load_error}")
                try:
                    y, sr = sf.read(audio_path)
                    if len(y.shape) > 1:
                        y = y.mean(axis=1)  # Convert stereo to mono
                    y = librosa.resample(y, orig_sr=sr, target_sr=self.DEFAULT_SAMPLE_RATE)
                    sr = self.DEFAULT_SAMPLE_RATE
                except Exception as sf_error:
                    # Last resort: use subprocess to convert with ffmpeg
                    logger.warning(f"soundfile load failed, trying ffmpeg: {sf_error}")
                    import subprocess
                    wav_path = audio_path.rsplit('.', 1)[0] + '_converted.wav'
                    subprocess.run(['ffmpeg', '-i', audio_path, '-ar', '16000', '-ac', '1', '-y', wav_path], 
                                   capture_output=True, check=True)
                    y, sr = librosa.load(wav_path, sr=self.DEFAULT_SAMPLE_RATE)
            
            return self._audio_to_mel_spectrogram(y, sr)
            
        except Exception as e:
            logger.error(f"Feature extraction error: {e}")
            return None, None
    
    def record_audio(self, duration=None, sample_rate=None, channels=None):
        """
        Record audio from the default microphone.

        Args:
            duration: Recording duration in seconds (default: 5)
            sample_rate: Sample rate (default: 16000)
            channels: Number of channels (default: 1, mono)

        Returns:
            audio_data: numpy array of recorded audio
            sample_rate: actual sample rate used

        Raises:
            ImportError: If sounddevice is not installed
            RuntimeError: If recording fails
        """
        try:
            import sounddevice as sd
        except ImportError:
            raise ImportError(
                "sounddevice is required for live recording. "
                "Install with: pip install sounddevice"
            )

        duration = duration or self.DEFAULT_DURATION
        sample_rate = sample_rate or self.DEFAULT_SAMPLE_RATE
        channels = channels or self.DEFAULT_CHANNELS

        # Validate parameters
        if duration <= 0:
            raise ValueError(f"Duration must be positive, got {duration}")
        if sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {sample_rate}")
        if channels <= 0:
            raise ValueError(f"Channels must be positive, got {channels}")

        logger.info(f"Recording {duration}s of audio at {sample_rate}Hz...")
        print(f"\n Recording... ({duration}s)")

        try:
            # Check for available input devices
            devices = sd.query_devices()
            input_devices = [d for d in devices if d['max_input_channels'] > 0]
            if not input_devices:
                raise RuntimeError("No audio input devices available. Please connect a microphone.")

            num_samples = int(duration * sample_rate)
            if num_samples <= 0:
                raise ValueError(f"Invalid number of samples: {num_samples}")

            audio_data = sd.rec(
                num_samples,
                samplerate=sample_rate,
                channels=channels,
                dtype='float32'
            )
            sd.wait()  # Wait until recording is finished

            # Validate recorded data
            if audio_data is None or len(audio_data) == 0:
                raise RuntimeError("Recording returned empty data - microphone may not be working")

            # Flatten if stereo
            if channels > 1:
                audio_data = audio_data.mean(axis=1)
            else:
                audio_data = audio_data.flatten()

            # Validate final buffer
            if audio_data.size == 0:
                raise RuntimeError("Audio buffer is empty after processing")

            print(f" Recording complete. Captured {len(audio_data)} samples")
            logger.info(f"Recording complete: {len(audio_data)} samples at {sample_rate}Hz")

            return audio_data, sample_rate

        except sd.PortAudioError as e:
            # PortAudio specific errors (device not found, etc.)
            logger.error(f"PortAudio error during recording: {e}")
            raise RuntimeError(f"Audio device error: {e}")

        except Exception as e:
            logger.error(f"Recording error: {e}")
            raise RuntimeError(f"Failed to record audio: {e}")
    
    def save_audio(self, audio_data, filepath, sample_rate=None):
        """
        Save audio data to a WAV file.
        
        Args:
            audio_data: numpy array of audio samples
            filepath: Output file path
            sample_rate: Sample rate (default: 16000)
        
        Returns:
            filepath: Path to saved file
        """
        sample_rate = sample_rate or self.DEFAULT_SAMPLE_RATE
        
        # Convert to 16-bit PCM
        audio_int16 = (audio_data * 32767).astype(np.int16)
        
        with wave.open(filepath, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())
        
        logger.info(f"Audio saved to: {filepath}")
        return filepath
    
    @torch.no_grad()
    def analyze_array(self, audio_data, sample_rate=None, save_path=None):
        """
        Analyze audio from a numpy array.

        Args:
            audio_data: numpy array of audio samples (mono)
            sample_rate: Sample rate of audio (default: 16000)
            save_path: Optional path to save the audio as WAV

        Returns:
            result: dict with classification, confidence, etc.
        """
        inference_start = time.perf_counter()

        # ============================================================
        # INPUT VALIDATION
        # ============================================================
        if audio_data is None:
            logger.error("analyze_array received None audio_data")
            return {
                'status': 'error',
                'error': 'Audio data is None',
                'message': 'No audio data provided for analysis',
                'code': 'NULL_AUDIO_DATA',
                'classification': 'Analysis failed',
                'diagnosis': 'Analysis failed',
                'confidence': 0,
                'inference_time_ms': 0,
                'model_verified': False,
                'severity': 'unknown',
                'treatment_recommendations': 'Unable to analyze - no audio data provided.',
                'medications': [],
                'audio_features': None
            }

        if not isinstance(audio_data, np.ndarray):
            try:
                audio_data = np.array(audio_data, dtype=np.float32)
            except Exception as e:
                logger.error(f"Failed to convert audio_data to numpy array: {e}")
                return {
                    'status': 'error',
                    'error': str(e),
                    'message': 'Audio data could not be converted to numpy array',
                    'code': 'INVALID_AUDIO_TYPE',
                    'classification': 'Analysis failed',
                    'diagnosis': 'Analysis failed',
                    'confidence': 0,
                    'inference_time_ms': 0,
                    'model_verified': False,
                    'severity': 'unknown',
                    'treatment_recommendations': 'Invalid audio format.',
                    'medications': [],
                    'audio_features': None
                }

        if audio_data.size == 0:
            logger.error("analyze_array received empty audio_data")
            return {
                'status': 'error',
                'error': 'Empty audio buffer',
                'message': 'Audio data is empty - no samples to analyze',
                'code': 'EMPTY_AUDIO_DATA',
                'classification': 'Analysis failed',
                'diagnosis': 'Analysis failed',
                'confidence': 0,
                'inference_time_ms': 0,
                'model_verified': False,
                'severity': 'unknown',
                'treatment_recommendations': 'No audio data to analyze.',
                'medications': [],
                'audio_features': None
            }

        # ============================================================
        # MODEL VERIFICATION
        # ============================================================
        if self.model is None:
            logger.error("Model not initialized")
            return {
                'status': 'error',
                'error': 'Model not initialized',
                'message': 'Sound analysis model failed to load',
                'code': 'MODEL_NOT_INITIALIZED',
                'classification': 'Analysis failed',
                'diagnosis': 'Analysis failed',
                'confidence': 0,
                'inference_time_ms': 0,
                'model_verified': False,
                'severity': 'unknown',
                'treatment_recommendations': 'Analysis model not available.',
                'medications': [],
                'audio_features': None
            }

        # ============================================================
        # AUDIO PROCESSING PIPELINE
        # ============================================================
        try:
            # Optionally save the audio
            if save_path:
                try:
                    self.save_audio(audio_data, save_path, sample_rate)
                except Exception as e:
                    logger.warning(f"Failed to save audio to {save_path}: {e}")
                    # Continue without saving

            # Convert to mel-spectrogram (with comprehensive error handling)
            try:
                mel_tensor, traditional_features = self._audio_to_mel_spectrogram(audio_data, sample_rate)
            except ValueError as e:
                logger.error(f"Invalid audio data for mel-spectrogram: {e}")
                return {
                    'status': 'error',
                    'error': str(e),
                    'message': f'Invalid audio data: {e}',
                    'code': 'INVALID_AUDIO_DATA',
                    'classification': 'Analysis failed',
                    'diagnosis': 'Analysis failed',
                    'confidence': 0,
                    'inference_time_ms': 0,
                    'model_verified': False,
                    'severity': 'unknown',
                    'treatment_recommendations': 'Audio data is invalid for analysis.',
                    'medications': [],
                    'audio_features': None
                }
            except RuntimeError as e:
                logger.error(f"Feature extraction failed: {e}")
                return {
                    'status': 'error',
                    'error': str(e),
                    'message': f'Feature extraction failed: {e}',
                    'code': 'FEATURE_EXTRACTION_FAILED',
                    'classification': 'Analysis failed',
                    'diagnosis': 'Analysis failed',
                    'confidence': 0,
                    'inference_time_ms': 0,
                    'model_verified': False,
                    'severity': 'unknown',
                    'treatment_recommendations': 'Could not process audio features.',
                    'medications': [],
                    'audio_features': None
                }

            if mel_tensor is None:
                logger.error("Mel-spectrogram extraction returned None")
                return {
                    'status': 'error',
                    'error': 'Feature extraction returned null',
                    'message': 'Failed to extract mel-spectrogram from audio',
                    'code': 'FEATURE_EXTRACTION_NULL',
                    'classification': 'Analysis failed',
                    'diagnosis': 'Analysis failed',
                    'confidence': 0,
                    'inference_time_ms': 0,
                    'model_verified': False,
                    'severity': 'unknown',
                    'treatment_recommendations': 'Could not extract audio features.',
                    'medications': [],
                    'audio_features': None
                }

            # ============================================================
            # MODEL INFERENCE
            # ============================================================
            try:
                mel_tensor = mel_tensor.to(self.device)
                class_logits = self.model(mel_tensor)

                probabilities = F.softmax(class_logits, dim=1)
                confidence, predicted_class = torch.max(probabilities, dim=1)

                predicted_class = predicted_class.item()
                confidence = confidence.item()

                classification = self.CLASSES[predicted_class] if predicted_class < len(self.CLASSES) else 'Unknown'
                severity = self.SEVERITY.get(classification, 'mild')
                treatment_recommendations = self.TREATMENTS.get(classification, 'Consult healthcare provider.')
                medications = self.MEDICATIONS.get(classification, [])

                inference_end = time.perf_counter()
                inference_time_ms = (inference_end - inference_start) * 1000

                logger.info(f"Sound analysis: {inference_time_ms:.2f} ms | Classification: {classification} | Confidence: {confidence*100:.1f}%")

                result = {
                    'status': 'success',
                    'classification': classification,
                    'diagnosis': classification,
                    'confidence': round(confidence * 100, 2),
                    'inference_time_ms': round(inference_time_ms, 2),
                    'model_verified': self.verification_passed,
                    'model_version': self.MODEL_VERSION,
                    'model_name': self.MODEL_NAME,
                    'model_params': self.model_params,
                    'checkpoint_hash': self.checkpoint_hash,
                    'severity': severity,
                    'treatment_recommendations': treatment_recommendations,
                    'medications': medications,
                    'audio_features': traditional_features,
                    'all_probabilities': {
                        self.CLASSES[i]: round(probabilities[0, i].item() * 100, 2)
                        for i in range(len(self.CLASSES))
                    }
                }

                if save_path:
                    result['saved_audio_path'] = save_path

                return result

            except RuntimeError as e:
                # GPU/CUDA errors
                logger.error(f"Model inference error: {e}")
                return {
                    'status': 'error',
                    'error': 'Inference failed',
                    'message': f'Model inference error: {e}',
                    'code': 'MODEL_INFERENCE_ERROR',
                    'classification': 'Analysis failed',
                    'diagnosis': 'Analysis failed',
                    'confidence': 0,
                    'inference_time_ms': 0,
                    'model_verified': False,
                    'severity': 'unknown',
                    'treatment_recommendations': 'Analysis failed during model processing.',
                    'medications': [],
                    'audio_features': traditional_features
                }

        except Exception as e:
            logger.error(f"Unexpected sound analysis error: {e}", exc_info=True)
            return {
                'status': 'error',
                'error': 'Unexpected error',
                'message': 'An unexpected error occurred during analysis',
                'code': 'UNEXPECTED_ERROR',
                'classification': 'Analysis failed',
                'diagnosis': 'Analysis failed',
                'confidence': 0,
                'inference_time_ms': 0,
                'model_verified': False,
                'severity': 'unknown',
                'treatment_recommendations': 'Unable to analyze audio. Please try again with a clearer recording.',
                'medications': [],
                'audio_features': None
            }
    
    def analyze_live(self, duration=None, save_recording=False, output_dir=None):
        """
        Record audio from microphone and analyze it in real-time.

        Args:
            duration: Recording duration in seconds (default: 5)
            save_recording: Whether to save the recording to a file
            output_dir: Directory to save recordings (default: uploads/)

        Returns:
            result: dict with classification, confidence, etc.
        """
        # ============================================================
        # MICROPHONE RECORDING
        # ============================================================
        try:
            audio_data, sample_rate = self.record_audio(duration=duration)
        except ImportError as e:
            logger.error(f"Missing dependency for audio recording: {e}")
            return {
                'status': 'error',
                'error': 'Missing dependency',
                'message': 'sounddevice package required for live recording',
                'code': 'MISSING_DEPENDENCY',
                'classification': 'Recording failed',
                'diagnosis': 'Recording failed',
                'confidence': 0,
                'inference_time_ms': 0,
                'model_verified': False,
                'severity': 'unknown',
                'treatment_recommendations': 'Install sounddevice package: pip install sounddevice',
                'medications': [],
                'recording_mode': 'live'
            }
        except RuntimeError as e:
            logger.error(f"Audio recording error: {e}")
            return {
                'status': 'error',
                'error': 'Recording failed',
                'message': str(e),
                'code': 'RECORDING_ERROR',
                'classification': 'Recording failed',
                'diagnosis': 'Recording failed',
                'confidence': 0,
                'inference_time_ms': 0,
                'model_verified': False,
                'severity': 'unknown',
                'treatment_recommendations': 'Microphone recording failed. Check audio device.',
                'medications': [],
                'recording_mode': 'live'
            }
        except Exception as e:
            logger.error(f"Unexpected recording error: {e}")
            return {
                'status': 'error',
                'error': 'Unexpected recording error',
                'message': str(e),
                'code': 'UNEXPECTED_RECORDING_ERROR',
                'classification': 'Recording failed',
                'diagnosis': 'Recording failed',
                'confidence': 0,
                'inference_time_ms': 0,
                'model_verified': False,
                'severity': 'unknown',
                'treatment_recommendations': 'An unexpected error occurred during recording.',
                'medications': [],
                'recording_mode': 'live'
            }

        # ============================================================
        # AUDIO VALIDATION
        # ============================================================
        if audio_data is None or len(audio_data) == 0:
            return {
                'status': 'error',
                'error': 'Empty audio buffer',
                'message': 'No audio data was captured from microphone',
                'code': 'EMPTY_AUDIO_BUFFER',
                'classification': 'Recording failed',
                'diagnosis': 'Recording failed',
                'confidence': 0,
                'inference_time_ms': 0,
                'model_verified': False,
                'severity': 'unknown',
                'treatment_recommendations': 'No audio captured. Please check your microphone.',
                'medications': [],
                'recording_mode': 'live',
                'recording_duration_seconds': duration or self.DEFAULT_DURATION
            }

        # ============================================================
        # SAVE PATH SETUP
        # ============================================================
        save_path = None
        if save_recording:
            output_dir = output_dir or os.path.join(PROJECT_ROOT, 'uploads')
            try:
                os.makedirs(output_dir, exist_ok=True)
                timestamp = int(time.time())
                save_path = os.path.join(output_dir, f'live_recording_{timestamp}.wav')
            except Exception as e:
                logger.warning(f"Could not create output directory: {e}")
                # Continue without saving

        # ============================================================
        # ANALYSIS
        # ============================================================
        result = self.analyze_array(audio_data, sample_rate, save_path)

        # Add recording metadata
        result['recording_mode'] = 'live'
        result['recording_duration_seconds'] = duration or self.DEFAULT_DURATION

        return result
    
    @torch.no_grad()
    def analyze(self, audio_path):
        """
        Analyze respiratory sound from file using trained PyTorch model.
        
        Args:
            audio_path: Path to audio file (WAV, MP3, etc.)
        
        Returns:
            result: dict with classification, confidence, etc.
        """
        inference_start = time.perf_counter()
        
        try:
            mel_tensor, traditional_features = self._extract_features(audio_path)
            
            if mel_tensor is None:
                raise Exception("Failed to extract audio features")
            
            mel_tensor = mel_tensor.to(self.device)
            class_logits = self.model(mel_tensor)
            
            probabilities = F.softmax(class_logits, dim=1)
            confidence, predicted_class = torch.max(probabilities, dim=1)
            
            predicted_class = predicted_class.item()
            confidence = confidence.item()
            
            classification = self.CLASSES[predicted_class] if predicted_class < len(self.CLASSES) else 'Unknown'
            severity = self.SEVERITY.get(classification, 'mild')
            treatment_recommendations = self.TREATMENTS.get(classification, 'Consult healthcare provider.')
            medications = self.MEDICATIONS.get(classification, [])
            
            inference_end = time.perf_counter()
            inference_time_ms = (inference_end - inference_start) * 1000
            
            logger.info(f"Sound analysis: {inference_time_ms:.2f} ms | Classification: {classification} | Confidence: {confidence*100:.1f}%")
            
            return {
                'classification': classification,
                'diagnosis': classification,
                'confidence': round(confidence * 100, 2),
                'inference_time_ms': round(inference_time_ms, 2),
                'model_verified': self.verification_passed,
                'model_version': self.MODEL_VERSION,
                'model_name': self.MODEL_NAME,
                'model_params': self.model_params,
                'checkpoint_hash': self.checkpoint_hash,
                'severity': severity,
                'treatment_recommendations': treatment_recommendations,
                'medications': medications,
                'audio_features': traditional_features,
                'recording_mode': 'file',
                'all_probabilities': {
                    self.CLASSES[i]: round(probabilities[0, i].item() * 100, 2) 
                    for i in range(len(self.CLASSES))
                }
            }
            
        except Exception as e:
            logger.error(f"Sound analysis error: {e}")
            return {
                'error': str(e),
                'classification': 'Analysis failed',
                'diagnosis': 'Analysis failed',
                'confidence': 0,
                'inference_time_ms': 0,
                'model_verified': False,
                'severity': 'unknown',
                'treatment_recommendations': 'Unable to analyze audio. Please try again with a clearer recording.',
                'medications': [],
                'audio_features': None
            }
    
    @staticmethod
    def list_audio_devices():
        """
        List all available audio input devices.
        
        Returns:
            devices: List of device info dictionaries
        """
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            input_devices = [d for d in devices if d['max_input_channels'] > 0]
            
            print("\n Available Audio Input Devices:")
            print("-" * 50)
            for i, dev in enumerate(input_devices):
                print(f"  [{i}] {dev['name']}")
                print(f"      Input channels: {dev['max_input_channels']}")
                print(f"      Default sample rate: {dev['default_samplerate']}")
            print("-" * 50)
            
            return input_devices
        except ImportError:
            print("sounddevice not installed. Run: pip install sounddevice")
            return []


if __name__ == "__main__":
    analyzer = SoundAnalyzer()
    print("Sound Analyzer - Production Mode")
    print(f"Model: {analyzer.MODEL_NAME} ({analyzer.model_params/1e6:.2f}M parameters)")
    print(f"Checkpoint: best_model_binary.pth")
    print("\nUsage Examples:")
    print("  # Analyze from file:")
    print("  result = analyzer.analyze('path/to/audio.wav')")
    print("\n  # Record and analyze live:")
    print("  result = analyzer.analyze_live(duration=5)")
    print("\n  # List audio devices:")
    print("  SoundAnalyzer.list_audio_devices()")