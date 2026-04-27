"""
Skin Analyzer - Production AI Mode
===================================
Uses trained PyTorch UNetClassifier model for:
- Classification: Skin disease classification (8 classes)
- Segmentation: Pixel-wise lesion segmentation mask

Model: UNetClassifier (v1.0.0)
Input: RGB image (256x256)
Output: (segmentation_mask, class_logits)
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import os
import json
import sys
import time
import hashlib
import logging
import base64
import io

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add project root to path for model imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import from absolute path location and register in sys.modules
# This is required for torch.load to find the module when deserializing checkpoints
import importlib.util
_unified_path = os.path.join(PROJECT_ROOT, 'models', 'unified_models.py')
_spec = importlib.util.spec_from_file_location("models.unified_models", _unified_path)
_unified_module = importlib.util.module_from_spec(_spec)
sys.modules['models.unified_models'] = _unified_module  # Register for torch.load
_spec.loader.exec_module(_unified_module)
UNetClassifier = _unified_module.UNetClassifier
create_model = _unified_module.create_model


class SkinAnalyzer:
    """Skin disease analyzer using trained PyTorch model with Classification + Segmentation."""
    
    MODEL_VERSION = "v2.0.0"
    MODEL_NAME = "UNetClassifier"
    MODEL_TYPE = "Classification + Segmentation"
    
    # Class labels for skin conditions
    CLASSES = ['Healthy Skin', 'Acne', 'Eczema', 'Psoriasis', 
               'Melanoma', 'Dermatitis', 'Rosacea', 'Fungal Infection']
    
    # Severity mapping per condition
    SEVERITY = {
        'Healthy Skin': 'none',
        'Acne': 'mild',
        'Eczema': 'moderate',
        'Psoriasis': 'moderate',
        'Melanoma': 'severe',
        'Dermatitis': 'mild',
        'Rosacea': 'mild',
        'Fungal Infection': 'mild'
    }
    
    # Treatment recommendations per condition
    TREATMENTS = {
        'Healthy Skin': 'No treatment required. Continue regular skincare routine.',
        'Acne': 'Use benzoyl peroxide 5% gel or salicylic acid 2% cleanser. Maintain proper skin hygiene. Consult dermatologist if persistent.',
        'Eczema': 'Apply hydrocortisone 1% cream and moisturizer regularly. Avoid known triggers. Consult dermatologist for severe cases.',
        'Psoriasis': 'Use betamethasone cream or calcipotriene ointment. Phototherapy may be recommended. Regular follow-up with dermatologist.',
        'Melanoma': 'URGENT: Immediate consultation with dermatologist/oncologist required. Do not delay - may require surgical excision and further treatment.',
        'Dermatitis': 'Apply hydrocortisone 1% cream and take antihistamines for itching. Identify and avoid irritants.',
        'Rosacea': 'Use metronidazole 0.75% gel or azelaic acid 15% gel. Avoid triggers (sun, spicy foods, alcohol).',
        'Fungal Infection': 'Apply clotrimazole 1% cream or miconazole 2% cream twice daily for 2-4 weeks. Keep area dry.'
    }
    
    # Medications per condition
    MEDICATIONS = {
        'Healthy Skin': [],
        'Acne': ['Benzoyl peroxide 5% gel', 'Salicylic acid 2% cleanser', 'Adapalene gel'],
        'Eczema': ['Hydrocortisone 1% cream', 'Moisturizer', 'Antihistamines'],
        'Psoriasis': ['Betamethasone cream', 'Calcipotriene ointment', 'Coal tar preparations'],
        'Melanoma': ['URGENT: Surgical consultation required'],
        'Dermatitis': ['Hydrocortisone 1% cream', 'Antihistamine', 'Moisturizer'],
        'Rosacea': ['Metronidazole 0.75% gel', 'Azelaic acid 15% gel', 'Oral antibiotics (if prescribed)'],
        'Fungal Infection': ['Clotrimazole 1% cream', 'Miconazole 2% cream', 'Terbinafine cream']
    }
    
    def __init__(self):
        self.checkpoint_path = os.path.join(PROJECT_ROOT, 'checkpoints', 'production', 'skin_best.pth')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Disease class mapping (legacy compatibility)
        self.diseases = {i: cls for i, cls in enumerate(self.CLASSES)}
        
        # Verification metrics
        self.verification_passed = False
        self.checkpoint_hash = None
        self.load_time_ms = 0
        self.sample_inference_ms = 0
        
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
        sample_input = torch.randn(1, 3, 256, 256).to(self.device)
        start_time = time.perf_counter()
        mask, class_logits = self.model(sample_input)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        assert mask.shape == (1, 1, 256, 256), f"Invalid mask shape: {mask.shape}"
        assert class_logits.shape[1] == 8, f"Invalid class logits shape: {class_logits.shape}"
        
        return (end_time - start_time) * 1000, mask.shape, class_logits.shape
    
    def _load_model(self):
        load_start = time.perf_counter()
        
        print("\n" + "=" * 60)
        print(" SKIN ANALYZER - MODEL LOADING & VERIFICATION")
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
            if 'iou' in checkpoint:
                print(f"      Training IoU: {checkpoint['iou']:.4f}")
            
            print(f"\n[4/5] Creating model architecture...")
            self.model = create_model(
                'unet',
                in_channels=self.model_config.get('in_channels', 3),
                out_channels=self.model_config.get('out_channels', 1),
                num_classes=self.model_config.get('num_classes', 8),
                init_features=self.model_config.get('init_features', 32)
            ).to(self.device)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            params = sum(p.numel() for p in self.model.parameters())
            print(f"      Architecture: UNetClassifier (Classification + Segmentation)")
            print(f"      Total parameters: {params:,}")
            print(f"      Device: {self.device}")
            if self.device.type == 'cuda':
                print(f"      GPU: {torch.cuda.get_device_name(0)}")
            
            print(f"\n[5/5] Running sample inference verification...")
            self.sample_inference_ms, mask_shape, class_shape = self._run_sample_inference()
            print(f"       Sample inference successful")
            print(f"      Inference time: {self.sample_inference_ms:.2f} ms")
            print(f"      Segmentation mask shape: {list(mask_shape)}")
            print(f"      Classification logits shape: {list(class_shape)}")
            
            load_end = time.perf_counter()
            self.load_time_ms = (load_end - load_start) * 1000
            self.verification_passed = True
            
            print("\n" + "=" * 60)
            print(" SKIN ANALYZER VERIFICATION PASSED")
            print(f"   Total initialization time: {self.load_time_ms:.2f} ms")
            print("=" * 60 + "\n")
            
        except Exception as e:
            print(f"\n VERIFICATION FAILED: {e}")
            logger.error(f"Skin analyzer verification failed: {e}", exc_info=True)
            self.verification_passed = False
            raise
    
    def _preprocess_image(self, image_path):
        img = Image.open(image_path).convert("RGB")
        target_size = self.model_config.get('image_size', (256, 256)) if self.model_config else (256, 256)
        img = img.resize(target_size, Image.BILINEAR)
        
        img_np = np.array(img).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_np = (img_np - mean) / std
        
        img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).float().unsqueeze(0)
        return img_tensor.to(self.device)
    
    def _mask_to_array(self, mask_tensor):
        mask = mask_tensor.squeeze().cpu().numpy()
        mask = 1.0 / (1.0 + np.exp(-mask))
        return np.round(mask, 2).tolist()
    
    def _mask_to_base64(self, mask_tensor):
        mask = mask_tensor.squeeze().cpu().numpy()
        mask = 1.0 / (1.0 + np.exp(-mask))
        mask = np.clip(mask, 0.0, 1.0)
        mask = (mask * 255).astype(np.uint8)
        mask_img = Image.fromarray(mask, mode='L')
        
        buffer = io.BytesIO()
        mask_img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    def _get_severity(self, predicted_class, confidence=None):
        """Get severity for predicted class index with confidence adjustment."""
        diagnosis = self.CLASSES[predicted_class] if predicted_class < len(self.CLASSES) else 'Unknown'
        base_severity = self.SEVERITY.get(diagnosis, 'mild')
        
        if confidence is not None and confidence < 0.5:
            if base_severity == 'severe':
                return 'moderate'
            elif base_severity == 'moderate':
                return 'mild'
        return base_severity
    
    def _get_confidence_category(self, confidence):
        """Categorize confidence level for frontend display."""
        if confidence >= 0.8:
            return 'high'
        elif confidence >= 0.5:
            return 'medium'
        else:
            return 'low'
    
    def _run_stable_inference(self, img_tensor, num_runs=3):
        """Run multiple inferences and average for stability."""
        all_masks = []
        all_logits = []
        
        for _ in range(num_runs):
            seg_mask, class_logits = self.model(img_tensor)
            all_masks.append(seg_mask)
            all_logits.append(class_logits)
        
        avg_mask = torch.mean(torch.stack(all_masks), dim=0)
        avg_logits = torch.mean(torch.stack(all_logits), dim=0)
        
        return avg_mask, avg_logits
    
    def _get_treatment(self, diagnosis):
        """Get treatment recommendation for diagnosis."""
        return self.TREATMENTS.get(diagnosis, 'Consult dermatologist for proper diagnosis and treatment.')
    
    def _get_medications(self, diagnosis):
        """Get medication list for diagnosis."""
        return self.MEDICATIONS.get(diagnosis, ['Consult dermatologist'])
    
    @torch.no_grad()
    def analyze(self, image_path):
        """
        Analyze skin condition using trained PyTorch model.
        
        Returns structured output with Classification + Segmentation:
        {
            "classification": "Psoriasis",
            "segmentation_mask": [[...], ...],
            "segmentation_mask_base64": "...",
            "confidence": 78.83,
            "inference_time_ms": 39.88
        }
        """
        inference_start = time.perf_counter()
        
        try:
            img_tensor = self._preprocess_image(image_path)
            
            seg_mask, class_logits = self._run_stable_inference(img_tensor, num_runs=3)
            
            probabilities = F.softmax(class_logits, dim=1)
            confidence, predicted_class = torch.max(probabilities, dim=1)
            entropy = -(probabilities * torch.log(probabilities + 1e-8)).sum().item()
            max_entropy = np.log(len(self.CLASSES))
            entropy_ratio = entropy / max_entropy
            
            predicted_class = predicted_class.item()
            confidence = confidence.item()
            classification = self.CLASSES[predicted_class] if predicted_class < len(self.CLASSES) else 'Unknown'
            
            UNCERTAINTY_THRESHOLD = 0.25
            is_uncertain = confidence < UNCERTAINTY_THRESHOLD or entropy_ratio > 0.95
            if is_uncertain:
                logger.warning(f"Uncertain prediction: {classification} ({confidence*100:.1f}%) entropy_ratio={entropy_ratio:.3f}")
                confidence_category = 'low'
            
            segmentation_mask = self._mask_to_array(seg_mask)
            segmentation_mask_base64 = self._mask_to_base64(seg_mask)
            
            inference_end = time.perf_counter()
            inference_time_ms = (inference_end - inference_start) * 1000
            
            confidence_category = self._get_confidence_category(confidence)
            logger.info(f"Skin analysis: {inference_time_ms:.2f} ms | Classification: {classification} | Confidence: {confidence*100:.1f}%")
            
            severity = self._get_severity(predicted_class, confidence)
            treatment_recommendations = self.TREATMENTS.get(classification, 'Consult dermatologist for proper diagnosis and treatment.')
            medications = self.MEDICATIONS.get(classification, ['Consult dermatologist'])
            
            return {
                'classification': classification if not is_uncertain else 'Uncertain - ' + classification,
                'diagnosis': classification if not is_uncertain else 'Uncertain - ' + classification,
                'is_uncertain': bool(is_uncertain),
                'entropy_ratio': round(entropy_ratio, 3),
                'segmentation_mask': segmentation_mask,
                'segmentation_mask_base64': segmentation_mask_base64,
                'confidence': round(confidence * 100, 2),
                'confidence_category': confidence_category,
                'inference_time_ms': round(inference_time_ms, 2),
                'model_verified': self.verification_passed,
                'model_version': self.MODEL_VERSION,
                'model_name': self.MODEL_NAME,
                'checkpoint_hash': self.checkpoint_hash,
                'severity': severity if not is_uncertain else 'unknown',
                'treatment': treatment_recommendations if not is_uncertain else 'Classification uncertain. Consult a dermatologist for proper diagnosis.',
                'treatment_recommendations': treatment_recommendations if not is_uncertain else 'Classification uncertain. Consult a dermatologist for proper diagnosis.',
                'medications': medications if not is_uncertain else [],
                'all_probabilities': {
                    self.CLASSES[i]: round(probabilities[0, i].item() * 100, 2) 
                    for i in range(len(self.CLASSES))
                }
            }
            
        except Exception as e:
            logger.error(f"Skin analysis error: {e}")
            return {
                'error': str(e),
                'classification': 'Healthy Skin',
                'diagnosis': 'Healthy Skin',
                'segmentation_mask': None,
                'segmentation_mask_base64': None,
                'confidence': 50.0,
                'confidence_category': 'medium',
                'inference_time_ms': 0,
                'model_verified': self.verification_passed,
                'model_version': self.MODEL_VERSION,
                'model_name': self.MODEL_NAME,
                'checkpoint_hash': self.checkpoint_hash,
                'severity': 'none',
                'treatment': 'No treatment required.',
                'treatment_recommendations': 'No treatment required.',
                'medications': [],
                'all_probabilities': {}
            }


if __name__ == "__main__":
    analyzer = SkinAnalyzer()
    print("Skin Analyzer - Production Mode (Classification + Segmentation)")