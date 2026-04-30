"""
Skin Disease Classification Model
EfficientNet-B0 trained on unified skin disease dataset
"""
import torch
import torch.nn as nn
import torchvision
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os
import logging
import time

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Class names (must match training)
CLASS_NAMES = [
    'Acne',
    'Benign Tumor', 
    'Eczema',
    'Fungal Infection',
    'Healthy Skin',
    'Melanoma',
    'Psoriasis',
    'Skin Cancer',
    'Viral Infection'
]

# Device detection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
logger.info(f"Using device: {device}")

# Image transforms (same as validation/test)
IMG_SIZE = 224
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Model definition
def create_model(num_classes):
    """Create EfficientNet-B0 model with custom classifier"""
    model = models.efficientnet_b0(weights=None)  # No pre-trained weights when loading checkpoint
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

# Paths - will be set dynamically
CHECKPOINT_PATH = None
MODEL_DIR = r"E:\project 2\exported_checkpoints"

def find_latest_model():
    """Find the newest .pth model file based on modification time."""
    model_files = []
    
    # Walk through all subdirectories in MODEL_DIR
    for root, dirs, files in os.walk(MODEL_DIR):
        for file in files:
            if file.endswith('.pth'):
                file_path = os.path.join(root, file)
                try:
                    mtime = os.path.getmtime(file_path)
                    model_files.append((file_path, mtime))
                except OSError:
                    # Skip files we can't access
                    continue
    
    if not model_files:
        logger.error(f"No .pth model files found in {MODEL_DIR}")
        return None
    
    # Sort by modification time (newest first)
    model_files.sort(key=lambda x: x[1], reverse=True)
    latest_path, latest_mtime = model_files[0]
    
    logger.info(f"Found {len(model_files)} model files")
    logger.info(f"Latest model: {latest_path} (modified: {time.ctime(latest_mtime)})")
    
    return latest_path

def load_latest_model():
    """Load the latest trained model with fallback strategies."""
    global CHECKPOINT_PATH, model, device
    
    # Find latest model
    latest_path = find_latest_model()
    if latest_path is None:
        logger.error("No model files found - cannot load model")
        return False
    
    CHECKPOINT_PATH = latest_path
    logger.info(f"Loading latest trained model: {CHECKPOINT_PATH}")
    
    try:
        if not os.path.exists(CHECKPOINT_PATH):
            logger.error(f"Checkpoint not found at {CHECKPOINT_PATH}")
            raise FileNotFoundError(f"Model checkpoint not found at {CHECKPOINT_PATH}")
        
        model = create_model(len(CLASS_NAMES))
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        # Safety check: verify output dimension matches class count
        dummy_input = torch.randn(1, 3, 224, 224).to(device)
        with torch.no_grad():
            test_output = model(dummy_input)
        output_classes = test_output.shape[1]
        expected_classes = len(CLASS_NAMES)
        if output_classes != expected_classes:
            raise ValueError(f"Model output dimension {output_classes} does not match expected class count {expected_classes}. Checkpoint may be from a different model version.")
        
        logger.info(f"Model loaded successfully! Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")
        logger.info(f"Model validation accuracy: {checkpoint.get('val_acc', 0)*100:.2f}%")
        return True
        
    except Exception as e:
        logger.error(f"Failed to load model from {CHECKPOINT_PATH}: {e}")
        logger.warning("Model will be loaded on first prediction attempt")
        
        # Try CPU fallback
        if device.type == 'cuda':
            try:
                logger.info("Attempting CPU fallback...")
                model = create_model(len(CLASS_NAMES))
                checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu')
                model.load_state_dict(checkpoint['model_state_dict'])
                model = model.to('cpu')
                model.eval()
                # Safety check
                with torch.no_grad():
                    test_out = model(torch.randn(1, 3, 224, 224).to('cpu'))
                if test_out.shape[1] != len(CLASS_NAMES):
                    raise ValueError(f"CPU fallback model output dim {test_out.shape[1]} != {len(CLASS_NAMES)}")
                device = torch.device('cpu')
                logger.info("Model loaded on CPU (fallback)")
                return True
            except Exception as e2:
                logger.error(f"CPU fallback also failed: {e2}")
                model = None
                return False
        else:
            model = None
            return False

# Load model once at startup
logger.info("Initializing model loading system...")
model_loaded = load_latest_model()
if not model_loaded:
    logger.warning("Model not loaded at startup - will attempt lazy loading on first prediction")
try:
    if not os.path.exists(CHECKPOINT_PATH):
        logger.error(f"Checkpoint not found at {CHECKPOINT_PATH}")
        raise FileNotFoundError(f"Model checkpoint not found at {CHECKPOINT_PATH}")
    
    model = create_model(len(CLASS_NAMES))
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    logger.info(f"Model loaded successfully! Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")
    logger.info(f"Model validation accuracy: {checkpoint.get('val_acc', 0)*100:.2f}%")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    logger.warning("Model will be loaded on first prediction attempt")
    # Try CPU fallback
    if device.type == 'cuda':
        try:
            logger.info("Attempting CPU fallback...")
            model = create_model(len(CLASS_NAMES))
            checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to('cpu')
            model.eval()
            device = torch.device('cpu')
            logger.info("Model loaded on CPU (fallback)")
        except Exception as e2:
            logger.error(f"CPU fallback also failed: {e2}")
            model = None

def predict_skin(image_path):
    """
    Run inference on a single skin image
    
    Args:
        image_path: Path to the image file
        
    Returns:
        dict: {
            "predicted_class": class_name,
            "confidence": float,
            "all_probabilities": dict {class_name: probability}
        }
    """
    global model, device
    
    # Lazy load if model not loaded
    if model is None:
        logger.warning("Model not loaded at startup, attempting to load now...")
        try:
            model = create_model(len(CLASS_NAMES))
            checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(device)
            model.eval()
            logger.info("Model loaded successfully (lazy load)")
        except Exception as e:
            logger.error(f"Failed to lazy load model: {e}")
            raise RuntimeError(f"Model not available: {e}")
    
    try:
        # Load and transform image
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(device)
        
        # Run inference
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            # Get predicted class
            predicted_idx = predicted.item()
            predicted_class = CLASS_NAMES[predicted_idx]
            confidence_score = confidence.item()
            
            # Get all class probabilities
            all_probs = probabilities.squeeze().cpu().numpy()
            all_probabilities = {
                CLASS_NAMES[i]: float(all_probs[i]) 
                for i in range(len(CLASS_NAMES))
            }
            
            logger.info(f"Prediction: {predicted_class} (confidence: {confidence_score:.2%})")
            
            return {
                "predicted_class": predicted_class,
                "confidence": confidence_score,
                "all_probabilities": all_probabilities
            }
            
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise ValueError(f"Failed to process image: {e}")

# Health check function
def get_model_info():
    """Return model information for health checks"""
    return {
        "model": "EfficientNet-B0",
        "checkpoint": CHECKPOINT_PATH,
        "device": str(device),
        "classes": CLASS_NAMES,
        "num_classes": len(CLASS_NAMES)
    }
