# Medical AI Assistant - Google Colab Notebooks

This folder contains Jupyter notebooks converted from the ML model scripts for running on Google Colab.

## Converted Notebooks

| # | Notebook | Original Script | Description |
|---|----------|-----------------|-------------|
| 1 | `01_unified_models.ipynb` | `models/unified_models.py` | Model architectures for all ML models |
| 2 | `02_chatbot_model.ipynb` | `backend/models/chatbot.py` | Medical chatbot with LSTM + word attention |
| 3 | `03_skin_analyzer.ipynb` | `backend/models/skin_analyzer.py` | Skin disease analyzer with U-Net |
| 4 | `04_lab_analyzer.ipynb` | `backend/models/lab_analyzer.py` | Lab report analyzer with MLP |
| 5 | `05_sound_analyzer.ipynb` | `backend/models/sound_analyzer.py` | Respiratory sound analyzer with CNN |
| 6 | `06_rag_pipeline.ipynb` | `rag_pipeline.py` | RAG pipeline for enhanced chatbot |
| 7 | `07_training_unified.ipynb` | `archive_unused/training_scripts/train_unified_models.py` | Unified training script |

## Notebook Structure

Each notebook is organized into clear sections:

1. **Environment Setup** - Colab detection, Google Drive mounting, GPU check
2. **Install Dependencies** - pip install commands for required packages
3. **Imports** - All necessary Python imports
4. **Model Architecture** - Neural network definitions
5. **Data Loading** - Dataset classes and data preparation
6. **Training** (where applicable) - Training loops and optimization
7. **Evaluation** - Model evaluation metrics
8. **Inference/Testing** - Example usage and test cases

## Running on Google Colab

### Quick Start

1. Open Google Colab: https://colab.research.google.com/
2. Upload the notebook file (`.ipynb`)
3. Run all cells sequentially

### GPU Support

All notebooks automatically detect and use GPU if available. To enable GPU in Colab:
1. Go to **Runtime** > **Change runtime type**
2. Select **GPU** as hardware accelerator

### Google Drive Integration

The notebooks are configured to save outputs to Google Drive when running in Colab:
- Mount point: `/content/drive/MyDrive/medical_ai_project/`
- Checkpoints saved to: `checkpoints/` folder

## Model Summary

### 1. UNetClassifier (Skin Analysis)
- **Input:** RGB image (256x256)
- **Output:** Segmentation mask + 8-class disease classification
- **Parameters:** ~15M

### 2. LSTMSegmenter (Chatbot)
- **Input:** Word indices sequence (max 20 tokens)
- **Output:** Word attention map + 10-class disease classification
- **Parameters:** ~2M

### 3. MLPSegmenter (Lab Analysis)
- **Input:** 8 lab features (normalized)
- **Output:** Feature importance map + 2-class (Normal/Abnormal)
- **Parameters:** ~50K

### 4. RespiratorySoundModel (Sound Analysis)
- **Input:** Mel-spectrogram (128x256)
- **Output:** 7-class respiratory condition classification
- **Parameters:** 13.44M

## Dependencies

Core dependencies (installed via pip):
```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pillow>=9.5.0
librosa>=0.10.0
sentence-transformers>=2.2.0
faiss-cpu>=1.7.0
transformers>=4.30.0
```

## Notes

- **Demo Data:** Training notebooks use synthetic/demo data for demonstration. Replace with actual datasets for production training.
- **Checkpoints:** Pre-trained checkpoints should be placed in the `checkpoints/` folder for inference notebooks.
- **Memory:** Some models may require GPU with 4GB+ VRAM for training.

## Original Files Location

| Notebook | Original File Path |
|----------|-------------------|
| 01 | `models/unified_models.py` |
| 02 | `backend/models/chatbot.py` |
| 03 | `backend/models/skin_analyzer.py` |
| 04 | `backend/models/lab_analyzer.py` |
| 05 | `backend/models/sound_analyzer.py` |
| 06 | `rag_pipeline.py` |
| 07 | `archive_unused/training_scripts/train_unified_models.py` |

---

**Generated:** March 2026  
**Project:** Medical AI Assistant Platform
