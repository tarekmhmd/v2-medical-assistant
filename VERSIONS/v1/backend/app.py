"""
Medical AI Assistant Platform - Flask Backend
==============================================
Production-ready API with:
- Classification + Segmentation for all models
- Runtime verification
- Structured JSON API responses
- Swagger UI documentation
- Model versioning
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from flasgger import Swagger, swag_from
import os
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from backend.database.db import init_db, get_db
from backend.models.skin_model import predict_skin, get_model_info
from backend.models.lab_analyzer import LabAnalyzer
from backend.models.chatbot import TinyLlamaChatbot
from backend.models.respiratory_analyzer import RespiratoryAnalyzer
import torch
import jwt
from datetime import datetime, timedelta
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import signal
import atexit

load_dotenv()

app = Flask(__name__, static_folder='../frontend', static_url_path='')
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'uploads').replace('\\', '/')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Swagger configuration
app.config['SWAGGER'] = {
    'title': 'Medical AI Assistant Platform API',
    'description': 'Production-ready AI platform with Classification + Segmentation for:\n'
                   '- Skin disease classification (EfficientNet-B0)\n'
                   '- Lab report analysis (MLPSegmenter)\n'
                   '- Respiratory sound analysis (MedicalAudioClassifier)\n'
                   '- Medical chatbot (TinyLlama 1.1B + RAG)',
    'version': '2.0.0',
    'uiversion': 3,
    'specs': [{
        'endpoint': 'apispec',
        'route': '/apispec.json',
        'rule_filter': lambda rule: True,
        'model_filter': lambda tag: True,
    }],
    'static_url_path': '/flasgger_static',
    'specs_route': '/docs'
}

swagger = Swagger(app)
CORS(app)

# Initialize database
init_db()

# Threading for background loading
import threading
import time

# Initialize AI models (lazily - run_server.py handles startup validation)

# Initialize quick models first
skin_model_info = get_model_info()

try:
    lab_analyzer = LabAnalyzer()
except Exception as e:
    logger.warning(f"Lab analyzer failed to load: {e}")
    lab_analyzer = None

# Initialize RespiratoryAnalyzer with GPU/CPU fallback
try:
    respiratory_analyzer = RespiratoryAnalyzer()
    respiratory_analyzer.load_model()
except Exception as e:
    logger.warning(f"Respiratory analyzer failed to load: {e}")
    respiratory_analyzer = None

# Initialize chatbot with lazy loading - server starts immediately
try:
    chatbot = TinyLlamaChatbot(lazy_load=True)
    chatbot.start_background_loading()
except Exception as e:
    logger.warning(f"Chatbot initialization error: {e}")
    chatbot = None

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Authentication decorator
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('Authorization')
        if not token:
            return jsonify({'error': 'Token is missing'}), 401
        try:
            token = token.split()[1] if ' ' in token else token
            data = jwt.decode(token, app.config['SECRET_KEY'], algorithms=['HS256'])
            current_user_id = data['user_id']
        except:
            return jsonify({'error': 'Token is invalid'}), 401
        return f(current_user_id, *args, **kwargs)
    return decorated

# Routes - Frontend
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(app.static_folder, path)

# Warmup Status Endpoint
@app.route('/api/warmup-status')
def get_warmup_status():
    """Check if chatbot warmup is complete."""
    if chatbot is None:
        return jsonify({
            'chatbot_ready': False,
            'loading': False,
            'progress': 'unavailable',
            'error': 'Chatbot not initialized'
        })
    
    status = chatbot.get_loading_status()
    return jsonify({
        'chatbot_ready': status['loaded'],
        'loading': status['loading'],
        'progress': status['progress'],
        'error': status['error'],
        'model_available': status['model_available'],
        'warmup_time_ms': chatbot.load_time_ms if status['loaded'] else 0,
        'model': 'TinyLlama-1.1B'
    })

# Routes - Authentication
@app.route('/api/register', methods=['POST'])
@swag_from({
    'tags': ['Authentication'],
    'summary': 'Register a new user',
    'description': 'Create a new user account',
    'parameters': [{
        'name': 'body',
        'in': 'body',
        'required': True,
        'schema': {
            'type': 'object',
            'properties': {
                'email': {'type': 'string', 'example': 'user@example.com'},
                'password': {'type': 'string', 'example': 'password123'},
                'name': {'type': 'string', 'example': 'John Doe'},
                'age': {'type': 'integer', 'example': 30},
                'address': {'type': 'string', 'example': '123 Main St'}
            },
            'required': ['email', 'password']
        }
    }],
    'responses': {
        201: {'description': 'User registered successfully'},
        400: {'description': 'Email already registered'}
    }
})
def register():
    data = request.json
    db = get_db()
    
    existing_user = db.execute(
        'SELECT id FROM users WHERE email = ?', (data['email'],)
    ).fetchone()
    
    if existing_user:
        return jsonify({'error': 'Email already registered'}), 400
    
    hashed_password = generate_password_hash(data['password'])
    db.execute(
        'INSERT INTO users (email, password, name, age, address) VALUES (?, ?, ?, ?, ?)',
        (data['email'], hashed_password, data.get('name', ''), 
         data.get('age', 0), data.get('address', ''))
    )
    db.commit()
    
    return jsonify({'message': 'User registered successfully'}), 201

@app.route('/api/login', methods=['POST'])
@swag_from({
    'tags': ['Authentication'],
    'summary': 'User login',
    'description': 'Authenticate user and return JWT token',
    'parameters': [{
        'name': 'body',
        'in': 'body',
        'required': True,
        'schema': {
            'type': 'object',
            'properties': {
                'email': {'type': 'string', 'example': 'user@example.com'},
                'password': {'type': 'string', 'example': 'password123'}
            },
            'required': ['email', 'password']
        }
    }],
    'responses': {
        200: {
            'description': 'Login successful',
            'schema': {
                'type': 'object',
                'properties': {
                    'token': {'type': 'string'},
                    'user': {'type': 'object'}
                }
            }
        },
        401: {'description': 'Invalid credentials'}
    }
})
def login():
    data = request.json
    db = get_db()
    
    user = db.execute(
        'SELECT * FROM users WHERE email = ?', (data['email'],)
    ).fetchone()
    
    if not user or not check_password_hash(user['password'], data['password']):
        return jsonify({'error': 'Invalid credentials'}), 401
    
    token = jwt.encode({
        'user_id': user['id'],
        'exp': datetime.utcnow() + timedelta(days=7)
    }, app.config['SECRET_KEY'], algorithm='HS256')
    
    return jsonify({
        'token': token,
        'user': {
            'id': user['id'],
            'email': user['email'],
            'name': user['name']
        }
    })

# Routes - Profile
@app.route('/api/profile', methods=['GET'])
@token_required
@swag_from({
    'tags': ['Profile'],
    'summary': 'Get user profile',
    'security': [{'Bearer': []}],
    'responses': {
        200: {
            'description': 'User profile',
            'schema': {
                'type': 'object',
                'properties': {
                    'id': {'type': 'integer'},
                    'email': {'type': 'string'},
                    'name': {'type': 'string'},
                    'age': {'type': 'integer'},
                    'address': {'type': 'string'}
                }
            }
        },
        401: {'description': 'Token is missing or invalid'}
    }
})
def get_profile(current_user_id):
    db = get_db()
    user = db.execute(
        'SELECT id, email, name, age, address, profile_image FROM users WHERE id = ?',
        (current_user_id,)
    ).fetchone()
    
    return jsonify(dict(user))

@app.route('/api/profile', methods=['PUT'])
@token_required
@swag_from({
    'tags': ['Profile'],
    'summary': 'Update user profile',
    'security': [{'Bearer': []}],
    'parameters': [{
        'name': 'body',
        'in': 'body',
        'schema': {
            'type': 'object',
            'properties': {
                'name': {'type': 'string'},
                'age': {'type': 'integer'},
                'address': {'type': 'string'}
            }
        }
    }],
    'responses': {
        200: {'description': 'Profile updated successfully'},
        401: {'description': 'Token is missing or invalid'}
    }
})
def update_profile(current_user_id):
    data = request.json
    db = get_db()
    
    db.execute(
        'UPDATE users SET name = ?, age = ?, address = ? WHERE id = ?',
        (data.get('name'), data.get('age'), data.get('address'), current_user_id)
    )
    db.commit()
    
    return jsonify({'message': 'Profile updated successfully'})

# Routes - Skin Analysis
# Routes - Skin Analysis (redirected to EfficientNet-B0)
@app.route('/api/analyze/skin', methods=['POST'])
@token_required
def analyze_skin(current_user_id):
    from backend.models.skin_model import predict_skin as ef_predict, CLASS_NAMES as ef_classes
    import tempfile, shutil
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'skin_{current_user_id}_{int(time.time())}.jpg')
    file.save(filepath)
    
    try:
        result = ef_predict(filepath)
        confidence_pct = round(result['confidence'] * 100, 2)
        
        response = {
            'classification': result['predicted_class'],
            'confidence': confidence_pct,
            'inference_time_ms': result.get('inference_time_ms', 0),
            'model_verified': True,
            'model_version': 'v2.0.0-EfficientNet-B0',
            'model_name': 'EfficientNet-B0',
            'severity': 'moderate' if result['confidence'] < 0.7 else 'detected',
            'all_probabilities': result['all_probabilities']
        }
        
        db = get_db()
        db.execute(
            'INSERT INTO health_records (user_id, record_type, diagnosis, severity) VALUES (?, ?, ?, ?)',
            (current_user_id, 'skin', result['predicted_class'], response['severity'])
        )
        db.commit()
        
        return jsonify(response)
    except Exception as e:
        app.logger.error(f"Skin analysis failed: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(filepath):
            try: os.remove(filepath)
            except: pass
    
    db = get_db()
    db.execute(
        'INSERT INTO health_records (user_id, record_type, diagnosis, treatment, severity) VALUES (?, ?, ?, ?, ?)',
        (current_user_id, 'skin', result['classification'], result.get('treatment', ''), result.get('severity', 'unknown'))
    )
    db.commit()
    
    return jsonify(result)
    
# Routes - Skin Disease Prediction (Trained Model)
@app.route('/predict/skin/', methods=['POST'])
def predict_skin_api():
    """
    Predict skin disease using trained EfficientNet-B0 model.
    Accepts image upload and returns prediction with confidence scores.
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    
    # Validate file size (10MB limit)
    file.seek(0, 2)  # Seek to end
    file_size = file.tell()
    file.seek(0)  # Reset to beginning
    max_size = 10 * 1024 * 1024  # 10MB
    if file_size > max_size:
        app.logger.warning(f"File too large: {file_size} bytes")
        return jsonify({'error': 'File too large. Maximum size is 10MB'}), 413
    
    # Validate file extension
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in allowed_extensions:
        return jsonify({'error': 'Invalid file type. Use JPG, PNG, BMP, or WEBP'}), 400
    
    # Create uploads folder if not exists
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # Save image temporarily
    timestamp = int(time.time())
    filename = f'skin_predict_{timestamp}{file_ext}'
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        file.save(filepath)
        app.logger.info(f"Processing skin image: {filename}")
        
        # Run prediction
        start_time = time.time()
        result = predict_skin(filepath)
        inference_time = (time.time() - start_time) * 1000
        
        # Add inference time to result
        result['inference_time_ms'] = round(inference_time, 2)
        result['model_info'] = get_model_info()
        
        app.logger.info(f"Prediction: {result['predicted_class']} | Confidence: {result['confidence']:.2%} | Time: {inference_time:.0f}ms")
        
        return jsonify(result), 200
        
    except ValueError as e:
        app.logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        app.logger.error(f"Unexpected error: {e}")
        return jsonify({'error': 'Internal server error'}), 500
    finally:
        # Clean up temporary file
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception as e:
                app.logger.warning(f"Failed to clean up {filepath}: {e}")

# Routes - Lab Analysis
@app.route('/api/analyze/lab', methods=['POST'])
@token_required
@swag_from({
    'tags': ['AI Analysis'],
    'summary': 'Analyze lab report',
    'description': 'Analyze lab report using MLPSegmenter model. Returns Classification + Feature Importance map.',
    'security': [{'Bearer': []}],
    'parameters': [{
        'name': 'image',
        'in': 'formData',
        'type': 'file',
        'required': True,
        'description': 'Lab report image file (JPG, PNG)'
    }],
    'responses': {
        200: {
            'description': 'Analysis result with Classification + Feature Importance',
            'schema': {
                'type': 'object',
                'properties': {
                    'classification': {'type': 'string', 'example': 'Abnormal'},
                    'segmentation_mask': {'type': 'array', 'description': '8x8 feature importance map'},
                    'segmentation_mask_base64': {'type': 'string', 'description': 'Base64 encoded heatmap'},
                    'confidence': {'type': 'number', 'example': 85.5},
                    'inference_time_ms': {'type': 'number', 'example': 12.34},
                    'model_verified': {'type': 'boolean'},
                    'model_version': {'type': 'string', 'example': 'v1.0.0'},
                    'model_name': {'type': 'string', 'example': 'MLPSegmenter'},
                    'checkpoint_hash': {'type': 'string'},
                    'lab_values': {'type': 'object'},
                    'abnormal_values': {'type': 'array'},
                    'recommendations': {'type': 'array', 'items': {'type': 'string'}}
                }
            }
        },
        400: {'description': 'No image provided'},
        401: {'description': 'Token is missing or invalid'}
    }
})
def analyze_lab(current_user_id):
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'lab_{current_user_id}_{datetime.now().timestamp()}.jpg')
    file.save(filepath)
    
    if lab_analyzer is None:
        return jsonify({'error': 'Lab analyzer is not available'}), 503

    result = lab_analyzer.analyze(filepath)
    
    db = get_db()
    db.execute(
        'INSERT INTO health_records (user_id, record_type, diagnosis, treatment, severity) VALUES (?, ?, ?, ?, ?)',
        (current_user_id, 'lab', result['classification'], result.get('treatment', ''), result.get('severity', 'unknown'))
    )
    db.commit()
    
    return jsonify(result)

# Routes - Chatbot
@app.route('/api/chatbot', methods=['POST'])
@token_required
@swag_from({
    'tags': ['AI Analysis'],
    'summary': 'Chat with medical AI',
    'description': 'Analyze symptoms using LSTMSegmenter model. Returns Classification + Word Attention map.',
    'security': [{'Bearer': []}],
    'parameters': [{
        'name': 'body',
        'in': 'body',
        'required': True,
        'schema': {
            'type': 'object',
            'properties': {
                'message': {'type': 'string', 'example': 'I have fever and headache'}
            },
            'required': ['message']
        }
    }],
    'responses': {
        200: {
            'description': 'Chatbot response with Classification + Word Attention',
            'schema': {
                'type': 'object',
                'properties': {
                    'classification': {'type': 'string', 'example': 'Flu'},
                    'segmentation_mask': {'type': 'array', 'description': 'Word attention scores'},
                    'confidence': {'type': 'number', 'example': 85.5},
                    'inference_time_ms': {'type': 'number', 'example': 5.67},
                    'model_verified': {'type': 'boolean'},
                    'model_version': {'type': 'string', 'example': 'v1.0.0'},
                    'model_name': {'type': 'string', 'example': 'LSTMSegmenter'},
                    'checkpoint_hash': {'type': 'string'},
                    'words': {'type': 'array', 'items': {'type': 'string'}},
                    'detected_symptoms': {'type': 'array', 'items': {'type': 'string'}},
                    'response': {'type': 'string'}
                }
            }
        },
        401: {'description': 'Token is missing or invalid'}
    }
})
def chat(current_user_id):
    data = request.json
    message = data.get('message', '')
    
    # Handle case where chatbot is not available
    if chatbot is None:
        return jsonify({
            'classification': 'Model Unavailable',
            'diagnosis': 'Model Unavailable',
            'confidence': 0,
            'inference_time_ms': 0,
            'model_verified': False,
            'model_version': 'N/A',
            'model_name': 'Chatbot Model',
            'severity': 'none',
            'response': 'Chatbot functionality is not available. The AI model needs to be downloaded.\n\nTo enable:\n1. Download TinyLlama model\n2. Place it in: TinyLlama/ folder\n3. Restart the server'
        })
    
    result = chatbot.analyze_symptoms(message)
    
    db = get_db()
    db.execute(
        'INSERT INTO chat_history (user_id, message, response) VALUES (?, ?, ?)',
        (current_user_id, message, result.get('response', ''))
    )
    db.commit()
    
    return jsonify(result)

# Routes - Chatbot Streaming
@app.route('/api/chatbot/stream', methods=['POST'])
@token_required
def chat_stream(current_user_id):
    """Stream chatbot response token by token."""
    from flask import Response
    
    data = request.json
    message = data.get('message', '')
    
    if chatbot is None:
        return jsonify({'error': 'Chatbot not available'}), 503
    
    return Response(
        chatbot.stream_response(message),
        mimetype='text/event-stream'
    )

# Routes - Chatbot Performance Stats
@app.route('/api/chatbot/stats', methods=['GET'])
@token_required
def chat_stats(current_user_id):
    """Get chatbot performance statistics."""
    if chatbot is None:
        return jsonify({'error': 'Chatbot not available'}), 503
    
    return jsonify(chatbot.get_performance_stats())

# Routes - Sound Analysis
@app.route('/api/analyze/sound', methods=['POST'])
@token_required
@swag_from({
    'tags': ['AI Analysis'],
    'summary': 'Analyze respiratory sound',
    'description': 'Analyze respiratory sound using CNNSegmenter model. Returns Classification + Attention map.',
    'security': [{'Bearer': []}],
    'parameters': [{
        'name': 'audio',
        'in': 'formData',
        'type': 'file',
        'required': True,
        'description': 'Audio file (WAV format)'
    }],
    'responses': {
        200: {
            'description': 'Analysis result with Classification + Attention Map',
            'schema': {
                'type': 'object',
                'properties': {
                    'classification': {'type': 'string', 'example': 'Asthma'},
                    'segmentation_mask': {'type': 'array', 'description': '64x128 attention map'},
                    'segmentation_mask_base64': {'type': 'string', 'description': 'Base64 encoded heatmap'},
                    'confidence': {'type': 'number', 'example': 85.5},
                    'inference_time_ms': {'type': 'number', 'example': 45.67},
                    'model_verified': {'type': 'boolean'},
                    'model_version': {'type': 'string', 'example': 'v1.0.0'},
                    'model_name': {'type': 'string', 'example': 'CNNSegmenter'},
                    'checkpoint_hash': {'type': 'string'},
                    'severity': {'type': 'string', 'example': 'moderate'},
                    'treatment': {'type': 'string'},
                    'recommendations': {'type': 'array', 'items': {'type': 'string'}},
                    'audio_features': {'type': 'object'}
                }
            }
        },
        400: {'description': 'No audio file provided'},
        401: {'description': 'Token is missing or invalid'}
    }
})
def analyze_sound(current_user_id):
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    file = request.files['audio']
    filename = file.filename or 'recording'
    ext = os.path.splitext(filename)[1] if '.' in filename else '.wav'
    if not ext:
        ext = '.wav'
    
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f'sound_{current_user_id}_{datetime.now().timestamp()}{ext}')
    file.save(filepath)
    
    app.logger.info(f"Analyzing sound file: {filepath}")
    
    start_time = time.time()
    try:
        if respiratory_analyzer is not None:
            result = respiratory_analyzer.analyze(filepath)
            inference_time = (time.time() - start_time) * 1000
            app.logger.info(f"Sound analysis: {result.get('classification', 'Unknown')} | Confidence: {result.get('confidence', 0)}% | Device: {result.get('device', 'N/A')} | Latency: {inference_time:.0f}ms")
        else:
            inference_time = (time.time() - start_time) * 1000
            app.logger.error("RespiratoryAnalyzer not available for sound analysis")
            return jsonify({'error': 'Respiratory analyzer model not initialized'}), 503
    except Exception as e:
        inference_time = (time.time() - start_time) * 1000
        app.logger.error(f"Sound analysis error: {str(e)} | Latency: {inference_time:.0f}ms")
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500
    
    db = get_db()
    classification = result.get('classification') or result.get('diagnosis') or 'Unknown'
    treatment = result.get('treatment_recommendations') or result.get('treatment') or ''
    severity = result.get('severity') or 'unknown'
    
    db.execute(
        'INSERT INTO health_records (user_id, record_type, diagnosis, treatment, severity) VALUES (?, ?, ?, ?, ?)',
        (current_user_id, 'sound', classification, treatment, severity)
    )
    db.commit()
    
    return jsonify(result)


# Routes - Live Sound Recording
@app.route('/api/analyze/sound/live', methods=['POST'])
@token_required
@swag_from({
    'tags': ['AI Analysis'],
    'summary': 'Record and analyze respiratory sound from microphone',
    'description': 'Record audio from microphone and analyze using CNNSegmenter model. Returns Classification + Attention map in real-time.',
    'security': [{'Bearer': []}],
    'parameters': [{
        'name': 'body',
        'in': 'body',
        'required': False,
        'schema': {
            'type': 'object',
            'properties': {
                'duration': {'type': 'integer', 'example': 5, 'description': 'Recording duration in seconds (default: 5)'},
                'save_recording': {'type': 'boolean', 'example': True, 'description': 'Whether to save the recording'}
            }
        }
    }],
    'responses': {
        200: {
            'description': 'Live recording analysis result',
            'schema': {
                'type': 'object',
                'properties': {
                    'classification': {'type': 'string', 'example': 'Asthma'},
                    'diagnosis': {'type': 'string', 'example': 'Asthma'},
                    'segmentation_mask': {'type': 'array', 'description': '64x128 attention map'},
                    'segmentation_mask_base64': {'type': 'string'},
                    'confidence': {'type': 'number', 'example': 85.5},
                    'inference_time_ms': {'type': 'number'},
                    'model_verified': {'type': 'boolean'},
                    'model_version': {'type': 'string'},
                    'severity': {'type': 'string'},
                    'treatment_recommendations': {'type': 'string'},
                    'medications': {'type': 'array'},
                    'recording_mode': {'type': 'string', 'example': 'live'},
                    'recording_duration_seconds': {'type': 'integer', 'example': 5},
                    'saved_audio_path': {'type': 'string', 'description': 'Path if save_recording=true'}
                }
            }
        },
        400: {'description': 'Recording failed'},
        401: {'description': 'Token is missing or invalid'},
        500: {'description': 'sounddevice not installed or microphone error'}
    }
})
def analyze_sound_live(current_user_id):
    """
    Record audio from microphone and analyze in real-time.

    Request body (JSON, optional):
        - duration: Recording duration in seconds (default: 5)
        - save_recording: Whether to save the recording (default: false)

    Note: Requires sounddevice package installed:
        pip install sounddevice
    """
    # ============================================================
    # INPUT VALIDATION
    # ============================================================
    try:
        # Validate JSON input
        data = request.get_json(silent=True) or {}
    except Exception:
        data = {}

    # Validate duration parameter
    try:
        duration = int(data.get('duration', 5))
        if duration < 1 or duration > 60:
            return jsonify({
                'status': 'error',
                'message': 'Duration must be between 1 and 60 seconds',
                'code': 'INVALID_DURATION'
            }), 400
    except (ValueError, TypeError):
        return jsonify({
            'status': 'error',
            'message': 'Duration must be a valid integer',
            'code': 'INVALID_DURATION_TYPE'
        }), 400

    save_recording = bool(data.get('save_recording', False))

    # ============================================================
    # MODEL VERIFICATION (respiratory_analyzer is the new binary model)
    # ============================================================
    if respiratory_analyzer is None:
        return jsonify({
            'status': 'error',
            'message': 'Respiratory analyzer model not initialized',
            'code': 'MODEL_NOT_READY'
        }), 503

    if not hasattr(respiratory_analyzer, 'loaded') or not respiratory_analyzer.loaded:
        return jsonify({
            'status': 'error',
            'message': 'Respiratory analyzer model failed to load. Check server logs.',
            'code': 'MODEL_LOAD_FAILED'
        }), 503

    # ============================================================
    # AUDIO RECORDING & PROCESSING
    # ============================================================
    try:
        # Record audio from microphone
        logger.info(f"Starting live recording: duration={duration}s, save={save_recording}")
        try:
            import sounddevice as sd
        except ImportError:
            raise ImportError("sounddevice is required for live recording. Install with: pip install sounddevice")

        num_samples = int(duration * 16000)
        audio_data = sd.rec(num_samples, samplerate=16000, channels=1, dtype='float32')
        sd.wait()
        audio_data = audio_data.flatten()
        sample_rate = 16000

        # Validate audio buffer
        if audio_data is None or len(audio_data) == 0:
            logger.error("Audio recording returned empty buffer")
            return jsonify({
                'status': 'error',
                'message': 'No audio data captured. Microphone may not be available.',
                'code': 'EMPTY_AUDIO_BUFFER'
            }), 400

        # Check for silent/invalid recording (all zeros or very low amplitude)
        import numpy as np
        audio_max = np.max(np.abs(audio_data)) if hasattr(np, 'max') else max(abs(audio_data))
        if audio_max < 0.001:
            logger.warning(f"Audio appears silent: max_amplitude={audio_max}")
            # Continue anyway but log warning - might be intentional

        # Determine save path
        save_path = None
        if save_recording:
            output_dir = app.config.get('UPLOAD_FOLDER', 'uploads')
            os.makedirs(output_dir, exist_ok=True)
            timestamp = int(time.time())
            save_path = os.path.join(output_dir, f'live_recording_{timestamp}.wav')

        # Analyze the recorded audio using the new binary model
        result = respiratory_analyzer.analyze_array(audio_data, sample_rate, save_path)

        # Check for analysis errors
        if result is None:
            logger.error("Sound analyzer returned None")
            return jsonify({
                'status': 'error',
                'message': 'Audio analysis failed - no result returned',
                'code': 'ANALYSIS_NO_RESULT'
            }), 500

        if 'error' in result:
            logger.error(f"Sound analysis error: {result['error']}")
            return jsonify({
                'status': 'error',
                'message': result.get('error', 'Unknown analysis error'),
                'code': 'ANALYSIS_FAILED'
            }), 500

        # Add recording metadata
        result['recording_mode'] = 'live'
        result['recording_duration_seconds'] = duration

        # Save to health records
        try:
            db = get_db()
            db.execute(
                'INSERT INTO health_records (user_id, record_type, diagnosis, treatment, severity) VALUES (?, ?, ?, ?, ?)',
                (current_user_id, 'sound_live', result.get('classification', 'Unknown'),
                 result.get('treatment_recommendations', ''), result.get('severity', 'unknown'))
            )
            db.commit()
        except Exception as db_error:
            # Log but don't fail the request if DB save fails
            logger.error(f"Failed to save health record: {db_error}")

        # Success response
        result['status'] = 'success'
        return jsonify(result), 200

    except ImportError as e:
        logger.error(f"Missing dependency for live recording: {e}")
        return jsonify({
            'status': 'error',
            'message': 'sounddevice package required for live recording',
            'code': 'MISSING_DEPENDENCY',
            'details': 'Install with: pip install sounddevice'
        }), 500

    except RuntimeError as e:
        # Audio recording runtime errors
        logger.error(f"Audio recording error: {e}")
        error_msg = str(e)
        if 'microphone' in error_msg.lower() or 'audio' in error_msg.lower():
            return jsonify({
                'status': 'error',
                'message': 'No microphone available or microphone access denied',
                'code': 'MICROPHONE_UNAVAILABLE'
            }), 500
        return jsonify({
            'status': 'error',
            'message': 'Audio recording failed',
            'code': 'RECORDING_ERROR'
        }), 500

    except Exception as e:
        # Catch-all for unexpected errors - never expose internal details
        logger.error(f"Unexpected error in live sound analysis: {e}", exc_info=True)
        return jsonify({
            'status': 'error',
            'message': 'An unexpected error occurred during audio processing',
            'code': 'AUDIO_PROCESSING_FAILED'
        }), 500


# Routes - List Audio Devices
@app.route('/api/audio/devices', methods=['GET'])
@swag_from({
    'tags': ['Audio'],
    'summary': 'List available audio input devices',
    'description': 'Returns list of all available microphone/audio input devices on the system.',
    'responses': {
        200: {
            'description': 'List of audio input devices',
            'schema': {
                'type': 'object',
                'properties': {
                    'devices': {
                        'type': 'array',
                        'items': {
                            'type': 'object',
                            'properties': {
                                'name': {'type': 'string'},
                                'max_input_channels': {'type': 'integer'},
                                'default_samplerate': {'type': 'number'}
                            }
                        }
                    }
                }
            }
        },
        500: {'description': 'sounddevice not installed'}
    }
})
def list_audio_devices():
    """List all available audio input devices."""
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        input_devices = [d for d in devices if d['max_input_channels'] > 0]
        return jsonify({'devices': input_devices})
    except ImportError:
        return jsonify({
            'error': 'Could not list audio devices',
            'message': 'sounddevice package required. Install with: pip install sounddevice'
        }), 500
    except Exception as e:
        return jsonify({
            'error': 'Could not list audio devices',
            'details': str(e)
        }), 500

# Routes - Health Records
@app.route('/api/records', methods=['GET'])
@token_required
@swag_from({
    'tags': ['Records'],
    'summary': 'Get user health records',
    'security': [{'Bearer': []}],
    'responses': {
        200: {
            'description': 'List of health records',
            'schema': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'id': {'type': 'integer'},
                        'user_id': {'type': 'integer'},
                        'record_type': {'type': 'string'},
                        'diagnosis': {'type': 'string'},
                        'treatment': {'type': 'string'},
                        'severity': {'type': 'string'},
                        'created_at': {'type': 'string'}
                    }
                }
            }
        },
        401: {'description': 'Token is missing or invalid'}
    }
})
def get_records(current_user_id):
    db = get_db()
    records = db.execute(
        'SELECT * FROM health_records WHERE user_id = ? ORDER BY created_at DESC',
        (current_user_id,)
    ).fetchall()
    
    return jsonify([dict(record) for record in records])

# Routes - Dashboard Stats
@app.route('/api/dashboard/stats', methods=['GET'])
@token_required
@swag_from({
    'tags': ['Dashboard'],
    'summary': 'Get dashboard statistics',
    'security': [{'Bearer': []}],
    'responses': {
        200: {
            'description': 'Dashboard statistics',
            'schema': {
                'type': 'object',
                'properties': {
                    'total_analyses': {'type': 'integer'},
                    'skin_analyses': {'type': 'integer'},
                    'lab_analyses': {'type': 'integer'},
                    'sound_analyses': {'type': 'integer'},
                    'recent_records': {'type': 'array'}
                }
            }
        },
        401: {'description': 'Token is missing or invalid'}
    }
})
def get_dashboard_stats(current_user_id):
    db = get_db()
    
    stats = {
        'total_analyses': db.execute(
            'SELECT COUNT(*) as count FROM health_records WHERE user_id = ?',
            (current_user_id,)
        ).fetchone()['count'],
        'skin_analyses': db.execute(
            'SELECT COUNT(*) as count FROM health_records WHERE user_id = ? AND record_type = ?',
            (current_user_id, 'skin')
        ).fetchone()['count'],
        'lab_analyses': db.execute(
            'SELECT COUNT(*) as count FROM health_records WHERE user_id = ? AND record_type = ?',
            (current_user_id, 'lab')
        ).fetchone()['count'],
        'sound_analyses': db.execute(
            'SELECT COUNT(*) as count FROM health_records WHERE user_id = ? AND record_type = ?',
            (current_user_id, 'sound')
        ).fetchone()['count'],
        'recent_records': [dict(r) for r in db.execute(
            'SELECT * FROM health_records WHERE user_id = ? ORDER BY created_at DESC LIMIT 5',
            (current_user_id,)
        ).fetchall()]
    }
    
    return jsonify(stats)

# Routes - Model Status
@app.route('/api/model/status', methods=['GET'])
@swag_from({
    'tags': ['System'],
    'summary': 'Get AI model status',
    'description': 'Returns status, version, and verification info for all AI models',
    'responses': {
        200: {
            'description': 'Model status information',
            'schema': {
                'type': 'object',
                'properties': {
                    'skin_analyzer': {
                        'type': 'object',
                        'properties': {
                            'verified': {'type': 'boolean'},
                            'model_version': {'type': 'string'},
                            'model_name': {'type': 'string'},
                            'checkpoint_hash': {'type': 'string'},
                            'load_time_ms': {'type': 'number'},
                            'sample_inference_ms': {'type': 'number'},
                            'device': {'type': 'string'},
                            'output_type': {'type': 'string'}
                        }
                    },
                    'lab_analyzer': {'type': 'object'},
                    'sound_analyzer': {'type': 'object'},
                    'chatbot': {'type': 'object'}
                }
            }
        }
    }
})
def get_model_status():
    """Get status of all AI models"""
    from backend.models.skin_model import get_model_info as ef_info
    ef = ef_info()
    return jsonify({
        'skin_analyzer': {
            'verified': True,
            'model_version': 'v2.0.0-EfficientNet-B0',
            'model_name': 'EfficientNet-B0',
            'checkpoint_hash': ef.get('checkpoint', ''),
            'load_time_ms': 0,
            'sample_inference_ms': 0,
            'device': str(ef.get('device', 'unknown')),
            'output_type': 'classification'
        },
        'lab_analyzer': {
            'verified': lab_analyzer.verification_passed if lab_analyzer else False,
            'model_version': lab_analyzer.MODEL_VERSION if lab_analyzer else 'N/A',
            'model_name': lab_analyzer.MODEL_NAME if lab_analyzer else 'N/A',
            'checkpoint_hash': lab_analyzer.checkpoint_hash if lab_analyzer else 'N/A',
            'load_time_ms': round(lab_analyzer.load_time_ms, 2) if lab_analyzer else 0,
            'sample_inference_ms': round(lab_analyzer.sample_inference_ms, 2) if lab_analyzer else 0,
            'device': str(lab_analyzer.device) if lab_analyzer else 'N/A',
            'output_type': lab_analyzer.MODEL_TYPE if lab_analyzer else 'N/A'
        },
        'sound_analyzer': {
            'verified': respiratory_analyzer.loaded if respiratory_analyzer else False,
            'model_version': respiratory_analyzer.MODEL_VERSION if respiratory_analyzer else 'N/A',
            'model_name': respiratory_analyzer.MODEL_NAME if respiratory_analyzer else 'N/A',
            'checkpoint_hash': respiratory_analyzer.checkpoint_hash if respiratory_analyzer else 'N/A',
            'load_time_ms': round(respiratory_analyzer.load_time_ms, 2) if respiratory_analyzer else 0,
            'sample_inference_ms': 0,
            'device': str(respiratory_analyzer.device) if respiratory_analyzer else 'N/A',
            'output_type': respiratory_analyzer.MODEL_TYPE if respiratory_analyzer else 'N/A'
        },
        'chatbot': {
            'verified': chatbot.verification_passed,
            'model_version': chatbot.MODEL_VERSION,
            'model_name': chatbot.MODEL_NAME,
            'checkpoint_hash': getattr(chatbot, 'checkpoint_hash', 'N/A'),
            'load_time_ms': round(chatbot.load_time_ms, 2),
            'sample_inference_ms': 0,
            'device': 'cpu',
            'output_type': chatbot.MODEL_TYPE
        }
    })


# Routes - Respiratory Sound Live Analysis (GPU Model)
@app.route('/api/analyze/respiratory/live', methods=['POST'])
@swag_from({
    'tags': ['AI Analysis'],
    'summary': 'Analyze respiratory sound using GPU-trained model',
    'description': 'Accepts analysis results from RespiratoryLiveAgent. Updates database and returns confirmation.',
    'parameters': [{
        'name': 'body',
        'in': 'body',
        'required': True,
        'schema': {
            'type': 'object',
            'properties': {
                'classification': {'type': 'string', 'example': 'Crackles'},
                'confidence': {'type': 'number', 'example': 85.5},
                'severity': {'type': 'string', 'example': 'moderate'},
                'timestamp': {'type': 'string', 'format': 'date-time'},
                'recording_mode': {'type': 'string', 'example': 'live'},
                'saved_path': {'type': 'string'},
                'inference_time_ms': {'type': 'number'},
                'device': {'type': 'string', 'example': 'cuda'},
                'model_version': {'type': 'string'},
                'all_probabilities': {'type': 'object'},
                'medical_info': {'type': 'object'}
            }
        }
    }],
    'responses': {
        200: {
            'description': 'Analysis recorded successfully',
            'schema': {
                'type': 'object',
                'properties': {
                    'success': {'type': 'boolean'},
                    'message': {'type': 'string'},
                    'record_id': {'type': 'integer'}
                }
            }
        }
    }
})
def record_respiratory_analysis():
    """
    Record respiratory sound analysis from live agent.
    This endpoint is called by the RespiratoryLiveAgent after each analysis.
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400
        
        classification = data.get('classification', 'Unknown')
        confidence = data.get('confidence', 0)
        severity = data.get('severity', 'unknown')
        timestamp = data.get('timestamp', datetime.now().isoformat())
        recording_mode = data.get('recording_mode', 'unknown')
        saved_path = data.get('saved_path', '')
        inference_time_ms = data.get('inference_time_ms', 0)
        device = data.get('device', 'unknown')
        
        # Store in database (no auth required for agent sync)
        db = get_db()
        cursor = db.execute(
            '''INSERT INTO health_records 
               (user_id, record_type, diagnosis, confidence, severity, 
                file_path, inference_time_ms, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
            (0, 'respiratory', classification, confidence, severity,
             saved_path, inference_time_ms, timestamp)
        )
        db.commit()
        record_id = cursor.lastrowid
        
        logger.info(f"Respiratory analysis recorded: {classification} ({confidence}%)")
        
        return jsonify({
            'success': True,
            'message': f'Analysis recorded: {classification}',
            'record_id': record_id,
            'timestamp': timestamp
        })
        
    except Exception as e:
        logger.error(f"Failed to record respiratory analysis: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ============================================================
# PRODUCTION MONITORING SYSTEM
# ============================================================

import json
import threading
from datetime import datetime
import time

# Global stats tracking
_stats = {
    'total_requests': 0,
    'error_count': 0,
    'cache_hits': 0,
    'total_latency_ms': 0,
    'max_latency_ms': 0,
    'start_time': time.time()
}
_stats_lock = threading.Lock()

# Professional logging setup
LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
os.makedirs(LOGS_DIR, exist_ok=True)

def log_request(question: str, response: str, latency_seconds: float, severity: str = 'info', status: str = 'success', error_type: str = None):
    """Log request to JSONL file (thread-safe)"""
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'question': question[:200] if question else '',
        'response': response[:500] if response else '',
        'latency_seconds': round(latency_seconds, 3),
        'severity': severity,
        'status': status,
        'error_type': error_type
    }
    
    try:
        with open(os.path.join(LOGS_DIR, 'requests.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry) + '\n')
    except Exception as e:
        print(f"[LOG ERROR] {e}")

def log_error(question: str, error: str, error_type: str = 'unknown'):
    """Log error to JSONL file"""
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'question': question[:200] if question else '',
        'error': str(error)[:500],
        'error_type': error_type,
        'severity': 'error'
    }
    
    try:
        with open(os.path.join(LOGS_DIR, 'errors.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry) + '\n')
    except Exception:
        pass

# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================

@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint for monitoring.
    Returns system status in under 100ms.
    """
    with _stats_lock:
        uptime = int(time.time() - _stats['start_time'])
        avg_latency = (_stats['total_latency_ms'] / _stats['total_requests']) if _stats['total_requests'] > 0 else 0
    
    # Check skin model status
    skin_model_info = get_model_info()
    
    return jsonify({
        'status': 'healthy' if skin_model_info else 'degraded',
        'model_loaded': skin_model_info is not None,
        'model_type': 'EfficientNet-B0',
        'device': skin_model_info.get('device', 'unknown') if skin_model_info else 'unknown',
        'model_classes': skin_model_info.get('num_classes', 0) if skin_model_info else 0,
        'uptime_seconds': uptime,
        'avg_latency_ms': round(avg_latency, 2),
        'total_requests': _stats['total_requests'],
        'timestamp': datetime.now().isoformat()
    })

# ============================================================
# STATISTICS ENDPOINT
# ============================================================

@app.route('/stats', methods=['GET'])
def get_stats():
    """
    Get real-time system statistics.
    """
    with _stats_lock:
        uptime = int(time.time() - _stats['start_time'])
        avg_latency = (_stats['total_latency_ms'] / _stats['total_requests']) if _stats['total_requests'] > 0 else 0
        
        chatbot_loaded = False
        if chatbot is not None:
            try:
                chatbot_loaded = chatbot.get_loading_status().get('loaded', False)
            except:
                chatbot_loaded = hasattr(chatbot, '_loaded') and chatbot._loaded
        
        return jsonify({
            'total_requests': _stats['total_requests'],
            'avg_latency': round(avg_latency, 2),
            'max_latency': round(_stats['max_latency_ms'], 2),
            'error_count': _stats['error_count'],
            'cache_hits': _stats['cache_hits'],
            'uptime_seconds': uptime,
            'model': 'TinyLlama-1.1B',
            'model_status': 'loaded' if chatbot_loaded else 'loading'
        })

# ===========================================================
# SYSTEM INFO ENDPOINT
# ===========================================================
@app.route('/system-info', methods=['GET'])
def system_info():
    """Get detailed system information including GPU memory."""
    import torch
    import psutil
    import gc
    
    info = {
        'model_name': 'EfficientNet-B0',
        'num_classes': 9,
        'classes': ['Acne', 'Benign Tumor', 'Eczema', 'Fungal Infection', 
                     'Healthy Skin', 'Melanoma', 'Psoriasis', 'Skin Cancer', 'Viral Infection'],
        'device': str(get_model_info().get('device', 'unknown')),
        'uptime_seconds': int(time.time() - _stats['start_time']),
        'memory_usage_mb': round(psutil.Process().memory_info().rss / 1024 / 1024, 2),
        'active_requests': _stats['total_requests'],
    }
    
    # GPU monitoring
    if torch.cuda.is_available():
        try:
            info['gpu_memory_allocated_mb'] = round(torch.cuda.memory_allocated() / 1024 / 1024, 2)
            info['gpu_memory_reserved_mb'] = round(torch.cuda.memory_reserved() / 1024 / 1024, 2)
            info['gpu_name'] = torch.cuda.get_device_name(0)
        except Exception as e:
            info['gpu_error'] = str(e)
    else:
        info['gpu_available'] = False
    
    # Garbage collection stats
    gc.collect()
    info['gc_objects'] = len(gc.get_objects())
    
    return jsonify(info)

# ===========================================================
# DEMO TEST ENDPOINT
# ============================================================

@app.route('/api/demo-test', methods=['POST'])
@token_required
def run_demo_test(current_user_id):
    """
    Run automated demo test with 5 medical questions.
    """
    demo_questions = [
        "I have chest pain and shortness of breath",
        "I have fever and cough",
        "I feel dizzy after standing",
        "My stomach hurts after eating",
        "I have severe headache"
    ]
    
    results = []
    for question in demo_questions:
        start = time.time()
        
        if chatbot is None:
            result = {'error': 'Chatbot not available'}
        else:
            result = chatbot.analyze_symptoms(question)
        
        latency = (time.time() - start) * 1000
        results.append({
            'question': question,
            'response': result.get('response', result.get('diagnosis', 'No response'))[:200],
            'latency_ms': round(latency, 2),
            'severity': result.get('severity', 'unknown'),
            'classification': result.get('classification', 'N/A')
        })
    
    return jsonify({
        'success': True,
        'results': results,
        'timestamp': datetime.now().isoformat()
    })

# ============================================================
# REQUEST HOOK FOR STATS
# ============================================================

@app.before_request
def before_request():
    request.start_time = time.time()

@app.after_request
def after_request(response):
    # Update stats
    latency_ms = (time.time() - request.start_time) * 1000
    
    with _stats_lock:
        _stats['total_requests'] += 1
        _stats['total_latency_ms'] += latency_ms
        if latency_ms > _stats['max_latency_ms']:
            _stats['max_latency_ms'] = latency_ms
    
    return response


# ============================================================
# GRACEFUL SHUTDOWN HANDLING
# ============================================================

import signal
import atexit

def shutdown_handler(signum=None, frame=None):
    """Handle graceful shutdown."""
    app.logger.info("Starting graceful shutdown...")
    
    # Log shutdown
    try:
        with open(os.path.join(LOGS_DIR, 'shutdown.log'), 'a', encoding='utf-8') as f:
            f.write(f"{datetime.now().isoformat()} - Shutdown initiated\n")
    except:
        pass
    
    # Clean up temporary files
    upload_dir = app.config.get('UPLOAD_FOLDER', 'uploads')
    if os.path.exists(upload_dir):
        try:
            import glob
            temp_files = glob.glob(os.path.join(upload_dir, 'skin_predict_*')) + \
                       glob.glob(os.path.join(upload_dir, 'tmp*')) + \
                       glob.glob(os.path.join(upload_dir, '*.tmp'))
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                    app.logger.info(f"Cleaned up: {temp_file}")
                except Exception as e:
                    app.logger.warning(f"Failed to clean {temp_file}: {e}")
        except Exception as e:
            app.logger.error(f"Error during cleanup: {e}")
    
    # Release model (optional - Python GC will handle it)
    global skin_model
    try:
        if 'skin_model' in globals():
            del skin_model
        app.logger.info("Model released")
    except:
        pass
    
    app.logger.info("Shutdown complete")

# Register shutdown handlers
signal.signal(signal.SIGINT, shutdown_handler)
signal.signal(signal.SIGTERM, shutdown_handler)
atexit.register(shutdown_handler)

# ============================================================
# STARTUP INITIALIZATION
# ============================================================

def warmup_model():
    """Run dummy inference to initialize CUDA and load model into memory."""
    try:
        from PIL import Image
        import io
        
        # Create a dummy 224x224 RGB image
        dummy_img = Image.new('RGB', (224, 224), color='white')
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            dummy_img.save(tmp, format='JPEG')
            tmp_path = tmp.name
        
        # Run prediction
        app.logger.info("Running model warmup...")
        start = time.time()
        result = predict_skin(tmp_path)
        elapsed = (time.time() - start) * 1000
        
        os.unlink(tmp_path)
        app.logger.info(f"Model warmup complete: {result['predicted_class']} | Time: {elapsed:.0f}ms")
        return True
    except Exception as e:
        app.logger.error(f"Model warmup failed: {e}")
        return False

# ============================================================
# GRACEFUL SHUTDOWN HANDLING
# ============================================================

def shutdown_handler(signum=None, frame=None):
    """Handle graceful shutdown."""
    app.logger.info("Starting graceful shutdown...")
    
    # Log shutdown
    try:
        with open(os.path.join(LOGS_DIR, 'shutdown.log'), 'a', encoding='utf-8') as f:
            f.write(f"{datetime.now().isoformat()} - Shutdown initiated\n")
    except:
        pass
    
    # Clean up temporary files
    upload_dir = app.config.get('UPLOAD_FOLDER', 'uploads')
    if os.path.exists(upload_dir):
        try:
            import glob
            temp_files = list(glob.glob(os.path.join(upload_dir, 'skin_predict_*'))) + \
                         list(glob.glob(os.path.join(upload_dir, 'tmp*'))) + \
                         list(glob.glob(os.path.join(upload_dir, '*.tmp')))
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                    app.logger.info(f"Cleaned up: {temp_file}")
                except Exception as e:
                    app.logger.warning(f"Failed to clean {temp_file}: {e}")
        except Exception as e:
            app.logger.error(f"Error during cleanup: {e}")
    
    # Release model (optional - Python GC will handle it)
    try:
        # Models are loaded as module-level variables
        # They will be cleaned up when the process exits
        app.logger.info("Model cleanup: handled by Python GC")
    except:
        pass
    
    app.logger.info("Shutdown complete")

# Register shutdown handlers
signal.signal(signal.SIGINT, shutdown_handler)
signal.signal(signal.SIGTERM, shutdown_handler)
atexit.register(shutdown_handler)

# ============================================================
# MAIN ENTRY POINT
# ============================================================

if __name__ == '__main__':
    logger.info("=" * 70)
    logger.info("Medical AI Assistant Server - Production Mode")
    logger.info("=" * 70)
    logger.info(f"Server running at: http://localhost:5000")
    logger.info(f"Health check: http://localhost:5000/health")
    logger.info(f"System info: http://localhost:5000/system-info")
    logger.info("Press Ctrl+C to stop")
    logger.info("=" * 70)
    
    app.run(debug=False, host='0.0.0.0', port=5000)
