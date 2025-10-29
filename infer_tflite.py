"""
Inference script using TensorFlow Lite model with Select TF Ops support
"""

import librosa
from murmur_classification_tflite import Murmur_Classification, load_model

print("="*60)
print("HEART MURMUR CLASSIFICATION - TFLite Version")
print("="*60)

# 1. Load your pre-trained TFLite model
print("\n📦 Loading TFLite model...")
model = load_model()

# Note: No need to compile TFLite models - they're already optimized!

# 2. Load your audio file
audio_path = "adultcase2_KAy6nyXN.wav"   # change to your audio file
print(f"\n🎵 Loading audio: {audio_path}")
audio_sig, sr = librosa.load(audio_path, sr=None)  # sr=None keeps original sample rate
print(f"   Duration: {len(audio_sig)/sr:.2f} seconds")
print(f"   Sample rate: {sr} Hz")

# 3. Run the classification
print("\n🔬 Running classification...")
print("-"*60)
label, score = Murmur_Classification(model, audio_sig, sr)

# 4. Print the result
print("-"*60)
print("\n" + "="*60)
print("RESULTS")
print("="*60)
print(f"Prediction: {label}")
if score is not None:
    print(f"Confidence: {score:.2f}%")
print("="*60)