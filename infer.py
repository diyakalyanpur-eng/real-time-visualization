import librosa
from murmur_classification import  Murmur_Classification, load_model

# 1. Load your pre-trained CNN model
print("Loading model...")
model = load_model()
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 2. Load your audio file
audio_path = "adultcase2_KAy6nyXN.wav"   # change to your audio file
print(f"Loading audio: {audio_path}")
audio_sig, sr = librosa.load(audio_path, sr=None)  # sr=None keeps original sample rate

# 3. Run the classification
print("Running classification...")
label, score = Murmur_Classification(model, audio_sig, sr)

# 4. Print the result
print("====================================")
print(f"Prediction: {label}")
if score is not None:
    print(f"Confidence: {score:.2f}%")
print("====================================")

