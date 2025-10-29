"""
Script to convert Keras model (JSON + H5) to TensorFlow Lite format
"""

import tensorflow as tf
from keras.models import model_from_json
import numpy as np

# def convert_model_to_tflite():
#     """
#     Converts the existing Keras model to TensorFlow Lite format
#     """
#     # Paths to your existing model files
#     model_path_json = 'MCNN_final.json'
#     model_path_wts = 'MCNN_final.h5'
    
#     # Output path for TFLite model
#     tflite_model_path = 'MCNN_final.tflite'
    
#     print("Loading Keras model...")
#     # Load the JSON model architecture
#     with open(model_path_json, 'r') as json_file:
#         loaded_model_json = json_file.read()
    
#     model = model_from_json(loaded_model_json)
    
#     # Load the weights
#     model.load_weights(model_path_wts)
#     print("Model loaded successfully!")
    
#     # Display model summary
#     model.summary()
    
#     print("\nConverting to TensorFlow Lite...")
    
#     # Create TFLite converter
#     converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
#     # Optional: Apply optimizations (uncomment if you want to reduce model size)
#     # converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
#     # Optional: Use float16 quantization for smaller size and faster inference
#     # converter.optimizations = [tf.lite.Optimize.DEFAULT]
#     # converter.target_spec.supported_types = [tf.float16]
    
#     # Convert the model
#     tflite_model = converter.convert()
    
#     # Save the TFLite model
#     with open(tflite_model_path, 'wb') as f:
#         f.write(tflite_model)
    
#     print(f"TFLite model saved to: {tflite_model_path}")
#     print(f"Model size: {len(tflite_model) / 1024:.2f} KB")
    
#     return tflite_model_path

# if __name__ == "__main__":
#     tflite_path = convert_model_to_tflite()
#     print("\nConversion complete!")
#     print(f"You can now use the TFLite model at: {tflite_path}")

import tensorflow as tf
from keras.models import model_from_json

def convert_model_to_tflite():
    print("Loading Keras model (JSON + weights)...")

    # 1️⃣ Load architecture from JSON
    with open("MCNN_final.json", "r") as json_file:
        loaded_model_json = json_file.read()

    model = model_from_json(loaded_model_json)

    # 2️⃣ Load weights
    model.load_weights("MCNN_final.h5")
    print("Model loaded successfully!")

    # 3️⃣ Convert to TFLite (LSTM-friendly version)
    print("Converting to TensorFlow Lite (with Select TF Ops)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Float16 quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    # Enable Select TF Ops (for LSTM)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]

    # Disable TensorList lowering (fixes your error)
    converter._experimental_lower_tensor_list_ops = False

    tflite_model = converter.convert()

    tflite_path = "MCNN_final_float16_selectops.tflite"
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)

    print(f"✅ Saved TFLite model: {tflite_path}")
    return tflite_path


if __name__ == "__main__":
    convert_model_to_tflite()

