"""
Simple test script to verify TFLite model is working correctly
"""

import numpy as np
import tensorflow as tf

def test_tflite_model():
    """
    Test if the TFLite model can be loaded and run
    """
    print("="*60)
    print("TFLite Model Test")
    print("="*60)
    
    model_path = 'MCNN_final_float16_selectops.tflite'
    
    # Test 1: Load the model
    print("\n[TEST 1] Loading model...")
    try:
        interpreter = tf.lite.Interpreter(
            model_path=model_path,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF
        )
        interpreter.allocate_tensors()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return False
    
    # Test 2: Check input/output details
    print("\n[TEST 2] Checking model structure...")
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"✅ Number of inputs: {len(input_details)}")
    print(f"✅ Number of outputs: {len(output_details)}")
    
    for i, detail in enumerate(input_details):
        print(f"   Input {i}: name='{detail['name']}', shape={detail['shape']}, dtype={detail['dtype']}")
    
    for i, detail in enumerate(output_details):
        print(f"   Output {i}: name='{detail['name']}', shape={detail['shape']}, dtype={detail['dtype']}")
    
    # Test 3: Run dummy inference
    print("\n[TEST 3] Running dummy inference...")
    try:
        # Create dummy data matching expected input shape
        # Your model expects 2 inputs with shape (batch, time_steps, features)
        # Using shape (1, 10, 2048, 1) as a test based on your windowed signal
        
        # For dynamic shapes, we'll use a small test size
        dummy_data = np.random.randn(5, 2048, 1).astype(np.float32)
        
        # Resize tensors if needed (for dynamic shapes)
        if -1 in input_details[0]['shape']:
            interpreter.resize_tensor_input(input_details[0]['index'], dummy_data.shape)
            interpreter.resize_tensor_input(input_details[1]['index'], dummy_data.shape)
            interpreter.allocate_tensors()
        
        # Set inputs
        interpreter.set_tensor(input_details[0]['index'], dummy_data)
        interpreter.set_tensor(input_details[1]['index'], dummy_data)
        
        # Run inference
        interpreter.invoke()
        
        # Get output
        output = interpreter.get_tensor(output_details[0]['index'])
        
        print(f"✅ Inference successful!")
        print(f"   Output shape: {output.shape}")
        print(f"   Output sample: {output[0]}")
        
    except Exception as e:
        print(f"❌ Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # All tests passed
    print("\n" + "="*60)
    print("🎉 ALL TESTS PASSED!")
    print("="*60)
    print("\nYour TFLite model is ready to use!")
    print("Run: python infer_tflite_fixed.py")
    return True

if __name__ == "__main__":
    test_tflite_model()