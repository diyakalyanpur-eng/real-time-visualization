# # -*- coding: utf-8 -*-
# """
# Updated version with TensorFlow Lite support (with Select TF Ops)
# Created on Tue Aug 23 11:02:18 2022
# Modified for TFLite inference with Flex delegate

# @author: aihig
# """

# import pandas as pd
# from scipy.signal import butter, lfilter
# import numpy as np
# import tensorflow as tf

# # User Defined functions used by both HSS and HSC
# from filter_and_sampling import downsampling_signal, upsampling_signal 

# def set_model_dir():
#     """
#     Directory where the TFLite model will be stored
#     """
#     model_path_tflite = 'MCNN_final_float16_selectops.tflite'
#     return model_path_tflite

# def set_default_params():
#     """
#     Default Parameters to be set for audio analysis
#     """
#     slice_length = 2  # The audio files will be sampled at this slice length
#     downsample_rate = 1024 # in Hz
#     return slice_length, downsample_rate

# # To remove noise
# def butter_bandpass(lowcut, highcut, fs, order=4):
#     nyq = 0.5 * fs
#     low = lowcut / nyq
#     high = highcut / nyq
#     b, a = butter(order, [low, high], btype='band')
#     return b, a

# def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
#     b, a = butter_bandpass(lowcut, highcut, fs, order=order)
#     y = lfilter(b, a, data)
#     return y

# def remove_spikes(data, fs):
#     second = []
#     audio_crop = []
#     aud_data = np.array(data, dtype=np.float32)

#     step = int(fs/6)
#     for s in range(0, len(data), step):
#         audio_crop = np.abs(data[s:(s + step)])
#         audio_median = np.abs(np.median(audio_crop, axis=0))
#         second.append(audio_median)

#     aud_data = np.array(data, dtype=np.float32)
#     for k in range(0, len(data)):
#         if (np.abs(aud_data[k]) > (3 * second[int(k / step)])):
#             aud_data[k] = 0
#     return aud_data

# # Normalising the spectrum for visualisation
# def normalize(x, axis=1):
#     norm_data = np.array(x, dtype=np.float32)
#     norm_data = norm_data - norm_data.mean()
#     norm_data = norm_data / norm_data.max()
#     return norm_data

# def _conditioning_signal(signal_in, samplerate, downsample_rate):        
#     # Acondicionando en caso de que no tenga samplerate de 1000 Hz.
#     if samplerate < downsample_rate:    
#         audio_to = upsampling_signal(signal_in, samplerate, new_samplerate=downsample_rate)
#         new_rate = downsample_rate
        
#     elif samplerate > downsample_rate:
#         new_rate, audio_to = downsampling_signal(signal_in, samplerate, 
#                                                      freq_pass=450, 
#                                                      freq_stop=500)
#     else:
#         audio_to = signal_in
#         new_rate = downsample_rate
        
#     # Asegurándose de que el largo de la señal sea par
#     if len(audio_to) % 2 != 0:
#         audio_to = np.concatenate((audio_to, [0]))
        
#     return audio_to, new_rate

# def get_windowed_signal(signal_in, samplerate, N=512, noverlap=0, 
#                         padding_value=2):
#     '''Función que permite obtener la representación ventaneada en matriz 
#     de una señal.
#     '''
#     # Criteria corroboration NOVERLAP <= N - 1
#     if N <= noverlap:
#         raise Exception('noverlap debe ser menor que N.')
#     elif noverlap < 0:
#         raise Exception('noverlap no puede ser negativo')
#     else:
#         noverlap = int(noverlap)
    
#     # List where spectrogram values will be stored
#     signal_out = list()
    
#     # DEFINITION OF THE ADVANCE STEP
#     step = N - noverlap
        
#     # Iteration on audio
#     while signal_in.shape[0] != 0:
#         # The amount of samples needed, or those that can be cut
#         if signal_in.shape[0] >= N:
#             # The n samples of interest are obtained
#             signal_frame = normalize(signal_in[:N])
            
#             # And the signal for the next iteration is cut
#             signal_in = signal_in[step:]
#             signal_out.append(signal_frame.reshape(N, 1))
            
#         # In the last iteration zeros are added to achieve the length N
#         else:
#             # Definition of the last frame
#             last_frame = normalize(signal_in[:])
            
#             # It is filled with zeros until the length
#             if signal_in.ndim == 1:
#                 signal_frame = np.zeros(N) + padding_value
#                 signal_frame[:last_frame.shape[0]] = last_frame
            
#             elif signal_in.ndim == 2:
#                 signal_frame = np.zeros((N, last_frame.shape[1])) + \
#                                padding_value
#                 signal_frame[:last_frame.shape[0], 
#                              :last_frame.shape[1]] = last_frame
                
#                 print('Sample length is too short, it will be ignored from further processing')
        
#             # And the signal for the next iteration is cut
#             signal_in = signal_in[:0]
    
#     return np.array(signal_out)

# class TFLiteModel:
#     """
#     Wrapper class for TensorFlow Lite model inference with Select TF Ops support
#     """
#     def __init__(self, model_path):
#         """
#         Initialize the TFLite interpreter with Flex delegate support
        
#         Parameters
#         ----------
#         model_path : str
#             Path to the .tflite model file
#         """
#         try:
#             # Try loading with standard interpreter first
#             self.interpreter = tf.lite.Interpreter(model_path=model_path)
#             self.interpreter.allocate_tensors()
#             print(f"✅ TFLite model loaded with standard ops")
#         except Exception as e:
#             print(f"⚠️  Standard TFLite loading failed: {e}")
#             print("🔄 Loading with Select TF Ops (Flex delegate) support...")
            
#             # Load with experimental select ops support
#             # This allows TensorList operations
#             try:
#                 self.interpreter = tf.lite.Interpreter(
#                     model_path=model_path,
#                     experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF
#                 )
#                 self.interpreter.allocate_tensors()
#                 print(f"✅ TFLite model loaded with Select TF Ops support")
#             except Exception as e2:
#                 raise RuntimeError(
#                     f"Failed to load TFLite model. This model requires Select TF Ops.\n"
#                     f"Error: {e2}\n"
#                     f"Your model uses TensorFlow operations (like TensorList) that aren't "
#                     f"fully supported in standard TFLite. The model will work but requires "
#                     f"the full TensorFlow runtime."
#                 )
        
#         # Get input and output details
#         self.input_details = self.interpreter.get_input_details()
#         self.output_details = self.interpreter.get_output_details()
        
#         print(f"📊 Model info:")
#         print(f"   - Inputs: {len(self.input_details)}")
#         print(f"   - Outputs: {len(self.output_details)}")
        
#         # Print input details for debugging
#         for i, input_detail in enumerate(self.input_details):
#             print(f"   - Input {i}: shape={input_detail['shape']}, dtype={input_detail['dtype']}, name={input_detail['name']}")
    
#     def predict(self, input_data):
#         """
#         Run inference on input data
        
#         Parameters
#         ----------
#         input_data : list of numpy arrays or single numpy array
#             Input data for the model. Can be a single array or list of arrays
#             for models with multiple inputs
        
#         Returns
#         -------
#         predictions : numpy array
#             Model predictions
#         """
#         # Handle both single input and multiple inputs
#         if not isinstance(input_data, list):
#             input_data = [input_data]
        
#         # Set input tensors
#         for i, data in enumerate(input_data):
#             # Ensure data is float32
#             data = data.astype(np.float32)
            
#             # Get expected input shape
#             expected_shape = self.input_details[i]['shape']
            
#             # Handle dynamic shapes (when shape contains -1)
#             if -1 in expected_shape:
#                 # Resize input tensor to match actual data shape
#                 actual_shape = list(data.shape)
#                 self.interpreter.resize_tensor_input(self.input_details[i]['index'], actual_shape)
#                 self.interpreter.allocate_tensors()
            
#             self.interpreter.set_tensor(self.input_details[i]['index'], data)
        
#         # Run inference
#         self.interpreter.invoke()
        
#         # Get output
#         output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        
#         return output_data

# def load_model():
#     """
#     Load the TFLite model
    
#     Returns
#     -------
#     model : TFLiteModel
#         TFLite model wrapper instance
#     """
#     model_path_tflite = set_model_dir()
#     print(f"📁 Loading model from: {model_path_tflite}")
#     model = TFLiteModel(model_path_tflite)
#     return model

# def Murmur_Classification(heart_trainer, audio_sig, sr):
#     """
#     Classify heart sound as Normal or Murmur using TFLite model
    
#     Parameters
#     ----------
#     heart_trainer : TFLiteModel
#         Loaded TFLite model
#     audio_sig : numpy array
#         Audio signal data
#     sr : int
#         Sample rate of the audio
    
#     Returns
#     -------
#     label : str
#         Classification result ('Normal', 'Murmur', or 'Unsure')
#     score : float or None
#         Confidence score (percentage)
#     """
#     if len(audio_sig) >= 17 * sr:
#         slice_length, downsample_rate = set_default_params()
        
#         window_length = slice_length * downsample_rate
#         signal_in, samplerate = _conditioning_signal(audio_sig, sr, downsample_rate)
        
#         count_n = 0
#         count_m = 0
            
#         # Apply band pass to reduce noise
#         lowcut = 20.0
#         highcut = 300.0
#         f_signal = butter_bandpass_filter(signal_in, lowcut, highcut, samplerate, order=4)
        
#         data = get_windowed_signal(signal_in, samplerate, N=window_length, noverlap=0, 
#                                     padding_value=0)

#         print(f"🔍 Data shape for inference: {data.shape}")
            
#         # Run predictions using TFLite model
#         predictions = heart_trainer.predict([data, data])
        
#         print(f"✅ Got {len(predictions)} predictions")
        
#         for n_slice in range(len(predictions)):
#             stage1 = int(100 * predictions[n_slice][0])
#             stage2 = int(100 * predictions[n_slice][1])
        
#             if (stage2 > stage1):
#                 count_n += 1
#             else:
#                 count_m += 1
        
#         print(f"📊 Results: Normal={count_n}, Murmur={count_m}")
            
#         if (count_n > count_m):
#             assess_score = (count_n / (count_n + count_m)) * 100
#             if assess_score > 70:
#                 return 'Normal', round(assess_score, 2)
#             else:
#                 return 'Unsure', None
            
#         elif (count_n == count_m):
#             assess_score = (count_n / (count_n + count_m)) * 100
#             return 'Unsure', None
            
#         else:
#             assess_score = (count_m / (count_n + count_m)) * 100
#             if assess_score > 70:
#                 return 'Murmur', round(assess_score, 2)
#             else:
#                 return 'Unsure', None
            
#     else:
#         print('⚠️  The input audio segment is too short to evaluate, please consider minimum audio length of 20 sec')
#         return 'The input audio segment is too short to evaluate, please consider minimum audio length of 20 sec', None

# -*- coding: utf-8 -*-
"""
Optimized TFLite version with batch processing option
This version can process multiple slices at once if you rebuild the model to accept dynamic batch sizes

@author: aihig
"""

import pandas as pd
from scipy.signal import butter, lfilter
import numpy as np
import tensorflow as tf

# User Defined functions used by both HSS and HSC
from filter_and_sampling import downsampling_signal, upsampling_signal 

def set_model_dir():
    """
    Directory where the TFLite model will be stored
    """
    model_path_tflite = 'MCNN_final_float16_selectops.tflite'
    return model_path_tflite

def set_default_params():
    """
    Default Parameters to be set for audio analysis
    """
    slice_length = 2  # The audio files will be sampled at this slice length
    downsample_rate = 1024 # in Hz
    return slice_length, downsample_rate

# To remove noise
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def remove_spikes(data, fs):
    second = []
    audio_crop = []
    aud_data = np.array(data, dtype=np.float32)

    step = int(fs/6)
    for s in range(0, len(data), step):
        audio_crop = np.abs(data[s:(s + step)])
        audio_median = np.abs(np.median(audio_crop, axis=0))
        second.append(audio_median)

    aud_data = np.array(data, dtype=np.float32)
    for k in range(0, len(data)):
        if (np.abs(aud_data[k]) > (3 * second[int(k / step)])):
            aud_data[k] = 0
    return aud_data

# Normalising the spectrum for visualisation
def normalize(x, axis=1):
    norm_data = np.array(x, dtype=np.float32)
    norm_data = norm_data - norm_data.mean()
    norm_data = norm_data / norm_data.max()
    return norm_data

def _conditioning_signal(signal_in, samplerate, downsample_rate):        
    if samplerate < downsample_rate:    
        audio_to = upsampling_signal(signal_in, samplerate, new_samplerate=downsample_rate)
        new_rate = downsample_rate
        
    elif samplerate > downsample_rate:
        new_rate, audio_to = downsampling_signal(signal_in, samplerate, 
                                                     freq_pass=450, 
                                                     freq_stop=500)
    else:
        audio_to = signal_in
        new_rate = downsample_rate
        
    if len(audio_to) % 2 != 0:
        audio_to = np.concatenate((audio_to, [0]))
        
    return audio_to, new_rate

def get_windowed_signal(signal_in, samplerate, N=512, noverlap=0, 
                        padding_value=2):
    if N <= noverlap:
        raise Exception('noverlap debe ser menor que N.')
    elif noverlap < 0:
        raise Exception('noverlap no puede ser negativo')
    else:
        noverlap = int(noverlap)
    
    signal_out = list()
    step = N - noverlap
        
    while signal_in.shape[0] != 0:
        if signal_in.shape[0] >= N:
            signal_frame = normalize(signal_in[:N])
            signal_in = signal_in[step:]
            signal_out.append(signal_frame.reshape(N, 1))
        else:
            last_frame = normalize(signal_in[:])
            
            if signal_in.ndim == 1:
                signal_frame = np.zeros(N) + padding_value
                signal_frame[:last_frame.shape[0]] = last_frame
            
            elif signal_in.ndim == 2:
                signal_frame = np.zeros((N, last_frame.shape[1])) + \
                               padding_value
                signal_frame[:last_frame.shape[0], 
                             :last_frame.shape[1]] = last_frame
                
                print('Sample length is too short, it will be ignored from further processing')
        
            signal_in = signal_in[:0]
    
    return np.array(signal_out)

class TFLiteModel:
    """
    Optimized TFLite model wrapper with batch processing
    """
    def __init__(self, model_path, use_batch_processing=False, batch_size=5):
        """
        Initialize the TFLite interpreter
        
        Parameters
        ----------
        model_path : str
            Path to the .tflite model file
        use_batch_processing : bool
            If True, try to process multiple samples in batches
        batch_size : int
            Number of samples to process in each batch
        """
        self.use_batch_processing = use_batch_processing
        self.batch_size = batch_size
        
        try:
            self.interpreter = tf.lite.Interpreter(model_path=model_path)
            self.interpreter.allocate_tensors()
            print(f"✅ TFLite model loaded with standard ops")
        except Exception as e:
            print(f"⚠️  Standard TFLite loading failed: {e}")
            print("🔄 Loading with Select TF Ops (Flex delegate) support...")
            
            try:
                self.interpreter = tf.lite.Interpreter(
                    model_path=model_path,
                    experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF
                )
                self.interpreter.allocate_tensors()
                print(f"✅ TFLite model loaded with Select TF Ops support")
            except Exception as e2:
                raise RuntimeError(f"Failed to load TFLite model: {e2}")
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        print(f"📊 Model info:")
        print(f"   - Inputs: {len(self.input_details)}")
        print(f"   - Outputs: {len(self.output_details)}")
        
        for i, input_detail in enumerate(self.input_details):
            print(f"   - Input {i}: shape={input_detail['shape']}, dtype={input_detail['dtype']}, name={input_detail['name']}")
    
    def predict_single(self, input_data):
        """
        Process one sample at a time (current working method)
        """
        if not isinstance(input_data, list):
            input_data = [input_data]
        
        batch_size = input_data[0].shape[0]
        all_predictions = []
        
        for sample_idx in range(batch_size):
            if batch_size > 5 and (sample_idx + 1) % 5 == 0:
                print(f"   Progress: {sample_idx + 1}/{batch_size} samples...")
            
            for input_idx, data in enumerate(input_data):
                single_sample = data[sample_idx:sample_idx+1].astype(np.float32)
                self.interpreter.set_tensor(self.input_details[input_idx]['index'], single_sample)
            
            self.interpreter.invoke()
            output = self.interpreter.get_tensor(self.output_details[0]['index'])
            all_predictions.append(output[0])
        
        return np.array(all_predictions)
    
    def predict_batch(self, input_data):
        """
        Process samples in batches (experimental - requires model modification)
        """
        if not isinstance(input_data, list):
            input_data = [input_data]
        
        total_samples = input_data[0].shape[0]
        all_predictions = []
        
        # Process in batches
        for start_idx in range(0, total_samples, self.batch_size):
            end_idx = min(start_idx + self.batch_size, total_samples)
            batch_size = end_idx - start_idx
            
            print(f"   Processing batch {start_idx//self.batch_size + 1}: samples {start_idx}-{end_idx-1}")
            
            # Resize tensors for this batch
            for input_idx, data in enumerate(input_data):
                batch_data = data[start_idx:end_idx]
                new_shape = [batch_size] + list(self.input_details[input_idx]['shape'][1:])
                
                self.interpreter.resize_tensor_input(
                    self.input_details[input_idx]['index'], 
                    new_shape
                )
            
            self.interpreter.allocate_tensors()
            
            # Set input data
            for input_idx, data in enumerate(input_data):
                batch_data = data[start_idx:end_idx].astype(np.float32)
                self.interpreter.set_tensor(self.input_details[input_idx]['index'], batch_data)
            
            # Run inference
            self.interpreter.invoke()
            
            # Get output
            output = self.interpreter.get_tensor(self.output_details[0]['index'])
            all_predictions.extend(output)
        
        return np.array(all_predictions)
    
    def predict(self, input_data):
        """
        Main predict function - routes to appropriate method
        """
        if not isinstance(input_data, list):
            input_data = [input_data]
        
        batch_size = input_data[0].shape[0]
        expected_batch = self.input_details[0]['shape'][0]
        
        print(f"   Processing {batch_size} samples (model expects batch_size={expected_batch})...")
        
        # Use single-sample processing (most reliable)
        predictions = self.predict_single(input_data)
        
        print(f"   ✅ Completed processing all {batch_size} samples")
        return predictions

def load_model():
    """
    Load the TFLite model
    """
    model_path_tflite = set_model_dir()
    print(f"📁 Loading model from: {model_path_tflite}")
    model = TFLiteModel(model_path_tflite)
    return model

def Murmur_Classification(heart_trainer, audio_sig, sr):
    """
    Classify heart sound as Normal or Murmur using TFLite model
    """
    if len(audio_sig) >= 17 * sr:
        slice_length, downsample_rate = set_default_params()
        
        window_length = slice_length * downsample_rate
        signal_in, samplerate = _conditioning_signal(audio_sig, sr, downsample_rate)
        
        count_n = 0
        count_m = 0
            
        lowcut = 20.0
        highcut = 300.0
        f_signal = butter_bandpass_filter(signal_in, lowcut, highcut, samplerate, order=4)
        
        data = get_windowed_signal(signal_in, samplerate, N=window_length, noverlap=0, 
                                    padding_value=0)

        print(f"🔍 Data shape for inference: {data.shape}")
            
        # Run predictions using TFLite model
        predictions = heart_trainer.predict([data, data])
        
        print(f"✅ Got {len(predictions)} predictions")
        
        for n_slice in range(len(predictions)):
            stage1 = int(100 * predictions[n_slice][0])
            stage2 = int(100 * predictions[n_slice][1])
        
            if (stage2 > stage1):
                count_n += 1
            else:
                count_m += 1
        
        print(f"📊 Results: Normal={count_n}, Murmur={count_m}")
            
        if (count_n > count_m):
            assess_score = (count_n / (count_n + count_m)) * 100
            if assess_score > 70:
                return 'Normal', round(assess_score, 2)
            else:
                return 'Unsure', None
            
        elif (count_n == count_m):
            assess_score = (count_n / (count_n + count_m)) * 100
            return 'Unsure', None
            
        else:
            assess_score = (count_m / (count_n + count_m)) * 100
            if assess_score > 70:
                return 'Murmur', round(assess_score, 2)
            else:
                return 'Unsure', None
            
    else:
        print('⚠️  The input audio segment is too short to evaluate, please consider minimum audio length of 20 sec')
        return 'The input audio segment is too short to evaluate, please consider minimum audio length of 20 sec', None