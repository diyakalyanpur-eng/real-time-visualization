# -*- coding: utf-8 -*-
"""
Created on Tue Aug 23 11:02:18 2022

@author: aihig
"""


import pandas as pd
from scipy.signal import butter, lfilter
import numpy as np
import tensorflow as tf
from tensorflow import keras
#from keras import Sequential, model_from_json
from keras.models import Sequential, model_from_json
#from tensorflow.keras.engine.functional import Functional
# User Defined functions used by both HSS and HSC
from filter_and_sampling import downsampling_signal, upsampling_signal 

def set_model_dir():

    # Directory where the image  model will be stored
    model_path_json = 'MCNN_final.json'  # Json file for the image model
    model_path_wts = 'MCNN_final.h5'  # Store the weights

    return model_path_json, model_path_wts

def set_default_params():
    # Default Parameters to be set for audio analysis
    slice_length = 2  # The audio files will be sampled at this slice length
    downsample_rate = 1024 # in Hz

    return slice_length,downsample_rate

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

def remove_spikes(data,fs):
    second = []
    audio_crop = []
    aud_data = np.array(data, dtype=np.float32)

    step = int(fs/6)
    for s in range(0, len(data), step):
        audio_crop = np.abs(data[s:(s + step)])
        audio_median = np.abs(np.median(audio_crop,axis=0))
        second.append(audio_median)

    aud_data = np.array(data, dtype=np.float32)
    for k in range(0, len(data)):
        if (np.abs(aud_data[k]) > (3 * second[int(k / step)])):
            aud_data[k] = 0
    return aud_data

# Normalising the spectrum for visualisation
def normalize(x, axis=1):
    norm_data = np.array(x, dtype=np.float32)
    norm_data = norm_data-norm_data.mean()
    norm_data = norm_data/norm_data.max()

    return norm_data

def _conditioning_signal(signal_in, samplerate, downsample_rate):        
        # Acondicionando en caso de que no tenga samplerate de 1000 Hz.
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
        
    # Asegurándose de que el largo de la señal sea par
    if len(audio_to) % 2 != 0:
            audio_to = np.concatenate((audio_to, [0]))
        
    return audio_to, new_rate

def get_windowed_signal(signal_in, samplerate, N=512, noverlap=0, 
                        padding_value=2):
    '''Función que permite obtener la representación ventaneada en matriz 
    de una señal. Se diferencia de la original en que es utilizada para 
    una matriz de dimensiones (len(signal_in), 1).
    
    Parameters
    ----------
    signal_in : ndarray
        Señal de entrada a transformar. Puede tener más de un canal (por 
        ejemplo: audio, wavelets, shannon, etc.)
    samplerate : int
        Tasa de muestreo de la señal de entrada.
    N : int, optional
        Cantidad de puntos a utilizar por ventana. Por defecto es 512.
    noverlap : int, optional
        Cantidad de puntos de traslape que se utiliza para calcular la 
        matriz. Por defecto es 0.
    padding_value : float, optional
        Valor que se utiliza para hacer padding de la señal cuando se 
        encuentra en la última ventana (que generalmente tiene menos) 
        puntos que las anteriores. Por defecto es 2.
        
    Returns
    -------
    signal_out : ndarray
        Arreglo de ventanas desplazadas (delay) de la señal.
        
    References
    ----------
    [1] Renna, F., Oliveira, J., & Coimbra, M. T. (2019). Deep convolutional 
        neural networks for heart sound segmentation. IEEE journal of 
        biomedical and health informatics, 23(6), 2435-2445.
    '''
    # Criteria corroboration NOVERLAP <= N - 1
    if N <= noverlap:
        raise Exception('noverlap debe ser menor que N.')
    elif noverlap < 0:
        raise Exception('noverlap no puede ser negativo')
    else:
        noverlap = int(noverlap)
    
    # List where spectrogram values ​​will be stored
    signal_out = list()
    
    # DEFINITION OF THE ADVANCE STEP
    step = N - noverlap
        
    # Iteration on audio
    while signal_in.shape[0] != 0:
        # The amount of samples needed, or those that can be cut
        if signal_in.shape[0] >= N:
            # The n samples of interest are obtained
            signal_frame = normalize(signal_in[:N])
            
            # And the signal for the next iteration is cut
            signal_in = signal_in[step:]
            signal_out.append(signal_frame.reshape(N,1))
            
        # In the last iteration zeros are added to achieve the length N
        else:
            # Definition of the last frame
            last_frame = normalize(signal_in[:])
            
            # It is filled with zeros until the length
            if signal_in.ndim == 1:
                signal_frame = np.zeros(N) + padding_value
                signal_frame[:last_frame.shape[0]] = last_frame
            
            elif signal_in.ndim == 2:
                signal_frame = np.zeros((N, last_frame.shape[1])) + \
                               padding_value
                signal_frame[:last_frame.shape[0], 
                             :last_frame.shape[1]] = last_frame
                
                print('Sample length is too short, it will be ignored from further processing')
        
            # And the signal for the next iteration is cut
            signal_in = signal_in[:0]
        
        # Adding to spectrum vectors
        # signal_out.append(signal_frame.reshape(N,1))
    
    return np.array(signal_out)

def load_model():
    # load the CNN model form json
    model_path_json, model_path_wts= set_model_dir()
  
    json_file = open(model_path_json, 'r')
    loaded_model_json = json_file.read()
    json_file.close()
    heart_trainer = model_from_json(loaded_model_json)
    # load weights into new model
    heart_trainer.load_weights(model_path_wts)
    # print("Loaded model from disk")
    model = heart_trainer

    return model

def Murmur_Classification(heart_trainer, audio_sig, sr):

    if len(audio_sig)>=17*sr:
        slice_length,downsample_rate = set_default_params()
        
        
        # # Load Model for prediction
        # heart_trainer = load_model()
        # heart_trainer.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        # # heart_trainer.summary()
        
        window_length = slice_length*downsample_rate
        signal_in, samplerate = _conditioning_signal(audio_sig, sr, downsample_rate)
        # print(samplerate)
        count_n = 0
        count_m = 0
            
        # Apply band pass to reduce noise
        lowcut = 20.0
        highcut = 300.0
        f_signal = butter_bandpass_filter(signal_in, lowcut, highcut, samplerate, order=4)
        
        data = get_windowed_signal(signal_in, samplerate, N=window_length, noverlap=0, 
                                    padding_value=0)

        print(data.shape)
            
        # predictions = heart_trainer.predict(data)
        predictions = heart_trainer.predict([data, data])
        for n_slice in range(len(predictions)):
            stage1 = int(100 * predictions[n_slice][0])
            stage2 = int(100 * predictions[n_slice][1])
        
            if (stage2 > stage1):
                count_n += 1
            else:
                count_m += 1
            
        if (count_n > count_m):
            assess_score = (count_n / (count_n+count_m)) * 100
            if assess_score > 70:
                return 'Normal', round(assess_score,2)
            else:
                return 'Unsure', None
            
        elif (count_n == count_m):
            assess_score = (count_n / (count_n+count_m)) * 100
            return 'Unsure', None
            
        else:
            assess_score = (count_m / (count_n+count_m)) * 100
            if assess_score > 70:
                return 'Murmur', round(assess_score,2)
            else:
                return 'Unsure', None
            
    else:
        print('The input audio segment is too short to evaluate, please consider minimum audio length of 20 sec')
    return 'The input audio segment is too short to evaluate, please consider minimum audio length of 20 sec', None
