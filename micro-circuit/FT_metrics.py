''' import aqua '''
from aqua.batchAQUA_general import batchAQUA
from aqua.AQUA_general import AQUA
from aqua.utils import * 

'''general imports''' 
import numpy as np
import pandas as pd
from brian2 import *
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.signal import convolve, windows, find_peaks, butter, sosfilt
from scipy.ndimage import gaussian_filter


def preprocess_fft(bin_spikes, dt, max_spike_freq = 100, gauss_sigma = 2.0, FILTER = True):
    """
    Pre-processing steps for the fft peak finding analysis and FT_distance calculations. 
    
    """

    # subtract the mean to remove 0 peak
    bin_spikes -= np.mean(bin_spikes)

    if FILTER:
        # apply a butterworth filter with a target cutoff frequency to the spike train
        bw_order = 10
        bw_filter = butter(N = bw_order, Wn = max_spike_freq, btype = 'lowpass', fs = 1000/dt, output = 'sos')

        filtered_spikes = sosfilt(bw_filter, bin_spikes)
    else:
        filtered_spikes = bin_spikes
    
    fft, freq = calculate_FT(filtered_spikes, dt)

    n_freq = len(freq[(freq >= 0.) & (freq <= 1.1*max_spike_freq)])
    
    # frequency values
    fft_freqs = freq[:n_freq]

    # fourier transform output
    psd = np.abs(fft[:n_freq]) ** 2
    psd /= np.linalg.norm(psd)      # normalise

    # gaussian_filter
    gauss_psd = gaussian_filter(psd, sigma = gauss_sigma)


    return gauss_psd, fft_freqs


def calculate_FT(binary_spikes, dt, filter = None):
    '''
    calculate the FFT of a binary time series representing spiking activity.
    time series is convolved with a filter to smooth it.
    Params:
    - - -
    binary_spikes:          1d array
                            each row is a different binary time series representing spiking
    dt:                     float
                            time step of the simulation
    filter;                 array
                            choice of filter for convolution
    
    Returns
    - - - 
    FFT                     array
                            FFT spectrum
    FFT_frequencies         array
                            frequencies corresponding to each element in FFT
    '''

    if filter is None:
        # if filter is none, calculate the spectrum on the binary spike time series
        # calculate FFT
        FFT = np.fft.fft(binary_spikes)
        # calculate corresponding frequencies
        FFT_frequencies = np.fft.fftfreq(len(binary_spikes), d = dt/1000)
    
    else:
            
        # convolve binary spikes
        freq = convolve(binary_spikes, filter)[:np.shape(binary_spikes)[0]]
        # calculate FFT
        FFT = np.fft.fft(freq)
        # calculate corresponding frequencies
        FFT_frequencies = np.fft.fftfreq(len(freq), d = dt/1000)

    return FFT, FFT_frequencies

def calculate_FT_diff(FFT1, FFT2, FFT_freq, freq_cutoff = 100):
    '''
    Calculates difference in the area between both FFT curves. Serves as a metric of the degree of synchrony and entrainment.

    Each FFT curve is normalised before differencing. The maximum possible difference is thus 2, and the minimum is 0.

    Params:
    - - - 
    FFT1, FFT2              array
                            returned from np.fft.fft function
    FFT_freq                array
                            corresponding frequencies
    freq_cutoff             float
                            the cutoff frequency
    
    Returns:
    - - -
    diff                    float
                            difference in areas of the FFT curves up to freq_cutoff
    '''

    cutoff_idx = np.argwhere(FFT_freq == freq_cutoff)[0][0]
    # only take values up to cutoff
    sub_FFT1 = np.abs(FFT1[:len(FFT_freq)//2])[:cutoff_idx]
    sub_FFT2 = np.abs(FFT2[:len(FFT_freq)//2])[:cutoff_idx]
    sub_freq = FFT_freq[:cutoff_idx]

    # normalise each curve
    sub_FFT1 /= np.linalg.norm(sub_FFT1)
    sub_FFT2 /= np.linalg.norm(sub_FFT2)

    # difference
    diff = np.sum(np.abs(sub_FFT2 - sub_FFT1))

    return diff

def rolling_FT_diff(binary_spikes1, binary_spikes2, dt, window, filter = None, freq_cutoff = 100):
    '''
    Calculate the rolling Fourier Transform difference to measure how synchrony
    converges over time.

    '''

    assert len(binary_spikes1) == len(binary_spikes2), "Both time series must be the same length"

    # if no filter given
    if filter is None:
        # if no filter, use a gaussian
        filter = windows.gaussian(M = 10000, std = 100)
        filter /= filter.sum()    # normalise

    T = np.shape(binary_spikes1)[0]      # length of time series

    rolling_FT = np.zeros(T - window)   # output rolling distance

    for t in range(T - window):
        
        fft1, fft1_freq = calculate_FT(binary_spikes1[t:t+window], dt, filter)
        fft2, fft2_freq = calculate_FT(binary_spikes2[t:t+window], dt, filter)

        # calc. diff
        diff = calculate_FT_diff(fft1, fft2, fft1_freq, freq_cutoff)

        # add to output
        rolling_FT[t] = diff

    return rolling_FT


def get_top_fft_peaks(fft_values, fft_freqs, min_freq=0, num_peaks=1, prominence=0.005):
    """
    Identifies the top N peak frequencies and magnitudes as separate arrays.
    
    Returns:
    - peak_freqs: np.array of frequencies
    - peak_heights: np.array of magnitudes
    """
    
    # 1. Mask positive frequencies
    positive_mask = fft_freqs >= min_freq
    freqs_filtered = fft_freqs[positive_mask]
    magnitudes = np.abs(fft_values[positive_mask])
    
    # 2. Find local maxima
    peak_indices, _ = find_peaks(magnitudes, prominence = prominence)
    
    found_freqs = freqs_filtered[peak_indices]
    found_heights = magnitudes[peak_indices]
    
    # 3. Sort and slice
    sorted_indices = np.argsort(found_heights)[::-1]
    top_indices = sorted_indices[:num_peaks]
    
    # 4. Convert to separate NumPy arrays
    peak_freqs = found_freqs[top_indices]
    peak_heights = found_heights[top_indices]
    
    return peak_freqs, peak_heights

def calculate_ISI_diff(isi_counts1, isi_counts2, bin_edges):
    '''
    Returns the 'distance' between 2 ISI histograms with the same bin_edges.
    The distance is calculated much like the FT_difference above
    
    '''

    norm_counts1 = isi_counts1 / np.sum(isi_counts1)
    norm_counts2 = isi_counts2 / np.sum(isi_counts2)

    diff = np.sqrt((norm_counts1 - norm_counts2)**2)

    return diff