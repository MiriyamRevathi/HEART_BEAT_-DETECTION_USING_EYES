import numpy as np
from scipy.signal import butter, filtfilt

signal_buffer = []

BUFFER_SIZE = 150


def extract_green_signal(roi):

    if roi.size == 0:
        return None

    green_channel = roi[:, :, 1]

    mean_green = np.mean(green_channel)

    return mean_green


def update_signal_buffer(value):

    global signal_buffer

    signal_buffer.append(value)

    if len(signal_buffer) > BUFFER_SIZE:
        signal_buffer.pop(0)

    return signal_buffer


def bandpass_filter(signal, fps=30):

    if len(signal) < 30:
        return signal

    lowcut = 0.9
    highcut = 2.0

    nyquist = 0.5 * fps

    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(
        3,
        [low, high],
        btype="band"
    )

    filtered_signal = filtfilt(
        b,
        a,
        signal
    )

    return filtered_signal