import numpy as np
from scipy.signal import detrend
from scipy.fft import fft

from utils.signal_processor import bandpass_filter

bpm_history = []


def estimate_bpm(signal, fps=30):

    if len(signal) < 90:
        return 0, 0

    signal = np.array(signal)

    signal = detrend(signal)

    signal = bandpass_filter(
        signal,
        fps
    )

    fft_values = np.abs(
        fft(signal)
    )

    frequencies = np.fft.fftfreq(
        len(signal),
        d=1 / fps
    )

    valid = (
        (frequencies > 0.9) &
        (frequencies < 2.0)
    )

    frequencies = frequencies[valid]
    fft_values = fft_values[valid]

    if len(fft_values) == 0:
        return 0, 0

    peak_frequency = frequencies[
        np.argmax(fft_values)
    ]

    bpm = int(
        peak_frequency * 60
    )

    if bpm < 50 or bpm > 120:
        return 0, 0

    return bpm, round(
        peak_frequency,
        2
    )


def smooth_bpm(current_bpm):

    global bpm_history

    if current_bpm > 0:
        bpm_history.append(
            current_bpm
        )

    if len(bpm_history) > 10:
        bpm_history.pop(0)

    if len(bpm_history) == 0:
        return 0

    return int(
        sum(bpm_history) /
        len(bpm_history)
    )