"""Filtering functions."""

import numpy as np
from scipy.signal import butter, filtfilt


def bandpass_filter(data, fs, order=4, lowcut=None, highcut=None, ftype='band'):
    """Apply a Butterworth bandpass filter.

    Parameters
    ----------
        data : array-like
            The input signal to filter.
        fs : float
            Sampling frequency in Hz.
        lowcut : float or NoneType kwarg None default
            Low frequency cutoff in Hz.
        highcut : float or NoneType kwarg None default
            High frequency cutoff in Hz.
        order : int
            Filter order.
        ftype : str kwarg 'band' default
            determines what type of filter including 'band', 'high', and 'low'

    Returns
    -------
        Filtered data (same shape as input).
    """
    nyq = 0.5 * fs  # Nyquist Frequency
    if ftype == 'band':
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(order, [low, high], btype=ftype)  # Bandpass
    elif ftype == 'high':
        high = highcut / nyq
        b, a = butter(order, [high], btype=ftype)  # Highpass
    elif ftype == 'low':
        low = lowcut / nyq
        b, a = butter(order, [low], btype=ftype)  # Lowpass
    y = filtfilt(b, a, data)
    return y


def highpass_filter(data, cutoff, fs, order):
    """Filter magnetic field data with high pass filter.

    Parameters
    ----------
    data : array-like
        dataset to be filtered
    cutoff : float
        cutoff frequency
    fs : int
        data cadence
    order : int
        order for butterworth filter

    Returns
    -------
    array-like
        high-pass forward and backward filtered data
    """
    nyq = 0.5 * fs
    norm_cutoff = cutoff / nyq
    b, a = butter(order, norm_cutoff, btype='high')
    return filtfilt(b, a, data)


def naninterp(data):
    """Linearly interpolate over NaNs in 1D or 2D NumPy arrays.

    Parameters
    ----------
    data : np.ndarray
        A 1D or 2D array of data, which may contain NaNs. In 2D, rows = time,
        cols = components.

    Returns
    -------
    data_interp : array-like
        Array of same shape as input, with values perserved and NaNs linearly
        interpolated.

    Raises
    ------
    ValueError
        If the input array is not 1D or 2D
    """
    data = np.asarray(data)
    if data.ndim == 1:
        x = np.arange(data.shape[0])
        data_interp = data.copy()
        nans = np.isnan(data_interp)

        if not np.all(nans):  # Avoid all-NaN case
            data_interp[nans] = np.interp(x[nans], x[~nans], data_interp[~nans])
    elif data.ndim == 2:
        data_interp = data.copy()
        for i in range(data.shape[1]):
            x = np.arange(data.shape[0])
            y = data[:, i]
            nans = np.isnan(y)

            if np.all(nans):
                continue

            y[nans] = np.interp(x[nans], x[~nans], y[~nans])
            data_interp[:, i] = y
    else:
        raise ValueError("Input array must be 1D or 2D.")

    return data_interp
