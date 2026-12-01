
"""Oscillation Solver Module.

Models a 2 kg mass attached to a 200 N/m spring.

Uses:
    - SymPy for analytical differential equation solving.
    - NumPy and SciPy for signal processing and FFT analysis.
    - Matplotlib for visualization.
"""

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt


FloatArray = NDArray[np.float64]


def solve_exact_oscillation() -> tuple[sp.Expr, Callable]:
    """Solve the spring-mass differential equation analytically.

    Equation:
        2*x''(t) + 200*x(t) = 0

    Initial conditions:
        x(0) = 1.5 m
        x'(0) = 0 m/s

    Returns:
        A tuple containing the symbolic solution and its
        vectorized NumPy equivalent.
    """
    t = sp.Symbol("t", real=True)
    x = sp.Function("x")(t)

    ode = sp.Eq(2 * x.diff(t, 2) + 200 * x, 0)

    initial_conditions = {
        x.subs(t, 0): 1.5,
        x.diff(t).subs(t, 0): 0,
    }

    solution = sp.dsolve(ode, ics=initial_conditions)
    x_expr = solution.rhs

    x_exact_fn = sp.lambdify(t, x_expr, modules="numpy")

    return x_expr, x_exact_fn


def analyze_frequency_spectrum(
    raw_signal: FloatArray,
    fs: float,
) -> tuple[FloatArray, FloatArray, float, float]:
    """Calculate the single-sided FFT amplitude spectrum.

    Identifies the two strongest non-DC frequency components.

    Args:
        raw_signal: Noisy sensor measurements.
        fs: Sampling frequency in Hz.

    Returns:
        Frequencies, amplitudes, natural frequency, and
        noise frequency.
    """
    if raw_signal.ndim != 1 or raw_signal.size < 2:
        raise ValueError("raw_signal must be a 1D array with at least 2 samples.")

    if fs <= 0:
        raise ValueError("Sampling frequency must be positive.")

    n = raw_signal.size

    fft_values = rfft(raw_signal)
    frequencies = rfftfreq(n, d=1.0 / fs)

    amplitudes = np.abs(fft_values) / n

    # Correct single-sided amplitude scaling.
    if n % 2 == 0:
        amplitudes[1:-1] *= 2.0
    else:
        amplitudes[1:] *= 2.0

    # Exclude DC when searching for dominant frequencies.
    peak_indices = np.argsort(amplitudes[1:])[-2:] + 1

    # Sort peaks by amplitude, strongest first.
    peak_indices = peak_indices[
        np.argsort(amplitudes[peak_indices])[::-1]
    ]

    natural_frequency = float(frequencies[peak_indices[0]])
    noise_frequency = float(frequencies[peak_indices[1]])

    return (
        frequencies,
        amplitudes,
        natural_frequency,
        noise_frequency,
    )


def apply_lowpass_filter(
    raw_signal: FloatArray,
    clean_signal: FloatArray,
    fs: float = 200.0,
    cutoff: float = 10.0,
    order: int = 4,
) -> tuple[FloatArray, float, float]:
    """Apply a zero-phase Butterworth low-pass filter.

    Args:
        raw_signal: Noisy sensor measurements.
        clean_signal: Noise-free reference signal.
        fs: Sampling frequency in Hz.
        cutoff: Filter cutoff frequency in Hz.
        order: Butterworth filter order.

    Returns:
        Filtered signal, raw RMSE, and filtered RMSE.
    """
    if raw_signal.ndim != 1 or clean_signal.ndim != 1:
        raise ValueError("Input signals must be one-dimensional.")

    if raw_signal.shape != clean_signal.shape:
        raise ValueError("Input signals must have matching shapes.")

    if fs <= 0 or not 0 < cutoff < fs / 2:
        raise ValueError("Cutoff must be between 0 and the Nyquist frequency.")

    if order < 1:
        raise ValueError("Filter order must be at least 1.")

    # Design Butterworth low-pass filter.
    b, a = butter(
        N=order,
        Wn=cutoff,
        btype="low",
        fs=fs,
    )

    # Apply zero-phase filtering.
    recovered_signal = filtfilt(b, a, raw_signal)

    # Calculate reconstruction errors.
    rmse_raw = float(
        np.sqrt(np.mean((raw_signal - clean_signal) ** 2))
    )

    rmse_filtered = float(
        np.sqrt(np.mean((recovered_signal - clean_signal) ** 2))
    )

    return recovered_signal, rmse_raw, rmse_filtered


def plot_oscillation_analysis(
    t: FloatArray,
    raw_signal: FloatArray,
    clean_signal: FloatArray,
    recovered_signal: FloatArray,
    freqs: FloatArray,
    amplitudes: FloatArray,
    cutoff: float = 10.0,
) -> Figure:
    """Plot time-domain signals and their frequency spectrum.

    Creates three panels:
        1. Raw sensor time series.
        2. Single-sided FFT amplitude spectrum.
        3. Zoomed comparison of raw, clean, and filtered signals.
    """
    signals = (raw_signal, clean_signal, recovered_signal)

    if any(signal.shape != t.shape for signal in signals):
        raise ValueError("All time-domain signals must match t.shape.")

    if freqs.shape != amplitudes.shape:
        raise ValueError("Frequency and amplitude arrays must match.")

    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(16, 5),
        dpi=120,
    )

    # 1. Raw time-series.
    axes[0].plot(
        t,
        raw_signal,
        color="gray",
        alpha=0.75,
        label="Raw Signal",
    )

    axes[0].set_title("Raw Sensor Time-Series")
    axes[0].set_xlabel("Time t [s]")
    axes[0].set_ylabel("Displacement x(t) [m]")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(loc="upper right")

    # 2. FFT amplitude spectrum.
    frequency_mask = freqs <= 100.0

    axes[1].plot(
        freqs[frequency_mask],
        amplitudes[frequency_mask],
        color="navy",
        label="FFT Spectrum",
    )

    axes[1].axvline(
        x=cutoff,
        color="crimson",
        linestyle="--",
        linewidth=1.8,
        label=f"Cutoff ({cutoff} Hz)",
    )

    axes[1].set_title("Single-Sided FFT Amplitude Spectrum")
    axes[1].set_xlabel("Frequency f [Hz]")
    axes[1].set_ylabel("Amplitude [m]")
    axes[1].set_xlim(0, 100)
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(loc="upper right")

    # 3. Zoomed time-domain comparison.
    zoom_mask = t <= 2.0

    axes[2].plot(
        t[zoom_mask],
        raw_signal[zoom_mask],
        color="lightgray",
        linestyle=":",
        label="Raw Signal",
    )

    axes[2].plot(
        t[zoom_mask],
        clean_signal[zoom_mask],
        color="black",
        linewidth=2.0,
        label="Exact Clean Signal",
    )

    axes[2].plot(
        t[zoom_mask],
        recovered_signal[zoom_mask],
        color="crimson",
        linestyle="--",
        linewidth=1.8,
        label="Recovered Signal",
    )

    axes[2].set_title("Filtered Signal Comparison")
    axes[2].set_xlabel("Time t [s]")
    axes[2].set_ylabel("Displacement x(t) [m]")
    axes[2].grid(True, linestyle="--", alpha=0.6)
    axes[2].legend(loc="upper right")

    fig.tight_layout()

    return fig
