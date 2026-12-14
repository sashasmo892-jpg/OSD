# -*- coding: utf-8 -*-
"""
Модуль 2. Синтез цифрових фільтрів нижніх частот та аналіз стійкості.

КІХ-фільтр синтезується методом вагових вікон, НІХ-фільтр Баттерворта —
білінійним перетворенням із попереднім викривленням частотної шкали.
Модуль повертає коефіцієнти H(z), нулі й полюси, оцінки стійкості та
характеристики АЧХ, ФЧХ і групової затримки.
"""
import numpy as np
from scipy import signal


def prewarp(fc, fs):
    """Аналогова частота зрізу після попереднього викривлення Ω_c = 2·fs·tg(π·fc/fs), рад/с."""
    return 2.0 * fs * np.tan(np.pi * fc / fs)


def design_fir_lowpass(fc, fs, numtaps, window="hamming"):
    """КІХ ФНЧ методом вікон: h[n] = h_id[n]·w[n], лінійна ФЧХ, затримка (M−1)/2 відліків."""
    b = signal.firwin(numtaps, fc, window=window, fs=fs)
    return b, np.array([1.0])


def design_iir_butter(fc, fs, order):
    """НІХ ФНЧ Баттерворта: коефіцієнти b, a та нулі, полюси, підсилення (zpk)."""
    b, a = signal.butter(order, fc, btype="low", fs=fs)
    z, p, k = signal.butter(order, fc, btype="low", fs=fs, output="zpk")
    sos = signal.butter(order, fc, btype="low", fs=fs, output="sos")
    return b, a, z, p, k, sos


def analog_butter_poles(order, omega_c):
    """Полюси аналогового прототипу Баттерворта s_k = Ω_c·exp(jπ(2k+order−1)/(2·order))."""
    k = np.arange(1, order + 1)
    return omega_c * np.exp(1j * np.pi * (2 * k + order - 1) / (2 * order))


def stability_report(a):
    """Модулі полюсів, максимальний модуль і висновок про BIBO-стійкість (|p| < 1)."""
    poles = np.roots(a)
    mag = np.abs(poles)
    return dict(poles=poles, mag=mag, max_mag=float(np.max(mag)) if mag.size else 0.0,
                stable=bool(np.all(mag < 1.0)) if mag.size else True)


def frequency_response(b, a, fs, n=2048):
    """АЧХ (дБ), ФЧХ (рад) і групова затримка (відліки) на сітці 0…fs/2."""
    w, h = signal.freqz(b, a, worN=n, fs=fs)
    _, gd = signal.group_delay((b, a), w=n, fs=fs)
    return w, 20 * np.log10(np.maximum(np.abs(h), 1e-12)), np.unwrap(np.angle(h)), gd


def apply_fir_compensated(b, x):
    """Фільтрація КІХ із компенсацією лінійної затримки (M−1)/2 відліків."""
    shift = (b.size - 1) // 2
    y = signal.lfilter(b, [1.0], np.concatenate([x, np.zeros(shift)]))
    return y[shift:]


def apply_iir_zero_phase(sos, x):
    """НІХ-фільтрація «вперед-назад» (нульова фазова похибка) для коректної оцінки SNR."""
    return signal.sosfiltfilt(sos, x)


def attenuation_at(b, a, fs, freqs):
    """Коефіцієнт передачі (дБ) на заданих частотах."""
    _, h = signal.freqz(b, a, worN=np.asarray(freqs, dtype=float), fs=fs)
    return 20 * np.log10(np.maximum(np.abs(h), 1e-12))
