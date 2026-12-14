# -*- coding: utf-8 -*-
"""
Модуль 1. Дискретизація, низькорозрядне квантування та дизеризація аудіосигналу.

Містить генератор тестового полігармонічного сигналу, рівномірний квантувач,
чотири методи формування похибки квантування (без дизеру, RPDF, TPDF та
дизер із формуванням шуму першого порядку), амплітудний спектр із віконним
зважуванням і метрики якості (SNR, SINAD у смузі, SFDR).
"""
import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# Сигнал і квантування
# ---------------------------------------------------------------------------

def time_axis(n, fs):
    """Вектор моментів часу t[n] = n/fs, с."""
    return np.arange(n) / fs


def test_signal(cfg, rng, with_noise=True):
    """Полігармонічний сигнал s(t) = A1 sin(2π f1 t) + A2 sin(2π f2 t) + v(t)."""
    t = time_axis(cfg.N_FFT, cfg.FS)
    s = cfg.A1 * np.sin(2 * np.pi * cfg.F1 * t) + cfg.A2 * np.sin(2 * np.pi * cfg.F2 * t)
    if with_noise:
        s = s + rng.normal(0.0, cfg.SIGMA_ANALOG, s.size)
    return t, s


def step_size(bits, v_fs):
    """Крок рівномірного квантування Δ = 2·V_fs / 2^N."""
    return 2.0 * v_fs / 2 ** bits


def quantize(x, bits, v_fs):
    """Рівномірний квантувач із нульовим рівнем (mid-tread) і насиченням на межах."""
    d = step_size(bits, v_fs)
    q = d * np.round(x / d)
    return np.clip(q, -v_fs, v_fs - d)


def dither_signal(kind, n, delta, rng):
    """Адитивний дизер: RPDF (рівномірний ±Δ/2) або TPDF (трикутний ±Δ)."""
    if kind == "rpdf":
        return rng.uniform(-delta / 2, delta / 2, n)
    if kind == "tpdf":
        return rng.uniform(-delta / 2, delta / 2, n) + rng.uniform(-delta / 2, delta / 2, n)
    return np.zeros(n)


def quantize_with_dither(x, bits, v_fs, kind, rng):
    """
    Квантування за вибраним методом:
      none   — без дизеру;
      rpdf   — додавання рівномірного шуму ±Δ/2 перед квантувачем;
      tpdf   — додавання трикутного шуму ±Δ перед квантувачем;
      shaped — RPDF-дизер і зворотний зв'язок за похибкою першого порядку,
               що дає передавальну функцію шуму 1 − z^{-1} (високочастотний).
    """
    d = step_size(bits, v_fs)
    if kind in ("none", "rpdf", "tpdf"):
        return quantize(x + dither_signal(kind, x.size, d, rng), bits, v_fs)
    y = np.empty_like(x)
    err = 0.0
    lo, hi = -v_fs, v_fs - d
    dith = dither_signal("rpdf", x.size, d, rng)
    for i in range(x.size):
        v = x[i] - err + dith[i]
        qv = d * round(v / d)
        y[i] = min(max(qv, lo), hi)
        err = y[i] - (x[i] - err)
    return y


# ---------------------------------------------------------------------------
# Спектр і метрики
# ---------------------------------------------------------------------------

def window_by_name(name, n):
    """Вагове вікно довжиною n: rect, hann, hamming, blackman."""
    if name == "rect":
        return np.ones(n)
    return signal.get_window(name, n, fftbins=False)


def amplitude_spectrum(x, fs, win="rect"):
    """Односторонній амплітудний спектр A[m] = 2|X_w[m]|/Σw[n] (В) і сітка частот."""
    w = window_by_name(win, x.size)
    X = np.fft.rfft(x * w)
    a = 2.0 * np.abs(X) / np.sum(w)
    a[0] /= 2.0
    f = np.fft.rfftfreq(x.size, 1.0 / fs)
    return f, a


def to_db(a, ref=1.0, floor=1e-12):
    """Амплітуда у децибелах відносно ref."""
    return 20 * np.log10(np.maximum(a, floor) / ref)


def snr_db(clean, test, skip=0):
    """Відношення сигнал/похибка SNR = 10·lg(Σs² / Σ(y−s)²), дБ."""
    s = clean[skip: clean.size - skip]
    y = test[skip: test.size - skip]
    return 10 * np.log10(np.sum(s ** 2) / np.sum((y - s) ** 2))


def band_snr_db(clean, test, fs, band_hz):
    """SNR лише в інформаційній смузі 0…band_hz (через спектр у частотній області)."""
    e = test - clean
    freqs = np.fft.rfftfreq(clean.size, 1.0 / fs)
    sel = freqs <= band_hz
    ps = np.sum(np.abs(np.fft.rfft(clean))[sel] ** 2)
    pe = np.sum(np.abs(np.fft.rfft(e))[sel] ** 2)
    return 10 * np.log10(ps / pe)


def sfdr_db(x, fs, f_sig, win="blackman", guard=6):
    """
    Динамічний діапазон без паразитних складових SFDR: різниця рівня основної
    гармоніки f_sig та найбільшого піка поза її околом (±guard бінів) і поза
    околом другої складової, яку задано списком f_sig.
    """
    f, a = amplitude_spectrum(x, fs, win)
    df = f[1] - f[0]
    mask = np.ones_like(a, dtype=bool)
    mask[0:3] = False
    for fs_ in np.atleast_1d(f_sig):
        k = int(round(fs_ / df))
        mask[max(k - guard, 0): k + guard + 1] = False
    peak = np.max(a[int(round(np.atleast_1d(f_sig)[0] / df)) - 2: int(round(np.atleast_1d(f_sig)[0] / df)) + 3])
    spur = np.max(a[mask])
    return 20 * np.log10(peak / spur)


def tone_amplitude(x, fs, f0, win="rect"):
    """Амплітуда гармоніки на частоті f0 (максимум спектра в околі ±2 біна), В."""
    f, a = amplitude_spectrum(x, fs, win)
    k = int(round(f0 / (f[1] - f[0])))
    return float(np.max(a[k - 2: k + 3]))


def thd_like(x, fs, f_base, n_harm=6, win="blackman"):
    """Сумарний рівень гармонік основної частоти (2…n_harm), дБ відносно основної."""
    f, a = amplitude_spectrum(x, fs, win)
    df = f[1] - f[0]
    k1 = int(round(f_base / df))
    p1 = np.max(a[k1 - 2: k1 + 3])
    ph = 0.0
    for h in range(2, n_harm + 1):
        kh = int(round(h * f_base / df))
        if kh + 3 >= a.size:
            break
        ph += np.max(a[kh - 2: kh + 3]) ** 2
    return 10 * np.log10(ph / p1 ** 2)


# ---------------------------------------------------------------------------
# Експерименти розділу 1
# ---------------------------------------------------------------------------

def alias_frequency(f0, fs):
    """Частота аліасу f_alias = |f0 − k·fs|, k = round(f0/fs)."""
    return abs(f0 - fs * np.round(f0 / fs))


def study_aliasing(cfg):
    """Дискретизація тону 5 кГц із fs = 8 кГц: тон потрапляє на частоту 3 кГц."""
    fa = cfg.FS_ALIAS
    fine = 200000.0
    n_fine = int(0.004 * fine)
    t_fine = np.arange(n_fine) / fine
    x_fine = np.sin(2 * np.pi * cfg.F_ALIAS_TONE * t_fine)
    n = 8192
    t = time_axis(n, fa)
    x = np.sin(2 * np.pi * cfg.F_ALIAS_TONE * t)
    f, a = amplitude_spectrum(x, fa, "hann")
    f_peak = f[int(np.argmax(a))]
    n4 = int(0.004 * fa)
    return dict(t_fine=t_fine, x_fine=x_fine, t=t[:n4], x=x[:n4], fs=fa,
                f=f, a=a, f_peak=float(f_peak), f_alias=float(alias_frequency(cfg.F_ALIAS_TONE, fa)))


def study_quantization(cfg, rng):
    """Низькорозрядне квантування без дизеру: форма сигналу, похибка, SNR та гармоніки."""
    t, s = test_signal(cfg, rng, with_noise=False)
    out = {}
    for b in cfg.BITS_SWEEP:
        q = quantize(s, b, cfg.V_FS)
        e = q - s
        d = step_size(b, cfg.V_FS)
        ps = (cfg.A1 ** 2 + cfg.A2 ** 2) / 2.0
        out[b] = dict(q=q, e=e, delta=d, snr=snr_db(s, q), snr_theory=6.02 * b + 1.76,
                      snr_theory_sig=10 * np.log10(ps / (d ** 2 / 12)),
                      var_e=float(np.var(e)), var_theory=d ** 2 / 12,
                      thd=thd_like(q, cfg.FS, cfg.F1))
    return t, s, out


def study_dither_methods(cfg, bits):
    """
    Порівняння методів дизеризації при заданій розрядності.
    Метрики усереднюються за N_TRIALS реалізаціями дизеру; перша реалізація
    зберігається для побудови спектрів.
    """
    rng_sig = np.random.default_rng(cfg.SEED)
    t, s = test_signal(cfg, rng_sig, with_noise=True)
    res = {}
    for kind in cfg.DITHER_METHODS:
        snr_all, snr_band, sfdr, thd = [], [], [], []
        first = None
        for k in range(cfg.N_TRIALS if kind != "none" else 1):
            rng = np.random.default_rng(cfg.SEED * 1000 + k)
            q = quantize_with_dither(s, bits, cfg.V_FS, kind, rng)
            if first is None:
                first = q
            snr_all.append(snr_db(s, q))
            snr_band.append(band_snr_db(s, q, cfg.FS, cfg.BAND_HZ))
            sfdr.append(sfdr_db(q, cfg.FS, [cfg.F1, cfg.F2]))
            thd.append(thd_like(q, cfg.FS, cfg.F1))
        res[kind] = dict(q=first, snr=float(np.mean(snr_all)), snr_band=float(np.mean(snr_band)),
                         sfdr=float(np.mean(sfdr)), thd=float(np.mean(thd)))
    return t, s, res


def study_dither_vs_bits(cfg):
    """Залежності SNR у смузі та SFDR від розрядності для всіх методів дизеру."""
    out = {k: {"snr": [], "snr_band": [], "sfdr": []} for k in cfg.DITHER_METHODS}
    for b in cfg.BITS_SWEEP:
        _, _, res = study_dither_methods(cfg, b)
        for k in cfg.DITHER_METHODS:
            out[k]["snr"].append(res[k]["snr"])
            out[k]["snr_band"].append(res[k]["snr_band"])
            out[k]["sfdr"].append(res[k]["sfdr"])
    return out


def skirt_level_db(f, a, k_peak, offset):
    """Рівень спектра на відстані offset бінів від піка (середнє по обидва боки), дБ відносно піка."""
    peak = np.max(a[k_peak - 1: k_peak + 2])
    lo = np.max(a[k_peak - offset - 1: k_peak - offset + 2])
    hi = np.max(a[k_peak + offset - 1: k_peak + offset + 2])
    return float(20 * np.log10(0.5 * (lo + hi) / peak))


def study_windows(cfg, bits):
    """
    Вплив вікна на спектр чотирирозрядного сигналу: точність амплітуди,
    SFDR та (для чистого тону без квантування) рівень «спідниці» поблизу піка.
    """
    rng = np.random.default_rng(cfg.SEED)
    t, s = test_signal(cfg, rng, with_noise=True)
    q = quantize(s, bits, cfg.V_FS)
    clean = cfg.A1 * np.sin(2 * np.pi * cfg.F1 * t)
    out = {}
    for w in ("rect", "hann", "hamming", "blackman"):
        f, a = amplitude_spectrum(q, cfg.FS, w)
        k1 = int(round(cfg.F1 / (f[1] - f[0])))
        k2 = int(round(cfg.F2 / (f[1] - f[0])))
        fc_, ac_ = amplitude_spectrum(clean, cfg.FS, w)
        out[w] = dict(f=f, a=a, a1=float(np.max(a[k1 - 3: k1 + 4])), a2=float(np.max(a[k2 - 3: k2 + 4])),
                      sfdr=float(sfdr_db(q, cfg.FS, [cfg.F1, cfg.F2], win=w)),
                      skirt5=skirt_level_db(fc_, ac_, k1, 5), skirt20=skirt_level_db(fc_, ac_, k1, 20),
                      skirt100=skirt_level_db(fc_, ac_, k1, 100), clean_f=fc_, clean_a=ac_,
                      enbw=float(cfg.N_FFT * np.sum(window_by_name(w, cfg.N_FFT) ** 2) /
                                 np.sum(window_by_name(w, cfg.N_FFT)) ** 2))
    return out


def study_sublsb(cfg):
    """
    Субкванковий тон (амплітуда 0.35Δ): без дизеру квантувач повертає нуль,
    а з дизером тон залишається в спектрі.
    """
    bits = cfg.BITS_MAIN
    d = step_size(bits, cfg.V_FS)
    amp = cfg.A_SUBLSB_REL * d
    t = time_axis(cfg.N_FFT, cfg.FS)
    s = amp * np.sin(2 * np.pi * cfg.F_SUBLSB * t)
    res = {"amp_in": amp, "delta": d, "s": s, "t": t}
    for kind in ("none", "rpdf", "tpdf"):
        rng = np.random.default_rng(cfg.SEED + 5)
        q = quantize_with_dither(s, bits, cfg.V_FS, kind, rng)
        f, a = amplitude_spectrum(q, cfg.FS, "rect")
        res[kind] = dict(q=q, f=f, a=a, amp=tone_amplitude(q, cfg.FS, cfg.F_SUBLSB),
                         nonzero=int(np.count_nonzero(q)))
    return res
