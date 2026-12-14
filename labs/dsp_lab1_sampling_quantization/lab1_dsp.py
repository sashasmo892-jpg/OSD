#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторна робота №1: Дослідження дискретизації, квантування та аліасингу
Дисципліна: «Обробка сигналів та зображень»
Варіант 19. Виконав: Смолін Олександр Олександрович

Стек: Python 3.10+, NumPy, SciPy (scipy.signal, scipy.fft), Matplotlib

Сигнал:  s(t) = A1*sin(2*pi*f1*t) + A2*cos(2*pi*f2*t + phi)

Що робить скрипт:
  1. Дискретизує сигнал на трьох частотах (fs1 = 4*fmax, fs2 = 2*fmax, fs3 < 2*fmax),
     будує осцилограми та амплітудні спектри, перевіряє частоту аліасингу.
  2. Виконує рівномірне квантування для N = 2, 4, 8, 16 біт, рахує похибку,
     її дисперсію та SNR (практичний і теоретичний).
  3. Додає дизер-шум амплітудою Ad = 0.5*Delta, порівнює спектральну щільність
     похибки до та після дизеризації.
  4. Зберігає рисунки у figures/ та числові масиви у data/output_signals.csv.

Запуск:  python lab1_dsp.py          (рисунки лише зберігаються у файли)
         python lab1_dsp.py --show   (додатково відкрити вікна matplotlib)
"""

import argparse
from math import gcd
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import rfft, rfftfreq

# ----------------------------------------------------------------------------
# БЛОК 1. Параметри варіанта, каталоги та налаштування відображення
# ----------------------------------------------------------------------------

# --- Індивідуальне завдання: варіант 19 ---
A1 = 2.7                 # амплітуда першої гармоніки, В
F1 = 190.0               # частота першої гармоніки, Гц
A2 = 2.3                 # амплітуда другої гармоніки, В
F2 = 880.0               # частота другої гармоніки, Гц
PHI = np.pi / 6.0        # початкова фаза другої гармоніки, рад
FS3 = 1050.0             # частота дискретизації, що викликає аліасинг, Гц
DITHER_FACTOR = 0.5      # амплітуда дизер-шуму Ad = 0.5 * Delta
F_ALIAS_EXPECTED = 170.0 # очікувана хибна частота за таблицею варіантів, Гц

# --- Похідні величини ---
F_MAX = max(F1, F2)      # гранична частота спектра сигналу, Гц
FS1 = 4.0 * F_MAX        # fs > 2*fmax  (строге виконання теореми відліків)
FS2 = 2.0 * F_MAX        # fs = 2*fmax  (критична частота Найквіста)

# --- Параметри моделювання ---
T_WAVE = 0.05            # тривалість осцилограм, с (50 мс)
T_SPEC = 1.0             # тривалість запису для спектрів, с (роздільність 1 Гц)
FS_CONT = 100_000.0      # частота «неперервного» сигналу для графіків, Гц
BIT_DEPTHS = [2, 4, 8, 16]
# Амплітуди дають піковий розмах до A1 + A2 = 5.0 В, тому беремо діапазон +-5 В,
# щоб сигнал не потрапляв у насичення квантувача.
V_MIN, V_MAX = -(A1 + A2), (A1 + A2)
SEED = 19                # зерно ГПВЧ (номер варіанта) для відтворюваності

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
DATA_DIR = BASE_DIR / "data"
FIG_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["grid.color"] = "#cccccc"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.6


# ----------------------------------------------------------------------------
# БЛОК 2. Допоміжні функції: сигнал, спектр, аліасинг
# ----------------------------------------------------------------------------

def s_func(t):
    """Полігармонічний сигнал s(t) для довільного масиву моментів часу, В."""
    return A1 * np.sin(2 * np.pi * F1 * t) + A2 * np.cos(2 * np.pi * F2 * t + PHI)


def time_axis(fs, duration):
    """Моменти дискретизації t_n = n/fs на інтервалі [0, duration)."""
    return np.arange(int(round(fs * duration))) / fs


def amplitude_spectrum(x, fs):
    """
    Односторонній амплітудний спектр (FFT, scipy.fft).
    Нормування 2/N; постійна складова та (для парної довжини) відлік на
    частоті Найквіста не подвоюються, бо в них немає дзеркальної пари.
    """
    n = len(x)
    amp = np.abs(rfft(x)) / n
    amp[1:(-1 if n % 2 == 0 else None)] *= 2.0
    return rfftfreq(n, 1.0 / fs), amp


def find_spectral_peaks(freqs, amp, rel_height=0.05):
    """
    Пошук спектральних піків (scipy.signal.find_peaks).
    В кінець масиву додається нуль, щоб піки на частоті Найквіста не губились.
    """
    padded = np.append(amp, 0.0)
    idx, _ = signal.find_peaks(padded, height=rel_height * amp.max())
    return [(freqs[i], amp[i]) for i in idx]


def alias_frequency(f0, fs):
    """Хибна частота f_alias = |f0 - k*fs|, k = floor(f0/fs + 0.5)."""
    k = np.floor(f0 / fs + 0.5)
    return abs(f0 - k * fs)


# ----------------------------------------------------------------------------
# БЛОК 3. Квантування, SNR, дизеризація
# ----------------------------------------------------------------------------

def uniform_quantize(x, bits, v_min, v_max):
    """
    Рівномірний квантувач із округленням до найближчого рівня.
    Delta = (Vmax - Vmin) / (2^N - 1); рівні: Vmin + k*Delta, k = 0..2^N-1.
    Повертає квантований сигнал, похибку e = xq - x та крок Delta.
    """
    levels = 2 ** bits
    delta = (v_max - v_min) / (levels - 1)
    idx = np.clip(np.round((x - v_min) / delta), 0, levels - 1)  # захист від насичення
    xq = v_min + idx * delta
    return xq, xq - x, delta


def snr_db(x, e):
    """SNR = 10*lg(Ps/Pe), Ps - середня потужність сигналу, Pe - похибки."""
    pe = np.mean(e ** 2)
    return np.inf if pe == 0 else 10.0 * np.log10(np.mean(x ** 2) / pe)


def dithered_quantize(x, bits, v_min, v_max, rng):
    """
    Квантування з простою (неслідкуючою) дизеризацією:
    xq = Q(x + d), d ~ U(-Ad, +Ad), Ad = 0.5*Delta (RPDF-дизер).
    Повертає квантований сигнал та сумарну похибку відносно чистого x.
    """
    delta = (v_max - v_min) / (2 ** bits - 1)
    d = rng.uniform(-DITHER_FACTOR * delta, DITHER_FACTOR * delta, size=len(x))
    xq, _, _ = uniform_quantize(x + d, bits, v_min, v_max)
    return xq, xq - x


def harmonic_power_share(e, fs, f_base):
    """
    Частка потужності похибки, що припадає на гармоніки f_base (НСД частот
    f1 та f2). Запис когерентний (цілі періоди), тому детермінована похибка
    квантування лежить виключно на цих гармоніках; для білого шуму частка
    дорівнює відношенню кількості таких ліній до кількості всіх відліків.
    """
    power = np.abs(rfft(e)) ** 2
    step = int(round(f_base * len(e) / fs))  # крок між гармоніками у відліках FFT
    return power[::step].sum() / power.sum()


# ----------------------------------------------------------------------------
# БЛОК 4. Дослідження дискретизації та аліасингу  -> sampling_aliasing.png
# ----------------------------------------------------------------------------

def study_sampling():
    """Осцилограми та спектри при fs1, fs2, fs3. Повертає результати розрахунку."""
    cases = [
        (FS1, "fs1 = 4·fmax: fs > 2·fmax", "#2ca02c"),
        (FS2, "fs2 = 2·fmax: fs = 2·fmax", "#ff7f0e"),
        (FS3, "fs3 < 2·fmax: аліасинг", "#d62728"),
    ]
    t_c = time_axis(FS_CONT, T_WAVE)
    s_c = s_func(t_c)

    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    report = []
    print("--- ДИСКРЕТИЗАЦІЯ ТА АЛІАСИНГ ---")
    for row, (fs, title, color) in enumerate(cases):
        # осцилограма (50 мс)
        t_s = time_axis(fs, T_WAVE)
        s_s = s_func(t_s)
        ax = axes[row, 0]
        ax.plot(t_c * 1e3, s_c, color="#1f77b4", lw=1.2, label="Неперервний s(t)")
        ax.stem(t_s * 1e3, s_s, linefmt=color, markerfmt="o", basefmt=" ",
                label=f"Відліки, fs = {fs:.0f} Гц")
        if fs < 2 * F_MAX:  # відновлений за відліками сигнал: 880 Гц -> 170 Гц
            f_al = alias_frequency(F2, fs)
            s_rec = A1 * np.sin(2 * np.pi * F1 * t_c) + A2 * np.cos(2 * np.pi * f_al * t_c - PHI)
            ax.plot(t_c * 1e3, s_rec, "--", color="k", lw=1.0,
                    label=f"Відновлений сигнал (гармоніка {f_al:.0f} Гц)")
        ax.set_title(f"Осцилограма. {title}")
        ax.set_xlabel("Час, мс")
        ax.set_ylabel("Амплітуда, В")
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=8)

        # спектр (запис 1 с -> роздільність 1 Гц, ціле число періодів обох гармонік)
        x_l = s_func(time_axis(fs, T_SPEC))
        fr, amp = amplitude_spectrum(x_l, fs)
        peaks = find_spectral_peaks(fr, amp)
        ax = axes[row, 1]
        ax.stem(fr, amp, linefmt=color, markerfmt="o", basefmt=" ")
        for f_p, a_p in peaks:
            # якщо правіше є близький пік, підпис розміщуємо ліворуч від стовпчика
            left = any(0 < f_q - f_p < 40 for f_q, _ in peaks)
            ax.annotate(f"{f_p:.0f} Гц\n{a_p:.2f} В", (f_p, a_p), textcoords="offset points",
                        xytext=(-6 if left else 6, 4), ha="right" if left else "left",
                        fontsize=9)
        ax.axvline(fs / 2, color="gray", ls=":", lw=1.2)
        ax.text(fs / 2, ax.get_ylim()[1] * 0.92, " f_Nyq", fontsize=8, color="gray",
                ha="right")
        ax.set_xlim(0, fs / 2 * 1.02)
        ax.set_ylim(0, max(A1, A2) * 1.3)
        ax.set_title(f"Амплітудний спектр. {title}")
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("Амплітуда, В")
        ax.grid(True)

        line = (f"fs = {fs:6.0f} Гц | f_Nyq = {fs / 2:6.1f} Гц | піки: "
                + ", ".join(f"{f_p:.0f} Гц ({a_p:.3f} В)" for f_p, a_p in peaks))
        print(line)
        report.append((fs, peaks))

    fig.suptitle(f"Варіант 19: дискретизація сигналу та аліасинг "
                 f"(f1 = {F1:.0f} Гц, f2 = {F2:.0f} Гц)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG_DIR / "sampling_aliasing.png", dpi=200)

    # Перевірка: аналітична хибна частота = піку спектра при fs3
    f_al = alias_frequency(F2, FS3)
    found = [f_p for f_p, _ in report[2][1]]
    print(f"Аналітично: f_alias = |{F2:.0f} - {FS3:.0f}| = {f_al:.0f} Гц "
          f"(за таблицею варіантів: {F_ALIAS_EXPECTED:.0f} Гц)")
    print(f"Піки у спектрі при fs3: {[round(float(f)) for f in found]} Гц -> "
          f"{'співпадає' if any(abs(f - f_al) < 1 for f in found) else 'НЕ співпадає'}")
    assert abs(f_al - F_ALIAS_EXPECTED) < 1e-9
    return fig


# ----------------------------------------------------------------------------
# БЛОК 5. Квантування, похибки, SNR та дизеризація
#         -> quantization_error.png, dither_spectrum.png, output_signals.csv
# ----------------------------------------------------------------------------

def study_quantization():
    """Квантування N = 2, 4, 8, 16 біт без дизеру та з дизером. Повертає фігури."""
    rng = np.random.default_rng(SEED)
    n_wave = int(round(FS1 * T_WAVE))          # відліків на осцилограмі (50 мс)
    t = time_axis(FS1, T_SPEC)                 # 1 с при fs1 = 3520 Гц -> 3520 відліків
    x = s_func(t)
    t_c = time_axis(FS_CONT, T_WAVE)
    f_base = float(gcd(int(F1), int(F2)))      # основна частота запису, 10 Гц

    results = {}
    columns = {"t_s": t, "s_V": x}
    print("\n--- РЕЗУЛЬТАТИ КВАНТУВАННЯ ЗА РІВНЕМ ---")
    print(f"Діапазон АЦП: [{V_MIN:+.1f}; {V_MAX:+.1f}] В, fs = {FS1:.0f} Гц, "
          f"M = {len(x)} відліків, Ps = {np.mean(x ** 2):.4f} В^2, "
          f"max|s| = {np.max(np.abs(x)):.4f} В")
    for bits in BIT_DEPTHS:
        xq, e, delta = uniform_quantize(x, bits, V_MIN, V_MAX)
        xqd, ed = dithered_quantize(x, bits, V_MIN, V_MAX, rng)
        ps = np.mean(x ** 2)
        results[bits] = dict(
            xq=xq, e=e, xqd=xqd, ed=ed, delta=delta,
            var=np.mean(e ** 2), var_d=np.mean(ed ** 2),
            var_theor=delta ** 2 / 12.0,
            snr=snr_db(x, e), snr_d=snr_db(x, ed),
            snr_theor_fs=6.02 * bits + 1.76,                       # повномасштабна синусоїда
            snr_theor_sig=10 * np.log10(ps / (delta ** 2 / 12.0)),  # для цього сигналу
            share=harmonic_power_share(e, FS1, f_base),
            share_d=harmonic_power_share(ed, FS1, f_base),
        )
        r = results[bits]
        print(f"N = {bits:2d} | рівнів {2 ** bits:5d} | Delta = {delta:.6f} В | "
              f"sigma_e^2 = {r['var']:.3e} В^2 (Delta^2/12 = {r['var_theor']:.3e}) | "
              f"SNR = {r['snr']:6.2f} дБ | 6.02N+1.76 = {r['snr_theor_fs']:6.2f} дБ | "
              f"SNR_теор(сигнал) = {r['snr_theor_sig']:6.2f} дБ")
        columns[f"q{bits}_V"] = xq
        columns[f"e{bits}_V"] = e
        columns[f"qd{bits}_V"] = xqd
        columns[f"ed{bits}_V"] = ed

    print("\n--- ДИЗЕРИЗАЦІЯ (Ad = 0.5*Delta, d ~ U(-Ad, +Ad)) ---")
    for bits in BIT_DEPTHS:
        r = results[bits]
        print(f"N = {bits:2d} | sigma_e^2 (дизер) = {r['var_d']:.3e} В^2 "
              f"(Delta^2/6 = {r['delta'] ** 2 / 6:.3e}) | "
              f"SNR = {r['snr_d']:6.2f} дБ | частка потужності похибки в гармоніках "
              f"{f_base:.0f} Гц: без дизеру {100 * r['share']:6.2f} %, "
              f"з дизером {100 * r['share_d']:6.2f} %")

    # ---------------- Рисунок 2: квантований сигнал та похибка ----------------
    fig2, axes = plt.subplots(len(BIT_DEPTHS), 2, figsize=(15, 13))
    colors = {2: "#d62728", 4: "#ff7f0e", 8: "#2ca02c", 16: "#9467bd"}
    for row, bits in enumerate(BIT_DEPTHS):
        r = results[bits]
        ts = t[:n_wave] * 1e3
        ax = axes[row, 0]
        ax.plot(t_c * 1e3, s_func(t_c), color="#aec7e8", lw=1.0, label="Неперервний s(t)")
        ax.plot(ts, x[:n_wave], "o", color="#1f77b4", ms=3, label="Відліки x[n]")
        ax.step(ts, r["xq"][:n_wave], where="mid", color=colors[bits], lw=1.4,
                label=f"Квантований x_q[n], N = {bits}")
        ax.set_title(f"Квантування N = {bits} біт ({2 ** bits} рівнів, Delta = {r['delta']:.4g} В)")
        ax.set_xlabel("Час, мс")
        ax.set_ylabel("Амплітуда, В")
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=8)

        ax = axes[row, 1]
        ax.plot(ts, r["e"][:n_wave], color=colors[bits], lw=1.2)
        for sgn in (+1, -1):
            ax.axhline(sgn * r["delta"] / 2, color="k", ls="--", lw=0.9)
        ax.set_title(f"Похибка e[n] = x_q[n] − x[n], N = {bits}: "
                     f"σe² = {r['var']:.3e} В², SNR = {r['snr']:.2f} дБ")
        ax.set_xlabel("Час, мс")
        ax.set_ylabel("Похибка, В")
        ax.grid(True)
        ax.text(0.99, 0.04, "±Delta/2", transform=ax.transAxes, ha="right", fontsize=8)
    fig2.suptitle("Варіант 19: квантування за рівнем та похибки квантування", fontsize=14)
    fig2.tight_layout(rect=(0, 0, 1, 0.97))
    fig2.savefig(FIG_DIR / "quantization_error.png", dpi=200)

    # ---------------- Рисунок 3: спектральна щільність похибки ----------------
    fig3, axes = plt.subplots(len(BIT_DEPTHS), 2, figsize=(15, 13))
    for row, bits in enumerate(BIT_DEPTHS):
        r = results[bits]
        # spectral density of error: scipy.signal.periodogram, прямокутне вікно
        # (запис когерентний - цілі періоди, тож витоку спектра немає)
        f_p, p_nd = signal.periodogram(r["e"], fs=FS1, window="boxcar", detrend=False)
        _, p_d = signal.periodogram(r["ed"], fs=FS1, window="boxcar", detrend=False)
        floor_nd = r["delta"] ** 2 / 12.0 / (FS1 / 2)  # рівень білого шуму Delta^2/12
        floor_d = r["delta"] ** 2 / 6.0 / (FS1 / 2)    # квантування + дизер: Delta^2/6
        lo = 10 * np.log10(floor_nd) - 45
        hi = 10 * np.log10(max(p_nd.max(), p_d.max())) + 5
        for col, (p, floor, ttl, c, lbl) in enumerate([
            (p_nd, floor_nd, "без дизеризації", "#d62728", "Delta²/12"),
            (p_d, floor_d, "з дизеризацією (Ad = 0.5·Delta)", "#2ca02c", "Delta²/6"),
        ]):
            ax = axes[row, col]
            ax.plot(f_p, np.maximum(10 * np.log10(p + 1e-30), lo), color=c, lw=0.6)
            ax.axhline(10 * np.log10(floor), color="k", ls="--", lw=1.0,
                       label=f"білий шум {lbl}")
            ax.set_ylim(lo, hi)
            ax.set_xlim(0, FS1 / 2)
            sh = r["share"] if col == 0 else r["share_d"]
            ax.set_title(f"N = {bits}, {ttl}\nчастка потужності в гармоніках "
                         f"{f_base:.0f} Гц: {100 * sh:.1f} %", fontsize=10)
            ax.set_xlabel("Частота, Гц")
            ax.set_ylabel("СЩП похибки, дБ(В²/Гц)")
            ax.grid(True)
            ax.legend(loc="upper right", fontsize=8)
    fig3.suptitle("Варіант 19: спектральна щільність похибки квантування "
                  "до та після дизеризації", fontsize=14)
    fig3.tight_layout(rect=(0, 0, 1, 0.97))
    fig3.savefig(FIG_DIR / "dither_spectrum.png", dpi=200)

    # ---------------- CSV з числовими масивами ----------------
    names = list(columns)
    data = np.column_stack([columns[k] for k in names])
    np.savetxt(DATA_DIR / "output_signals.csv", data, delimiter=",",
               header=",".join(names), comments="", fmt="%.9f")
    print(f"\nCSV збережено: data/output_signals.csv ({data.shape[0]} рядків, "
          f"{data.shape[1]} стовпців)")

    # ---------------- Зведена таблиця ----------------
    print("\n--- ЗВЕДЕНА ТАБЛИЦЯ ---")
    print(f"{'N':>3} {'Delta, В':>12} {'sigma_e^2, В^2':>15} {'Delta^2/12':>12} "
          f"{'SNR, дБ':>9} {'6.02N+1.76':>11} {'SNR теор(s)':>12} "
          f"{'sigma^2 дізер':>14} {'SNR дізер':>10}")
    for bits in BIT_DEPTHS:
        r = results[bits]
        print(f"{bits:>3} {r['delta']:>12.6f} {r['var']:>15.4e} {r['var_theor']:>12.4e} "
              f"{r['snr']:>9.2f} {r['snr_theor_fs']:>11.2f} {r['snr_theor_sig']:>12.2f} "
              f"{r['var_d']:>14.4e} {r['snr_d']:>10.2f}")
    return fig2, fig3


# ----------------------------------------------------------------------------
# БЛОК 6. Точка входу
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ЛР1: дискретизація, квантування, аліасинг (варіант 19)")
    parser.add_argument("--show", action="store_true", help="показати вікна з графіками")
    args = parser.parse_args()

    print(f"Варіант 19: A1 = {A1} В, f1 = {F1:.0f} Гц, A2 = {A2} В, f2 = {F2:.0f} Гц, "
          f"phi = pi/6, fs3 = {FS3:.0f} Гц")
    print(f"f_max = {F_MAX:.0f} Гц, fs1 = {FS1:.0f} Гц, fs2 = {FS2:.0f} Гц, fs3 = {FS3:.0f} Гц\n")
    study_sampling()
    study_quantization()
    print("\nМоделювання завершено успішно. Графіки збережено в папку 'figures/'.")
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
