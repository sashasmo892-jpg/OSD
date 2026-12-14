#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторна робота №3: Спектральний аналіз сигналів за допомогою ДПФ/ШПФ
та застосування віконних функцій
Дисципліна: «Обробка сигналів та зображень»
Варіант 19. Виконав: Смолін Олександр Олександрович

Стек: Python 3.10+, NumPy (numpy.fft), SciPy (scipy.signal.windows), Matplotlib

Що робить скрипт:
  1. Реалізує матричне ДПФ та рекурсивний ШПФ Кулі-Тьюкі (основа 2, DIT),
     звіряє їх з np.fft.fft і вимірює час виконання для N = 64, 256, 1024, 4096.
  2. Обчислює односторонні амплітудний та фазовий спектри сигналу варіанта,
     перевіряє зворотне перетворення, рівність Парсеваля і теоретичну фазу.
  3. Досліджує розтікання спектра: кратна та некратна кількість періодів,
     залежність витоку від довжини вікна спостереження N.
  4. Порівнює прямокутне вікно та вікна Ханна, Хеммінга, Блекмана при
     виявленні слабкої гармоніки f2 поруч із потужною f1.
  5. Зберігає рисунки у каталог figures/.

Запуск:  python lab3_dft_fft_windows.py          (рисунки лише зберігаються)
         python lab3_dft_fft_windows.py --show   (додатково показати вікна)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import windows

# ----------------------------------------------------------------------------
# БЛОК 1. Параметри варіанта, каталоги та налаштування відображення
# ----------------------------------------------------------------------------

# --- Індивідуальне завдання: варіант 19 ---
FS = 1500.0          # частота дискретизації f_s, Гц
A1, F1, PHI1 = 1.7, 220.0, 0.0       # потужна гармоніка: A1 [В], f1 [Гц], phi1 [рад]
A2, F2, PHI2 = 0.12, 247.0, 0.0      # слабка гармоніка:  A2 [В], f2 [Гц], phi2 [рад]
SIGMA = 0.05         # СКВ адитивного гаусового шуму sigma_noise, В
N_BASE = 256         # базове N (розмір вікна аналізу)

# --- Параметри досліджень ---
SIZES = [64, 256, 1024, 4096]   # розмірності для бенчмарку ДПФ/ШПФ
N_INT = 300                     # довжина вікна з цілою кількістю періодів f1 (44 періоди)
N_SWEEP = range(128, 513)       # діапазон N для залежності витоку від довжини вікна
N_TABLE = [128, 150, 200, 225, 256, 300, 375, 512]   # рядки таблиці витоку
PHASE_THR = 0.03                # поріг амплітуди (В), нижче якого фаза не відображається
LEVEL_TOL_DB = 3.0              # допустима похибка рівня f2 для «виявлено», дБ
SEED = 19                       # зерно ГПВЧ (номер варіанта)

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["axes.edgecolor"] = "#222222"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["grid.color"] = "#d9d9d9"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.7


def to_db(value, floor=1e-12):
    """Амплітуда (В) -> рівень у дБВ з нижньою межею, щоб не брати log(0)."""
    return 20.0 * np.log10(np.maximum(value, floor))


# ----------------------------------------------------------------------------
# БЛОК 2. Алгоритми: матричне ДПФ, ШПФ Кулі-Тьюкі, вимірювання часу
# ----------------------------------------------------------------------------

def manual_dft(x):
    """Пряме ДПФ матричним множенням X = W_N x, W_N[m, n] = exp(-j*2*pi*m*n/N)."""
    n_len = len(x)
    n = np.arange(n_len)
    m = n.reshape((n_len, 1))
    w_matrix = np.exp(-2j * np.pi * m * n / n_len)   # матриця поворотних множників
    return w_matrix @ x


def fft_radix2_dit(x):
    """Рекурсивний ШПФ Кулі-Тьюкі з проріджуванням за часом (N = 2^k).

    X[m]       = E[m] + W_N^m * O[m]
    X[m + N/2] = E[m] - W_N^m * O[m]      (операція «метелик»)
    де E, O - ДПФ парних та непарних відліків довжиною N/2.
    """
    x = np.asarray(x, dtype=complex)
    n_len = len(x)
    if n_len & (n_len - 1):
        raise ValueError("Довжина має бути степенем двійки")
    if n_len == 1:
        return x
    even = fft_radix2_dit(x[0::2])
    odd = fft_radix2_dit(x[1::2])
    twiddle = np.exp(-2j * np.pi * np.arange(n_len // 2) / n_len) * odd
    return np.concatenate([even + twiddle, even - twiddle])


def best_time_us(func, repeats):
    """Найкращий (мінімальний) час виконання func() у мікросекундах."""
    func()                                  # прогрів: кеші, виділення пам'яті
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        func()
        best = min(best, time.perf_counter() - t0)
    return best * 1e6


def study_complexity():
    """Бенчмарк матричного ДПФ та np.fft.fft, перевірка власного ШПФ."""
    rng = np.random.default_rng(SEED)
    rows = []
    for n_len in SIZES:
        vec = rng.standard_normal(n_len) + 1j * rng.standard_normal(n_len)
        reps_dft = 5 if n_len <= 1024 else 3
        t_dft = best_time_us(lambda: manual_dft(vec), reps_dft)
        t_fft = best_time_us(lambda: np.fft.fft(vec), 300)
        err = float(np.max(np.abs(manual_dft(vec) - np.fft.fft(vec))))
        log2n = int(np.log2(n_len))
        rows.append(dict(N=n_len, t_dft=t_dft, t_fft=t_fft, err=err,
                         mul_dft=n_len ** 2, mul_fft=n_len // 2 * log2n))

    print("=" * 96)
    print("ПОРІВНЯННЯ МАТРИЧНОГО ДПФ ТА БІБЛІОТЕЧНОГО ШПФ (np.fft.fft)")
    print("=" * 96)
    print(f"{'N':>6} | {'Час ДПФ, мкс':>14} | {'Час ШПФ, мкс':>14} | {'Прискорення':>12} | {'Макс. похибка':>14}")
    print("-" * 96)
    for r in rows:
        print(f"{r['N']:6d} | {r['t_dft']:14.1f} | {r['t_fft']:14.1f} | "
              f"{r['t_dft'] / r['t_fft']:11.1f}x | {r['err']:14.2e}")
    print("-" * 96)
    print("Теоретична кількість комплексних множень: ДПФ - N^2, ШПФ - (N/2)*log2(N)")
    print(f"{'N':>6} | {'ДПФ, N^2':>12} | {'ШПФ, (N/2)log2N':>16} | {'Відношення':>11}")
    for r in rows:
        print(f"{r['N']:6d} | {r['mul_dft']:12d} | {r['mul_fft']:16d} | "
              f"{r['mul_dft'] / r['mul_fft']:10.1f}x")
    slope_dft = np.log(rows[-1]['t_dft'] / rows[1]['t_dft']) / np.log(SIZES[-1] / SIZES[1])
    slope_fft = np.log(rows[-1]['t_fft'] / rows[1]['t_fft']) / np.log(SIZES[-1] / SIZES[1])
    print(f"Показник степеня t ~ N^p за даними N = {SIZES[1]}..{SIZES[-1]}: "
          f"ДПФ p = {slope_dft:.2f}, ШПФ p = {slope_fft:.2f}")

    # Власна реалізація ШПФ Кулі-Тьюкі для N = 256 (степінь двійки)
    probe = np.random.default_rng(SEED).standard_normal(N_BASE)
    err_radix = float(np.max(np.abs(fft_radix2_dit(probe) - np.fft.fft(probe))))
    print(f"Власний ШПФ (рекурсія, N = {N_BASE}): макс. відхилення від np.fft.fft = {err_radix:.2e}, "
          f"метеликів (N/2)log2N = {N_BASE // 2 * int(np.log2(N_BASE))}")
    print("=" * 96 + "\n")

    # Рисунок: час виконання у подвійному логарифмічному масштабі
    n_arr = np.array([r['N'] for r in rows], dtype=float)
    t_dft = np.array([r['t_dft'] for r in rows])
    t_fft = np.array([r['t_fft'] for r in rows])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(n_arr, t_dft, "ro-", lw=2, label="Матричне ДПФ")
    ax.plot(n_arr, t_fft, "bs-", lw=2, label="ШПФ (np.fft.fft)")
    ax.plot(n_arr, t_dft[0] * (n_arr / n_arr[0]) ** 2, "r:", lw=1.2, label=r"орієнтир $\propto N^2$")
    ax.plot(n_arr, t_fft[0] * (n_arr * np.log2(n_arr)) / (n_arr[0] * np.log2(n_arr[0])),
            "b:", lw=1.2, label=r"орієнтир $\propto N\log_2 N$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(n_arr)
    ax.set_xticklabels([str(int(v)) for v in n_arr])
    ax.set_title("Порівняння часу виконання матричного ДПФ та ШПФ")
    ax.set_xlabel("Розмірність вибірки $N$, відліків")
    ax.set_ylabel("Час виконання, мкс")
    ax.grid(True, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dft_vs_fft_benchmark.png", dpi=200)
    return rows


# ----------------------------------------------------------------------------
# БЛОК 3. Синтез сигналу, амплітудний та фазовий спектри
# ----------------------------------------------------------------------------

def synthesize(n_len, noisy=False):
    """Повертає (час, s_total, s1, s2, шум): s = A1 sin(...) + A2 cos(...) + v.

    Шум відтворюваний: ГПВЧ ініціалізується зерном SEED при кожному виклику,
    тому для однакової довжини N усі дослідження працюють з однією реалізацією v[n].
    """
    n = np.arange(n_len)
    t = n / FS
    s1 = A1 * np.sin(2 * np.pi * F1 * t + PHI1)
    s2 = A2 * np.cos(2 * np.pi * F2 * t + PHI2)
    noise = np.random.default_rng(SEED).normal(0.0, SIGMA, n_len) if noisy else np.zeros(n_len)
    return t, s1 + s2 + noise, s1, s2, noise


def one_sided_spectrum(x, w=None):
    """Односторонній спектр (бін 0..N/2): комплексне X, амплітуда A[m] (В), частоти (Гц).

    Нормування на суму ваг: A[m] = 2|X[m]| / sum(w); для m = 0 та m = N/2
    множник 2 не застосовується. Для прямокутного вікна sum(w) = N.
    """
    n_len = len(x)
    w = np.ones(n_len) if w is None else w
    spec = np.fft.fft(x * w)[: n_len // 2 + 1]
    amp = 2.0 * np.abs(spec) / np.sum(w)
    amp[0] /= 2.0
    if n_len % 2 == 0:
        amp[-1] /= 2.0
    freqs = np.arange(n_len // 2 + 1) * FS / n_len
    return spec, amp, freqs


def peak_phase_theory(f0, phi_cos, df, n_len):
    """Теоретична фаза біна, найближчого до f0, для симетричного вікна довжини N.

    Для cos(w0 n + phi) додатна частотна складова має фазу phi, для sin - phi - pi/2.
    Зсув відліку відносно біна m дає фазовий множник exp(j*pi*delta*(N-1)/N),
    delta = f0/df - m.
    """
    m = int(round(f0 / df))
    delta = f0 / df - m
    return m, phi_cos + np.pi * delta * (n_len - 1) / n_len


def study_spectrum():
    """Амплітудний та фазовий спектри сигналу варіанта (прямокутне вікно, N = 256)."""
    n_len = N_BASE
    df = FS / n_len
    t, s_total, s1, s2, noise = synthesize(n_len, noisy=True)
    spec, amp, freqs = one_sided_spectrum(s_total)
    _, amp_pure, _ = one_sided_spectrum(s1 + s2)
    phase = np.angle(spec)

    print("=" * 96)
    print("ПАРАМЕТРИ ЗАВДАННЯ ТА СПЕКТР СИГНАЛУ ВАРІАНТА 19")
    print("=" * 96)
    print(f"fs = {FS:.0f} Гц, N = {n_len}, Δf = fs/N = {df:.6f} Гц, T_obs = N/fs = {n_len / FS * 1e3:.2f} мс")
    for name, f0 in (("f1", F1), ("f2", F2)):
        ratio = f0 / df
        print(f"{name} = {f0:.1f} Гц: f/Δf = {ratio:.4f}, найближчий бін m = {round(ratio)}, "
              f"зсув {ratio - round(ratio):+.4f} бін, періодів на вікні {f0 * n_len / FS:.4f} "
              f"-> {'кратна' if abs(ratio - round(ratio)) < 1e-9 else 'некратна'} кроку сітки")
    print(f"A2 відносно A1: {20 * np.log10(A2 / A1):.2f} дБ; "
          f"СКВ шуму {SIGMA} В, середня амплітуда шуму в біні ~ {2 * SIGMA / np.sqrt(n_len):.4f} В")

    # Перевірки коректності перетворення
    spec_full = np.fft.fft(s_total)
    back = np.fft.ifft(spec_full).real
    parseval_left = float(np.sum(s_total ** 2))
    parseval_right = float(np.sum(np.abs(spec_full) ** 2) / n_len)
    print(f"ОДПФ: макс. |x - ifft(fft(x))| = {np.max(np.abs(back - s_total)):.2e}")
    print(f"Парсеваль: sum|x|^2 = {parseval_left:.6f}, sum|X|^2/N = {parseval_right:.6f}")
    print(f"Вплив шуму на спектр: макс. |A_шум - A_чистий| = {np.max(np.abs(amp - amp_pure)):.4f} В")

    print("\nПіки амплітудного та фазового спектрів (прямокутне вікно):")
    print(f"{'Гармоніка':>10} | {'Бін m':>5} | {'f_m, Гц':>8} | {'A_m, В':>8} | "
          f"{'A_m, дБВ':>9} | {'Φ_m, рад':>9} | {'Φ теор., рад':>12}")
    peaks = []
    for name, f0, phi_c in (("f1", F1, PHI1 - np.pi / 2), ("f2", F2, PHI2)):
        m, phi_th = peak_phase_theory(f0, phi_c, df, n_len)
        peaks.append(dict(name=name, m=m, f=freqs[m], a=amp[m], phi=phase[m], phi_th=phi_th))
        print(f"{name:>10} | {m:5d} | {freqs[m]:8.2f} | {amp[m]:8.4f} | "
              f"{to_db(amp[m]):9.2f} | {phase[m]:9.3f} | {phi_th:12.3f}")
    print("Примітка: f1 - синус (фаза косинусної форми phi1 - pi/2), f2 - косинус.")
    print("=" * 96 + "\n")

    # Рисунок: амплітудний та фазовий спектри
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    ax = axes[0]
    ax.vlines(freqs, 0, amp, colors="#1f77b4", lw=1.2)
    ax.plot(freqs, amp, "o", color="#1f77b4", ms=3.5)
    ax.axhline(A1, color="r", ls=":", lw=1.2, label=f"$A_1$ = {A1} В")
    ax.axhline(A2, color="g", ls="--", lw=1.2, label=f"$A_2$ = {A2} В")
    ax.axvline(F1, color="r", ls=":", lw=0.8, alpha=0.6)
    ax.axvline(F2, color="g", ls="--", lw=0.8, alpha=0.6)
    ax.set_title(f"Односторонній амплітудний спектр ($f_s$ = {int(FS)} Гц, $N$ = {n_len}, "
                 f"$\\Delta f$ = {df:.3f} Гц)")
    ax.set_ylabel("Амплітуда, В")
    ax.set_xlim(150, 320)
    ax.grid(True)
    ax.legend(loc="upper right")
    ax = axes[1]
    shown = amp >= PHASE_THR
    ax.vlines(freqs[shown], 0, phase[shown], colors="#9b30b0", lw=1.2)
    ax.plot(freqs[shown], phase[shown], "o", color="#9b30b0", ms=3.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"Фазовий спектр (показано біни з амплітудою не менше {PHASE_THR} В)")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Фаза, рад")
    ax.set_ylim(-np.pi - 0.4, np.pi + 0.4)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "harmonic_spectrum.png", dpi=200)
    return peaks


# ----------------------------------------------------------------------------
# БЛОК 4. Розтікання (витік) спектра
# ----------------------------------------------------------------------------

def leakage_metrics(n_len):
    """Метрики витоку для чистого тону A1 sin(2*pi*f1*n/fs) довжиною N (прямокутне вікно)."""
    _, _, s1, _, _ = synthesize(n_len)
    _, amp, freqs = one_sided_spectrum(s1)
    spec = np.fft.fft(s1)[: n_len // 2 + 1]
    power = np.abs(spec) ** 2
    k = int(np.argmax(power))
    outside = power.sum() - power[max(k - 1, 0): k + 2].sum()
    frac = max(outside / power.sum(), 1e-15)
    return dict(N=n_len, periods=F1 * n_len / FS, df=FS / n_len,
                delta=F1 / (FS / n_len) - k, amp=amp[k], k=k,
                leak_db=10 * np.log10(frac))


def study_leakage():
    """Кратна та некратна кількість періодів, залежність витоку від N."""
    print("=" * 96)
    print("РОЗТІКАННЯ СПЕКТРА: ТОН f1 = 220 Гц, ПРЯМОКУТНЕ ВІКНО")
    print("=" * 96)
    print(f"{'N':>5} | {'Періодів':>9} | {'Δf, Гц':>7} | {'Зсув δ, бін':>11} | "
          f"{'Пік A, В':>8} | {'Похибка, %':>10} | {'Витік, дБ':>9}")
    print("-" * 96)
    table = []
    for n_len in N_TABLE:
        r = leakage_metrics(n_len)
        table.append(r)
        err_pct = (r['amp'] - A1) / A1 * 100
        leak = f"{r['leak_db']:9.1f}" if r['leak_db'] > -150 else "  < -150"
        print(f"{r['N']:5d} | {r['periods']:9.4f} | {r['df']:7.3f} | {r['delta']:+11.4f} | "
              f"{r['amp']:8.4f} | {err_pct:+10.2f} | {leak}")
    print("Витік = частка потужності поза трьома бінами навколо піка, 10*lg(P_поза/P_повна).")
    print("=" * 96 + "\n")

    # Дві довжини вікна для порівняння спектрів
    spectra = {}
    for n_len in (N_INT, N_BASE):
        _, _, s1, _, _ = synthesize(n_len)
        _, amp, freqs = one_sided_spectrum(s1)
        spectra[n_len] = (freqs, amp)

    sweep_n = np.array(list(N_SWEEP))
    sweep_db = np.array([max(leakage_metrics(int(n))['leak_db'], -150.0) for n in sweep_n])
    integer_n = [int(n) for n in sweep_n if abs(F1 * n / FS - round(F1 * n / FS)) < 1e-9]

    fig = plt.figure(figsize=(11, 8.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.9])
    ax = fig.add_subplot(grid[0, 0])
    f_c, a_c = spectra[N_INT]
    f_n, a_n = spectra[N_BASE]
    ax.plot(f_c, a_c, "bo-", lw=1.2, ms=4, label=f"$N$ = {N_INT}: 44,000 періодів")
    ax.plot(f_n, a_n, "r.--", lw=1.2, ms=6, label=f"$N$ = {N_BASE}: {F1 * N_BASE / FS:.3f} періодів")
    ax.set_title("Витік спектра, лінійний масштаб")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Амплітуда, В")
    ax.set_xlim(150, 290)
    ax.grid(True)
    ax.legend(loc="upper right")
    ax = fig.add_subplot(grid[0, 1])
    ax.plot(f_c, to_db(a_c / a_c.max(), 1e-5), "bo-", lw=1.2, ms=3, label="Кратно: спектр локалізований")
    ax.plot(f_n, to_db(a_n / a_n.max(), 1e-5), "r.--", lw=1.2, ms=4, label="Некратно: витік по всій смузі")
    ax.set_title("Витік спектра, логарифмічний масштаб")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Рівень відносно максимуму, дБ")
    ax.set_xlim(0, FS / 2)
    ax.set_ylim(-105, 5)
    ax.grid(True)
    ax.legend(loc="upper right")
    ax = fig.add_subplot(grid[1, :])
    ax.plot(sweep_n, sweep_db, "-", color="#444444", lw=1.0)
    for n_int in integer_n:
        ax.axvline(n_int, color="b", ls="--", lw=0.9, alpha=0.7)
    ax.plot(integer_n, [max(leakage_metrics(n)['leak_db'], -150.0) for n in integer_n], "bo", ms=5,
            label="ціла кількість періодів $f_1$ ($N$ кратне 75)")
    ax.axvline(N_BASE, color="r", ls=":", lw=1.2, label=f"базове $N$ = {N_BASE}")
    ax.set_title("Частка потужності, що витекла за межі головної пелюстки, залежно від $N$")
    ax.set_xlabel("Довжина вікна спостереження $N$, відліків")
    ax.set_ylabel("Витік, дБ (нижня межа −150 дБ)")
    ax.set_ylim(-160, 0)
    ax.grid(True)
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.38), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "spectral_leakage.png", dpi=200)
    return table, integer_n


# ----------------------------------------------------------------------------
# БЛОК 5. Вагові вікна та виявлення слабкої гармоніки
# ----------------------------------------------------------------------------

def window_properties(w):
    """Числові характеристики вікна: CG, ENBW, ширина головної пелюстки, перша бічна пелюстка."""
    n_len = len(w)
    cg = float(np.sum(w) / n_len)
    enbw = float(n_len * np.sum(w ** 2) / np.sum(w) ** 2)
    pad = 64 * n_len                                     # доповнення нулями для гладкої АЧХ
    resp = np.abs(np.fft.rfft(w, pad))
    resp_db = 20 * np.log10(np.maximum(resp / resp[0], 1e-12))
    k_null = int(np.argmax(np.diff(resp) > 0))           # перший мінімум = перший нуль головної пелюстки
    main_width_bins = 2.0 * k_null * n_len / pad         # ширина по нулях, у бінах 1/N
    sidelobe_db = float(np.max(resp_db[k_null:]))
    return dict(cg=cg, enbw=enbw, width=main_width_bins, sidelobe=sidelobe_db)


def study_windows():
    """Порівняння вікон: рівень f2, витік f1, точність частот, фон спектра."""
    n_len = N_BASE
    df = FS / n_len
    m1, m2 = round(F1 / df), round(F2 / df)
    _, s_total, s1, s2, noise = synthesize(n_len, noisy=True)
    wins = {
        "Прямокутне": windows.boxcar(n_len),
        "Ханна": windows.hann(n_len),
        "Хеммінга": windows.hamming(n_len),
        "Блекмана": windows.blackman(n_len),
    }
    decay = {"Прямокутне": "-6", "Ханна": "-18", "Хеммінга": "-6", "Блекмана": "-18"}
    far = slice(int(round(600 / df)), n_len // 2)         # ділянка 600...750 Гц - далеко від гармонік

    print("=" * 96)
    print("ХАРАКТЕРИСТИКИ ВІКОН (N = 256, розрахунок за АЧХ з доповненням нулями)")
    print("=" * 96)
    print(f"{'Вікно':<12} | {'CG':>6} | {'ENBW, бін':>9} | {'Головна пелюстка, бін':>21} | "
          f"{'1-ша бічна, дБ':>14} | {'Спад, дБ/окт':>12}")
    props = {}
    for name, w in wins.items():
        props[name] = window_properties(w)
        p = props[name]
        print(f"{name:<12} | {p['cg']:6.4f} | {p['enbw']:9.3f} | {p['width']:21.2f} | "
              f"{p['sidelobe']:14.1f} | {decay[name]:>12}")
    print("=" * 96 + "\n")

    print("=" * 96)
    print("ВИЯВЛЕННЯ СЛАБКОЇ ГАРМОНІКИ f2 НА ФОНІ f1 (ПОВНИЙ СИГНАЛ З ШУМОМ)")
    print("=" * 96)
    print(f"Бін f1: m1 = {m1} ({m1 * df:.2f} Гц), бін f2: m2 = {m2} ({m2 * df:.2f} Гц); "
          f"істинні рівні: A1 = {A1} В ({to_db(A1):.2f} дБВ), A2 = {A2} В ({to_db(A2):.2f} дБВ)")
    header = (f"{'Вікно':<12} | {'A1 в m1, В':>10} | {'f1 бін/інтерп., Гц':>19} | "
              f"{'A2 в m2, В':>10} | {'A2, дБВ':>8} | {'δA2, дБ':>8} | {'f2 бін/інтерп., Гц':>19}")
    print(header)
    print("-" * 96)
    results = {}
    for name, w in wins.items():
        _, amp, freqs = one_sided_spectrum(s_total, w)
        spec_w = np.fft.fft(s_total * w)[: n_len // 2 + 1]
        _, amp_s1, _ = one_sided_spectrum(s1, w)          # чистий f1 - витік на частоті f2
        _, amp_s2, _ = one_sided_spectrum(s2, w)          # чистий f2 - його власний рівень у біні
        noise_floor = float(np.median(amp[far]))

        # Уточнення частоти параболічною інтерполяцією за логарифмом амплітуди
        def interp(k):
            a, b, c = np.log(amp[k - 1: k + 2])
            return (k + 0.5 * (a - c) / (a - 2 * b + c)) * df

        local_max = amp[m2] > amp[m2 - 1] and amp[m2] > amp[m2 + 1]
        err_db = 20 * np.log10(amp[m2] / A2)
        detected = bool(local_max and abs(err_db) <= LEVEL_TOL_DB)
        f2_interp = interp(m2) if local_max else float("nan")
        leak_at_f2 = amp_s1[m2]
        res = dict(a1=amp[m1], f1_bin=freqs[m1], f1_int=interp(m1),
                   a2=amp[m2], a2_db=to_db(amp[m2]), err_db=err_db,
                   f2_bin=freqs[m2], f2_int=f2_interp, local_max=local_max,
                   leak=leak_at_f2, leak_db=to_db(leak_at_f2), own=amp_s2[m2],
                   margin=20 * np.log10(amp_s2[m2] / leak_at_f2),
                   noise_floor=noise_floor, snr_noise=to_db(amp[m2]) - to_db(noise_floor),
                   detected=detected, phase1=np.angle(spec_w[m1]), phase2=np.angle(spec_w[m2]),
                   freqs=freqs, amp=amp)
        results[name] = res
        f2_txt = (f"{res['f2_bin']:8.2f} / {res['f2_int']:7.2f}" if local_max
                  else f"{res['f2_bin']:8.2f} /     —  ")
        print(f"{name:<12} | {res['a1']:10.4f} | {res['f1_bin']:8.2f} / {res['f1_int']:7.2f}  | "
              f"{res['a2']:10.4f} | {res['a2_db']:8.2f} | {res['err_db']:+8.2f} | {f2_txt:>19}")
    print("-" * 96)
    print(f"{'Вікно':<12} | {'Власний A2, В':>13} | {'Витік f1 у m2, В':>16} | {'Витік, дБВ':>10} | "
          f"{'Запас f2/витік, дБ':>18} | {'Фон 600-750 Гц, дБВ':>19}")
    for name, res in results.items():
        print(f"{name:<12} | {res['own']:13.4f} | {res['leak']:16.4f} | {res['leak_db']:10.2f} | "
              f"{res['margin']:18.1f} | {to_db(res['noise_floor']):19.2f}")
    print("-" * 96)
    print(f"Критерій «виявлено»: бін m2 - локальний максимум і |δA2| <= {LEVEL_TOL_DB} дБ")
    print(f"{'Вікно':<12} | {'Локальний максимум':>19} | {'Фаза f1, рад':>12} | {'Фаза f2, рад':>12} | {'Висновок':>10}")
    _, phi1_th = peak_phase_theory(F1, PHI1 - np.pi / 2, df, n_len)
    _, phi2_th = peak_phase_theory(F2, PHI2, df, n_len)
    for name, res in results.items():
        print(f"{name:<12} | {'так' if res['local_max'] else 'ні':>19} | {res['phase1']:12.3f} | "
              f"{res['phase2']:12.3f} | {'виявлено' if res['detected'] else 'НЕ виявлено':>10}")
    print(f"Теоретична фаза: f1 = {phi1_th:.3f} рад, f2 = {phi2_th:.3f} рад")
    print("=" * 96 + "\n")

    # Рисунок: спектри з різними вікнами
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, (name, res) in zip(axes.flatten(), results.items()):
        ax.plot(res['freqs'], to_db(res['amp'], 1e-5), color="#1f77b4", lw=1.3)
        ax.axvline(F1, color="r", ls=":", lw=1.2, label=f"$f_1$ = {F1:.0f} Гц, {A1} В")
        ax.axvline(F2, color="g", ls="--", lw=1.2, label=f"$f_2$ = {F2:.0f} Гц, {A2} В")
        ax.axhline(to_db(A2), color="g", ls=":", lw=0.9, alpha=0.8)
        ax.set_title(f"Вікно {name}")
        ax.set_xlabel("Частота, Гц")
        ax.set_ylabel("Рівень, дБВ")
        ax.set_xlim(120, 350)
        ax.set_ylim(-70, 15)
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "window_functions_comp.png", dpi=200)
    return props, results


# ----------------------------------------------------------------------------
# ГОЛОВНА ПРОГРАМА
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ЛР3: ДПФ/ШПФ та віконні функції (варіант 19)")
    parser.add_argument("--show", action="store_true", help="показати вікна з рисунками")
    args = parser.parse_args()

    study_complexity()
    study_spectrum()
    study_leakage()
    study_windows()
    print("Моделювання завершено. Рисунки збережено у каталозі figures/.")
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
