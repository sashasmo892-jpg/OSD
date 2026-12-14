#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторна робота №5: Статистичний та кореляційний аналіз випадкових дискретних сигналів
Дисципліна: «Обробка сигналів та зображень»
Варіант 19. Виконав: Смолін Олександр Олександрович

Стек: Python 3.10+, NumPy, SciPy (scipy.signal, scipy.stats), Matplotlib

Що робить скрипт:
  1. Генерує білий гаусів шум та марківський процес AR(1), оцінює математичне
     очікування, дисперсію, СКВ, перевіряє нормальність розподілу та ергодичність
     (часове усереднення проти усереднення за ансамблем реалізацій).
  2. Обчислює нормовані АКФ, інтервал кореляції за рівнем 1/e, порівнює його з
     теорією для кількох значень a, перевіряє співвідношення Вінера-Хінчіна
     (спектральна щільність потужності марківського процесу за АКФ і за Велчем).
  3. Виявляє ЛЧМ-імпульс у каналі з шумом за піком ВКФ, оцінює затримку n0,
     порівнює стиснення ЛЧМ-імпульсу та гармонічного радіоімпульсу й методом
     Монте-Карло знаходить імовірність правильного виявлення залежно від шуму.
  4. Зберігає рисунки у каталог figures/.

Запуск:  python lab5_correlation_analysis.py          (рисунки лише зберігаються)
         python lab5_correlation_analysis.py --show   (додатково показати вікна)
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, stats

# ----------------------------------------------------------------------------
# БЛОК 1. Параметри варіанта, каталоги та налаштування відображення
# ----------------------------------------------------------------------------

# --- Індивідуальне завдання: варіант 19 ---
A_AR = 0.76                                # коефіцієнт авторегресії a
B_AR = 0.65                                # масштабний коефіцієнт b
SIGMA_V = 1.2                              # СКВ білого шуму, В
N_SAMPLES = 10000                          # кількість відліків реалізації
F0_LFM, F1_LFM = 25.0, 100.0               # межі частоти ЛЧМ-імпульсу, Гц
L_S = 105                                  # довжина зондуючого сигналу, відліків
N0_TRUE = 130                              # істинна затримка, тактів
SIGMA_CH = 2.5                             # СКВ шуму каналу, В

# --- Параметри досліджень (не задані варіантом) ---
FS = 1000.0                                # частота дискретизації, Гц
A_PROBE = 1.0                              # амплітуда зондуючого сигналу, В
N_CHANNEL = 600                            # довжина запису прийнятого сигналу, відліків
MAX_LAG = 30                               # максимальний лаг для рисунків АКФ
A_SWEEP = [0.20, 0.50, 0.76, 0.90, 0.95]   # значення a для порівняння інтервалів кореляції
N_ENS, N_ENS_LEN, N_ENS_TIME = 2000, 200, 150   # ансамбль: реалізацій, довжина, момент усереднення
NPERSEG = 512                              # довжина сегмента для оцінки Велча
PSD_FREQS = [10, 50, 100, 250, 490]        # частоти для таблиці спектральної щільності, Гц
N_EXCL = 15                                # півширина зони виключення навколо піка ВКФ, відліків
MC_TRIALS = 2000                           # кількість випробувань Монте-Карло на значення шуму
MC_SIGMAS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]  # СКВ шуму каналу для Монте-Карло, В
SEED = 19                                  # зерно ГПВЧ (номер варіанта)

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["grid.color"] = "#d9d9d9"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.7


def hline(width=100, char="="):
    print(char * width)


def autocorr(data, max_lag):
    """Нормована АКФ r[m] = R[m]/R[0] для m = -max_lag..max_lag (центрована реалізація)."""
    data = data - np.mean(data)
    full = signal.correlate(data, data, mode="full", method="fft")
    lags = signal.correlation_lags(len(data), len(data), mode="full")
    mask = (lags >= -max_lag) & (lags <= max_lag)
    return lags[mask], full[mask] / full[lags == 0][0]


def corr_interval(r, lags, level=1.0 / np.e):
    """Практичний інтервал кореляції: перший додатний лаг, на якому r[m] <= level."""
    pos = lags >= 0
    return int(lags[pos][np.where(r[pos] <= level)[0][0]])


# ----------------------------------------------------------------------------
# БЛОК 2. Білий шум, марківський процес AR(1) та вибіркові характеристики
# ----------------------------------------------------------------------------

def sample_stats(data):
    """Вибіркові моменти (дисперсія незсунена, ddof = 1) та частки значень у межах k·СКВ."""
    mean, var = float(np.mean(data)), float(np.var(data, ddof=1))
    std = var ** 0.5
    shares = [float(np.mean(np.abs(data - mean) <= k * std)) * 100 for k in (1, 2, 3)]
    return dict(mean=mean, var=var, std=std, skew=float(stats.skew(data)),
                kurt=float(stats.kurtosis(data)), shares=shares)


def study_statistics():
    """Генерація v[n], x[n] = a·x[n-1] + b·v[n]; статистика, нормальність, ергодичність, гістограми."""
    rng = np.random.default_rng(SEED)
    v = rng.normal(0.0, SIGMA_V, N_SAMPLES)
    x = signal.lfilter([B_AR], [1.0, -A_AR], v)
    var_x_th = B_AR ** 2 * SIGMA_V ** 2 / (1.0 - A_AR ** 2)
    std_x_th = var_x_th ** 0.5
    sv, sx = sample_stats(v), sample_stats(x)
    # стандартні похибки середнього: для AR(1) ефективна кількість відліків N·(1-a)/(1+a)
    se_v = SIGMA_V / np.sqrt(N_SAMPLES)
    se_x = std_x_th * np.sqrt((1 + A_AR) / (1 - A_AR) / N_SAMPLES)
    lo = (N_SAMPLES - 1) * sv["var"] / stats.chi2.ppf(0.975, N_SAMPLES - 1)
    hi = (N_SAMPLES - 1) * sv["var"] / stats.chi2.ppf(0.025, N_SAMPLES - 1)

    hline()
    print(f"СТАТИСТИЧНІ ХАРАКТЕРИСТИКИ ВИПАДКОВИХ ПРОЦЕСІВ (N = {N_SAMPLES})")
    hline()
    print(f"Параметри: a = {A_AR}, b = {B_AR}, σv = {SIGMA_V} В; b²σv²/(1 - a²): σx² = {var_x_th:.4f} В², "
          f"σx = {std_x_th:.4f} В")
    print(f"{'Величина':<28} | {'Білий шум':>12} | {'Марківський':>12}")
    print("-" * 60)
    rows = [("Теор. мат. очікування, В", 0.0, 0.0), ("Вибіркове мат. очікування, В", sv["mean"], sx["mean"]),
            ("Теор. дисперсія, В^2", SIGMA_V ** 2, var_x_th), ("Вибіркова дисперсія, В^2", sv["var"], sx["var"]),
            ("Теор. СКВ, В", SIGMA_V, std_x_th), ("Вибіркове СКВ, В", sv["std"], sx["std"])]
    for name, a, b in rows:
        print(f"{name:<28} | {a:12.4f} | {b:12.4f}")
    print(f"Стандартна похибка середнього, В: білий {se_v:.4f}, марківський {se_x:.4f}; "
          f"|x_сер|/SE: {abs(sv['mean']) / se_v:.2f} та {abs(sx['mean']) / se_x:.2f}")
    print(f"95 % довірчий інтервал дисперсії білого шуму: {lo:.4f}...{hi:.4f} В^2 (теор. {SIGMA_V ** 2:.4f})")
    print(f"Нормальність: асиметрія {sv['skew']:.3f} та {sx['skew']:.3f}, ексцес {sv['kurt']:.3f} та {sx['kurt']:.3f}; "
          f"частка у межах 1σ/2σ/3σ, %: білий {sv['shares'][0]:.1f}/{sv['shares'][1]:.1f}/{sv['shares'][2]:.1f}, "
          f"марківський {sx['shares'][0]:.1f}/{sx['shares'][1]:.1f}/{sx['shares'][2]:.1f} (теор. 68.3/95.4/99.7)")

    # Ергодичність: усереднення за ансамблем у момент n = N_ENS_TIME проти усереднення за часом
    rng_e = np.random.default_rng(SEED + 1)
    ens = signal.lfilter([B_AR], [1.0, -A_AR], rng_e.normal(0.0, SIGMA_V, (N_ENS, N_ENS_LEN)), axis=1)
    col = ens[:, N_ENS_TIME]
    print(f"\nЕргодичність AR(1): ансамбль {N_ENS} реалізацій, момент n = {N_ENS_TIME}; часове усереднення - N = {N_SAMPLES}")
    print(f"{'':<28} | {'Мат. очік., В':>13} | {'Дисперсія, В^2':>14}")
    print(f"{'Усереднення за ансамблем':<28} | {np.mean(col):13.4f} | {np.var(col, ddof=1):14.4f}")
    print(f"{'Усереднення за часом':<28} | {sx['mean']:13.4f} | {sx['var']:14.4f}")
    print(f"{'Теорія':<28} | {0.0:13.4f} | {var_x_th:14.4f}")

    # Гістограми з теоретичними густинами (крива густини будується на щільній сітці)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, data, sd, color, title in (
            (axes[0], v, SIGMA_V, "#1f77b4", "Щільність розподілу білого шуму v[n]"),
            (axes[1], x, std_x_th, "#2ca02c", "Щільність розподілу марківського процесу x[n]")):
        _, edges, _ = ax.hist(data, bins=50, density=True, color=color, alpha=0.7, edgecolor="black")
        grid = np.linspace(edges[0], edges[-1], 400)
        ax.plot(grid, stats.norm.pdf(grid, 0.0, sd), "r-", lw=2, label=f"Теорія N(0; {sd:.3f}²)")
        ax.set_title(title)
        ax.set_xlabel("Значення сигналу, В")
        ax.set_ylabel("Густина ймовірності")
        ax.grid(True)
        ax.legend(title=f"вибірка: {np.mean(data):+.4f} В, {np.std(data, ddof=1):.4f} В", loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "noise_histograms.png", dpi=200)
    return v, x, var_x_th


# ----------------------------------------------------------------------------
# БЛОК 3. Автокореляційні функції, інтервал кореляції, співвідношення Вінера-Хінчіна
# ----------------------------------------------------------------------------

def psd_theory(freqs, a, b, sigma_v):
    """Одностороння спектральна щільність AR(1), В^2/Гц: (2/fs)·b²σv²/|1 - a·e^{-jΩ}|²."""
    omega = 2 * np.pi * freqs / FS
    return 2.0 / FS * b ** 2 * sigma_v ** 2 / (1.0 - 2 * a * np.cos(omega) + a ** 2)


def study_correlation(v, x, var_x_th):
    """АКФ білого й марківського процесів, інтервал кореляції, спектральна щільність за Вінером-Хінчіним."""
    lags, r_w = autocorr(v, MAX_LAG)
    _, r_m = autocorr(x, MAX_LAG)
    r_th = A_AR ** np.abs(lags)
    band = 1.96 / np.sqrt(N_SAMPLES)
    nz = lags != 0
    out_band = float(np.mean(np.abs(r_w[nz]) > band)) * 100
    mk_th = -1.0 / np.log(A_AR)
    mk_pr = corr_interval(r_m, lags)
    pos = lags > 0
    dev = np.abs(r_m - r_th)

    hline()
    print("АВТОКОРЕЛЯЦІЙНІ ФУНКЦІЇ ТА ІНТЕРВАЛ КОРЕЛЯЦІЇ")
    hline()
    print(f"Властивості АКФ марківського процесу: r[0] = {r_m[lags == 0][0]:.4f}; max|r[m] - r[-m]| = "
          f"{np.max(np.abs(r_m - r_m[::-1])):.1e}; max|r[m]| при m != 0 = {np.max(np.abs(r_m[nz])):.4f} <= 1; "
          f"r[{MAX_LAG}] = {r_m[lags == MAX_LAG][0]:.4f} (теор. {A_AR ** MAX_LAG:.4f})")
    print(f"Білий шум: r[0] = {r_w[lags == 0][0]:.4f}; max|r[m]| при m != 0 = {np.max(np.abs(r_w[nz])):.4f}; "
          f"95 % межа ±1.96/√N = ±{band:.4f}; лагів поза межею: {out_band:.1f} % (очікувано 5 %)")
    print(f"Марківський: r[1] = {r_m[lags == 1][0]:.4f} (теор. a = {A_AR}), r[2] = {r_m[lags == 2][0]:.4f} "
          f"(теор. {A_AR ** 2:.4f}); max|r_експ - a^|m|| при m = 0...{MAX_LAG}: {np.max(dev[lags >= 0]):.4f}")
    print(f"Інтервал кореляції (рівень 1/e = {1 / np.e:.4f}): теоретичний m_k = -1/ln(a) = {mk_th:.2f} такту "
          f"({mk_th / FS * 1e3:.2f} мс), практичний = {mk_pr} такти ({mk_pr / FS * 1e3:.1f} мс); "
          f"теоретична r[{mk_pr - 1}] = {A_AR ** (mk_pr - 1):.4f}, r[{mk_pr}] = {A_AR ** mk_pr:.4f}")
    print(f"Білий шум: інтервал кореляції {corr_interval(r_w, lags)} тактів (r[1] = {r_w[lags == 1][0]:+.4f})")

    # Вплив параметра a (b = sqrt(1 - a²), щоб дисперсія дорівнювала σv²; та сама реалізація v[n])
    print(f"\nВплив коефіцієнта a на статистичний зв'язок (b = √(1 - a²), σx = σv = {SIGMA_V} В):")
    print(f"{'a':>5} | {'r[1] експ.':>10} | {'-1/ln(a)':>9} | {'m_k практ.':>10} | {'S(0)/S(fs/2)':>12} | {'N_еф/N':>7}")
    print("-" * 70)
    sweep = []
    for a in A_SWEEP:
        xa = signal.lfilter([np.sqrt(1 - a ** 2)], [1.0, -a], v)
        la, ra = autocorr(xa, MAX_LAG)
        mk_a = corr_interval(ra, la)
        sweep.append((a, float(ra[la == 1][0]), -1.0 / np.log(a), mk_a, ((1 + a) / (1 - a)) ** 2, (1 - a) / (1 + a)))
        print(f"{a:5.2f} | {sweep[-1][1]:10.4f} | {sweep[-1][2]:9.2f} | {mk_a:10d} | {sweep[-1][4]:12.1f} | {sweep[-1][5]:7.3f}")

    # Теорема Вінера-Хінчіна: ЩП як перетворення Фур'є АКФ R[m] = σx²·a^|m|
    m_big = np.arange(-200, 201)
    f_grid = np.linspace(0.0, FS / 2, 501)
    s_wk = np.array([np.sum(var_x_th * A_AR ** np.abs(m_big) * np.cos(2 * np.pi * f / FS * m_big)) for f in f_grid])
    s_cf = psd_theory(f_grid, A_AR, B_AR, SIGMA_V) * FS / 2
    f_w, p_w = signal.welch(v, fs=FS, nperseg=NPERSEG)
    _, p_x = signal.welch(x, fs=FS, nperseg=NPERSEG)
    p_th_x = psd_theory(f_w, A_AR, B_AR, SIGMA_V)
    p_th_w = np.full_like(f_w, 2.0 * SIGMA_V ** 2 / FS)
    band_mask = (f_w > 0) & (f_w < FS / 2)
    print("\nТЕОРЕМА ВІНЕРА-ХІНЧІНА ТА СПЕКТРАЛЬНА ЩІЛЬНІСТЬ ПОТУЖНОСТІ (одностороння, В^2/Гц, оцінка Велча)")
    print(f"Перетворення Фур'є АКФ (|m| <= 200) проти формули b²σv²/|1 - a·e^(-jΩ)|²: макс. відносна різниця = "
          f"{np.max(np.abs(s_wk - s_cf) / s_cf):.1e}")
    print(f"{'f, Гц':>6} | {'білий теор.':>11} | {'білий Велч':>10} | {'AR теор.':>9} | {'AR Велч':>9}")
    print("-" * 56)
    for f in PSD_FREQS:
        k = int(np.argmin(np.abs(f_w - f)))
        print(f"{f_w[k]:6.1f} | {p_th_w[k]:11.5f} | {p_w[k]:10.5f} | {p_th_x[k]:9.5f} | {p_x[k]:9.5f}")
    print(f"Середнє відношення Велч/теорія у смузі 0...fs/2: білий {np.mean(p_w[band_mask] / p_th_w[band_mask]):.3f}, "
          f"марківський {np.mean(p_x[band_mask] / p_th_x[band_mask]):.3f}; "
          f"S(0)/S(fs/2) теор. {((1 + A_AR) / (1 - A_AR)) ** 2:.1f}")
    hline()
    print()

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax = axes[0, 0]
    ax.stem(lags, r_w, linefmt="b-", markerfmt="bo", basefmt="k-")
    ax.axhline(band, color="gray", ls="--", lw=1.0, label=f"95 % межа ±{band:.3f}")
    ax.axhline(-band, color="gray", ls="--", lw=1.0)
    ax.set_title("Нормована АКФ білого шуму r_vv[m]")
    ax.set_xlabel("Зсув (лаг) m, тактів")
    ax.set_ylabel("Коефіцієнт кореляції")
    ax.set_ylim(-0.2, 1.1)
    ax.grid(True)
    ax.legend(loc="upper right")
    ax = axes[0, 1]
    ax.stem(lags, r_m, linefmt="g-", markerfmt="go", basefmt="k-", label="Експериментальна АКФ")
    ax.plot(lags, r_th, "r--", lw=2, label=f"Теорія a^|m|, a = {A_AR}")
    ax.axhline(1 / np.e, color="gray", ls=":", label="Рівень 1/e ≈ 0.368")
    ax.axvline(mk_pr, color="magenta", ls=":", label=f"τ_k ≈ {mk_pr} тактів (теор. {mk_th:.2f})")
    ax.set_title("Нормована АКФ марківського процесу r_xx[m]")
    ax.set_xlabel("Зсув (лаг) m, тактів")
    ax.set_ylabel("Коефіцієнт кореляції")
    ax.set_ylim(-0.2, 1.1)
    ax.grid(True)
    ax.legend(loc="upper right")
    ax = axes[1, 0]
    ax.plot(f_w, p_w * 1e3, "b-", lw=1.4, label="Оцінка Велча")
    ax.plot(f_w, p_th_w * 1e3, "r--", lw=2, label="Теорія 2σv²/fs")
    ax.set_title("Спектральна щільність потужності білого шуму")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("ЩП, 10⁻³ В²/Гц")
    ax.set_xlim(0, FS / 2)
    ax.set_ylim(0, 2 * p_th_w[0] * 1e3)
    ax.grid(True)
    ax.legend(loc="upper right")
    ax = axes[1, 1]
    ax.plot(f_w, p_x * 1e3, "g-", lw=1.4, label="Оцінка Велча")
    ax.plot(f_w, p_th_x * 1e3, "r--", lw=2, label="Теорія (Вінер-Хінчін)")
    ax.set_title("Спектральна щільність потужності марківського процесу")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("ЩП, 10⁻³ В²/Гц")
    ax.set_xlim(0, FS / 2)
    ax.grid(True)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "acf_comparison.png", dpi=200)
    return sweep


# ----------------------------------------------------------------------------
# БЛОК 4. Кореляційне виявлення ЛЧМ-імпульсу в каналі з шумом
# ----------------------------------------------------------------------------

def lfm_pulse(length, f_start, f_stop, fs, amp):
    """ЛЧМ-імпульс s[n] = A·sin(2π(f0·t + k·t²/2)), k = (f1 - f0)/T, t = n/fs, T = length/fs."""
    t = np.arange(length) / fs
    k = (f_stop - f_start) / (length / fs)
    return amp * np.sin(2 * np.pi * (f_start * t + 0.5 * k * t ** 2))


def mainlobe(acf, level=0.5):
    """Ширина головної пелюстки огинаючої АКФ за рівнем level (відліків) і рівень першої бічної пелюстки."""
    env = np.abs(signal.hilbert(acf))
    env /= env.max()
    c = int(np.argmax(acf))
    lo = hi = c
    while lo > 0 and env[lo - 1] >= level:
        lo -= 1
    while hi < len(env) - 1 and env[hi + 1] >= level:
        hi += 1
    k = c
    while k + 1 < len(env) and env[k + 1] <= env[k]:
        k += 1
    psl = float(env[k:].max()) if k < len(env) - 1 else 0.0
    return hi - lo + 1, psl


def detect(y, s):
    """ВКФ R_ys[m] = Σ y[n]·s[n - m] для m = 0...len(y) - len(s) (імпульс повністю в записі)."""
    full = signal.correlate(y, s, mode="full", method="fft")
    lags = signal.correlation_lags(len(y), len(s), mode="full")
    mask = (lags >= 0) & (lags <= len(y) - len(s))
    return lags[mask], full[mask]


def study_detection(s, y_clean, energy):
    """Одна реалізація каналу, стиснення імпульсу та Монте-Карло."""
    rng = np.random.default_rng(SEED + 2)
    noise = rng.normal(0.0, SIGMA_CH, N_CHANNEL)
    y = y_clean + noise
    lags, ccf = detect(y, s)
    n0_est = int(lags[np.argmax(ccf)])
    peak = float(ccf[np.argmax(ccf)])
    out_mask = np.abs(lags - n0_est) > N_EXCL
    second = float(np.max(ccf[out_mask]))
    sigma_out = SIGMA_CH * np.sqrt(energy)
    snr_in = 10 * np.log10((A_PROBE ** 2 / 2) / SIGMA_CH ** 2)
    snr_in_rec = 10 * np.log10(np.mean(s ** 2) / SIGMA_CH ** 2)
    snr_peak = 10 * np.log10(energy / SIGMA_CH ** 2)
    gain = 10 * np.log10(2 * energy / A_PROBE ** 2)
    s_ref = A_PROBE * np.sin(2 * np.pi * 0.5 * (F0_LFM + F1_LFM) * np.arange(L_S) / FS)
    w_lfm, psl_lfm = mainlobe(signal.correlate(s, s, mode="full"))
    w_sin, _ = mainlobe(signal.correlate(s_ref, s_ref, mode="full"))
    bt = (F1_LFM - F0_LFM) * L_S / FS

    hline()
    print("РЕЗУЛЬТАТИ КОРЕЛЯЦІЙНОГО ВИЯВЛЕННЯ ЛЧМ-ІМПУЛЬСУ У ШУМАХ")
    hline()
    print(f"Зондуючий сигнал: ЛЧМ {F0_LFM:.0f}...{F1_LFM:.0f} Гц, L = {L_S} відліків ({L_S / FS * 1e3:.0f} мс), "
          f"A = {A_PROBE} В, fs = {FS:.0f} Гц; добуток база·тривалість B·T = {bt:.2f}; "
          f"енергія Σs² = {energy:.2f} В²·такт")
    print(f"Канал: N = {N_CHANNEL} відліків, σ_ch = {SIGMA_CH} В, істинна затримка n0 = {N0_TRUE} тактів "
          f"({N0_TRUE / FS * 1e3:.1f} мс)")
    print(f"Співвідношення сигнал/шум на вході (потужність імпульсу <s²> = {np.mean(s ** 2):.3f} В² до σ_ch²): "
          f"{snr_in_rec:.2f} дБ (номінально A²/2: {snr_in:.2f} дБ); СКВ завади в {SIGMA_CH / A_PROBE:.1f} раза більше за амплітуду сигналу")
    print(f"Після кореляційного прийому: пік² / дисперсія шуму = E/σ² = {snr_peak:.2f} дБ; виграш {gain:.2f} дБ "
          f"(теор. 10·lg L = {10 * np.log10(L_S):.2f} дБ)")
    print(f"Очікуваний пік ВКФ = E = {energy:.2f}; СКВ шуму на виході σ_ch·√E = {sigma_out:.2f}; пік/СКВ = {energy / sigma_out:.2f}")
    print(f"Оцінена затримка за піком ВКФ: {n0_est} тактів ({n0_est / FS * 1e3:.1f} мс); "
          f"похибка {n0_est - N0_TRUE:+d} тактів; пік = {peak:.2f} ({peak / energy:.2f}·E; {peak / sigma_out:.2f} СКВ)")
    print(f"Найбільше значення ВКФ поза зоною ±{N_EXCL} тактів від піка: {second:.2f} (пік/інше = {peak / second:.2f})")
    print(f"\nСтиснення імпульсу (АКФ без шуму, огинаюча за рівнем 0.5): ЛЧМ - ширина {w_lfm} відліків, "
          f"перша бічна пелюстка {psl_lfm:.3f} ({20 * np.log10(psl_lfm):.1f} дБ); "
          f"гармонічний радіоімпульс {0.5 * (F0_LFM + F1_LFM):.1f} Гц - ширина {w_sin} відліків; "
          f"стиснення ЛЧМ відносно гармонічного: {w_sin / w_lfm:.1f} раза (B·T = {bt:.1f})")

    # Монте-Карло: імовірність правильного виявлення залежно від шуму каналу
    rng_mc = np.random.default_rng(SEED + 3)
    n_lag = N_CHANNEL - L_S + 1
    nfft = 1 << int(np.ceil(np.log2(N_CHANNEL + L_S)))
    s_f = np.conj(np.fft.rfft(s, nfft))
    print(f"\nМонте-Карло: {MC_TRIALS} випробувань на кожне значення σ_ch (n0 = {N0_TRUE})")
    print(f"{'σ_ch, В':>8} | {'SNR вх., дБ':>11} | {'E/σ², дБ':>9} | {'P(m=n0), %':>10} | {'P(|m-n0|<=2), %':>15} | {'P(|m-n0|>2), %':>15}")
    print("-" * 86)
    mc = []
    for sg in MC_SIGMAS:
        yy = y_clean[None, :] + rng_mc.normal(0.0, sg, (MC_TRIALS, N_CHANNEL))
        cc = np.fft.irfft(np.fft.rfft(yy, nfft, axis=1) * s_f[None, :], nfft, axis=1)[:, :n_lag]
        err = np.argmax(cc, axis=1) - N0_TRUE
        p0 = float(np.mean(err == 0)) * 100
        p2 = float(np.mean(np.abs(err) <= 2)) * 100
        pb = float(np.mean(np.abs(err) > 2)) * 100
        mc.append((sg, 10 * np.log10(np.mean(s ** 2) / sg ** 2), 10 * np.log10(energy / sg ** 2), p0, p2, pb))
        print(f"{sg:8.1f} | {mc[-1][1]:11.2f} | {mc[-1][2]:9.2f} | {p0:10.1f} | {p2:15.1f} | {pb:11.1f}")
    hline()
    print()

    # Рисунок
    fig, axes = plt.subplots(4, 1, figsize=(12, 13))
    n_probe = np.arange(L_S)
    axes[0].plot(n_probe, s, "k-", lw=1.6)
    axes[0].set_title(f"Опорний зондуючий ЛЧМ-імпульс s[n] ({F0_LFM:.0f}...{F1_LFM:.0f} Гц, L = {L_S} відліків)")
    axes[0].set_xlabel("Індекс відліку n")
    axes[0].set_ylabel("Амплітуда, В")
    axes[0].grid(True)
    axes[1].plot(np.arange(N_CHANNEL), y, color="#7f7f7f", lw=0.9, label="Прийнята суміш y[n]")
    axes[1].plot(np.arange(N_CHANNEL), y_clean, "r--", lw=1.6, label=f"Прихований сигнал (істинна затримка n0 = {N0_TRUE})")
    axes[1].set_title(f"Сигнал на вході приймача (σ_ch = {SIGMA_CH} В, SNR = {snr_in_rec:.2f} дБ)")
    axes[1].set_xlabel("Індекс відліку n")
    axes[1].set_ylabel("Амплітуда, В")
    axes[1].grid(True)
    axes[1].legend(loc="upper right")
    axes[2].plot(lags, ccf / energy, "b-", lw=1.4, label="Нормована ВКФ R_ys[m]/E")
    axes[2].axhspan(-sigma_out / energy, sigma_out / energy, color="gray", alpha=0.2,
                    label=f"±СКВ шуму на виході ({sigma_out / energy:.2f})")
    axes[2].axvline(n0_est, color="r", ls="--", lw=1.6, label=f"Пік ВКФ: n0 = {n0_est} (істинне {N0_TRUE})")
    axes[2].set_title("Взаємна кореляційна функція між прийнятою сумішшю та опорним сигналом")
    axes[2].set_xlabel("Зсув (лаг) m, тактів")
    axes[2].set_ylabel("R_ys[m]/E")
    axes[2].grid(True)
    axes[2].legend(loc="upper right")
    mid = len(s) - 1
    zoom = np.arange(-60, 61)
    for sig_, name, col in ((s, f"ЛЧМ {F0_LFM:.0f}...{F1_LFM:.0f} Гц", "b"),
                            (s_ref, f"гармонічний {0.5 * (F0_LFM + F1_LFM):.1f} Гц", "orange")):
        ac = signal.correlate(sig_, sig_, mode="full")
        axes[3].plot(zoom, ac[mid + zoom] / ac[mid], color=col, lw=1.2, label=name)
    axes[3].set_title("Автокореляційна функція зондуючого сигналу без шуму: стиснення імпульсу")
    axes[3].set_xlabel("Зсув (лаг) m, тактів")
    axes[3].set_ylabel("R_ss[m]/R_ss[0]")
    axes[3].grid(True)
    axes[3].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "radar_detection_ccf.png", dpi=200)
    return mc


# ----------------------------------------------------------------------------
# ГОЛОВНА ПРОГРАМА
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ЛР5: статистичний та кореляційний аналіз (варіант 19)")
    parser.add_argument("--show", action="store_true", help="показати вікна з рисунками")
    args = parser.parse_args()

    v, x, var_x_th = study_statistics()
    study_correlation(v, x, var_x_th)
    s = lfm_pulse(L_S, F0_LFM, F1_LFM, FS, A_PROBE)
    y_clean = np.zeros(N_CHANNEL)
    y_clean[N0_TRUE:N0_TRUE + L_S] = s
    study_detection(s, y_clean, float(np.sum(s ** 2)))
    print("Роботу виконано. Рисунки збережено у каталозі figures/.")
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
