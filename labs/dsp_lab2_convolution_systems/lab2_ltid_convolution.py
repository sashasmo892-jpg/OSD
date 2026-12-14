#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторна робота №2: Моделювання ЛСД-систем та обчислення дискретної згортки
Дисципліна: «Обробка сигналів та зображень»
Варіант 19. Виконав: Смолін Олександр Олександрович

Стек: Python 3.10+, NumPy, SciPy (scipy.signal), Matplotlib

Що робить скрипт:
  1. Обчислює лінійну згортку x[n] * h[n] власним алгоритмом, через np.convolve
     та scipy.signal.convolve, порівнює результати, час і складність O(Nx*Nh).
  2. Пропускає прямокутний та експоненційний імпульси через систему
     ковзного середнього (порядок M) і дискретний диференціатор.
  3. Моделює систему 2-го порядку за різницевим рівнянням: імпульсна h[n]
     та перехідна g[n] характеристики, перевірка через scipy.signal.lfilter.
  4. Порівнює кругову та лінійну згортку без доповнення та з доповненням нулями.
  5. Зберігає рисунки у каталог figures/.

Запуск:  python lab2_ltid_convolution.py          (рисунки лише зберігаються)
         python lab2_ltid_convolution.py --show   (додатково показати вікна)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ----------------------------------------------------------------------------
# БЛОК 1. Параметри варіанта, каталоги та налаштування відображення
# ----------------------------------------------------------------------------

# --- Індивідуальне завдання: варіант 19 ---
X_VAR = np.array([2.0, -1.0, 3.0, 1.0, -2.0, 0.0, 4.0, 2.0])  # вхідний сигнал x[n], Nx = 8
H_VAR = np.array([1.0, 0.0, 2.0, -1.0])                       # імпульсна характеристика h[n], Nh = 4
# Коефіцієнти [a1, a2, b0, b1, b2] різницевого рівняння 2-го порядку:
#   y[n] + a1*y[n-1] + a2*y[n-2] = b0*x[n] + b1*x[n-1] + b2*x[n-2]
A1C, A2C, B0, B1, B2 = -0.75, 0.14, 1.2, 0.0, -0.2
L_RECT = 4               # тривалість прямокутного імпульсу, відліків
A_EXP = 3.4              # амплітуда експоненційного імпульсу A
ALPHA = 0.6              # основа експоненти alpha
M_MA = 3                 # довжина вікна ковзного середнього M

# --- Параметри моделювання ---
N_PTS = 16               # довжина тестових імпульсів x_rect[n], x_exp[n]
N_SIM = 30               # кількість відліків для характеристик системи 2-го порядку
SEED = 19                # зерно ГПВЧ (номер варіанта) для випадкових тестових сигналів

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


def fmt(arr, digits=5):
    """Компактний рядок для виводу масиву (без «-0» та зайвих нулів)."""
    return "[" + ", ".join(f"{v + 0.0:.{digits}g}" for v in np.asarray(arr, dtype=float)) + "]"


# ----------------------------------------------------------------------------
# БЛОК 2. Алгоритми: лінійна та кругова згортка, різницеве рівняння
# ----------------------------------------------------------------------------

def manual_linear_convolution(x_seq, h_seq):
    """
    Пряме обчислення лінійної згортки за алгоритмом «зсув - перемноження - сума»:
        y[n] = sum_k x[k] * h[n - k],   0 <= n < Nx + Nh - 1.
    Кількість множень дорівнює Nx*Nh, тобто складність O(Nx*Nh).
    """
    len_x, len_h = len(x_seq), len(h_seq)
    y_out = np.zeros(len_x + len_h - 1, dtype=float)
    for n in range(len(y_out)):
        acc = 0.0
        # k пробігає лише ті значення, для яких обидва індекси x[k] та h[n-k] коректні
        for k in range(max(0, n - len_h + 1), min(n + 1, len_x)):
            acc += x_seq[k] * h_seq[n - k]
        y_out[n] = acc
    return y_out


def pad_to(seq, length):
    """Доповнення послідовності нулями справа до заданої довжини."""
    return np.pad(np.asarray(seq, dtype=float), (0, length - len(seq)), mode="constant")


def manual_circular_convolution(x_seq, h_seq, n_points=None):
    """
    Кругова (циклічна) згортка довжини N:
        y_c[n] = sum_{m=0}^{N-1} x[m] * h[(n - m) mod N].
    Якщо N не задано, беремо N = max(Nx, Nh); коротша послідовність
    доповнюється нулями до довжини N.
    """
    n_len = n_points if n_points is not None else max(len(x_seq), len(h_seq))
    x_pad, h_pad = pad_to(x_seq, n_len), pad_to(h_seq, n_len)
    y_circ = np.zeros(n_len, dtype=float)
    for n in range(n_len):
        acc = 0.0
        for m in range(n_len):
            acc += x_pad[m] * h_pad[(n - m) % n_len]
        y_circ[n] = acc
    return y_circ


def simulate_difference_equation(b, a, x_input):
    """
    Рекурентне обчислення виходу за різницевим рівнянням:
        y[n] = (sum_m b[m]*x[n-m] - sum_{k>=1} a[k]*y[n-k]) / a[0].
    Відліки y[n-1], y[n-2] беруться з «ліній затримки» - попередніх значень виходу.
    """
    y_output = np.zeros(len(x_input), dtype=float)
    for n in range(len(x_input)):
        acc_x = sum(b[m] * x_input[n - m] for m in range(len(b)) if n - m >= 0)
        acc_y = sum(a[k] * y_output[n - k] for k in range(1, len(a)) if n - k >= 0)
        y_output[n] = (acc_x - acc_y) / a[0]
    return y_output


def paren(v):
    """Число для запису виразу: від'ємні значення беруться в дужки."""
    return f"({v:g})" if v < 0 else f"{v:g}"


def avg_time_us(func, repeats):
    """Середній час виконання func() у мікросекундах за repeats запусків."""
    start = time.perf_counter()
    for _ in range(repeats):
        func()
    return (time.perf_counter() - start) / repeats * 1e6


# ----------------------------------------------------------------------------
# БЛОК 3. Лінійна згортка  -> linear_vs_builtin_conv.png
# ----------------------------------------------------------------------------

def study_linear_convolution():
    x, h = X_VAR, H_VAR
    y_custom = manual_linear_convolution(x, h)
    y_numpy = np.convolve(x, h, mode="full")
    y_scipy = signal.convolve(x, h, mode="full", method="direct")

    print("=" * 79)
    print("ПОРІВНЯЛЬНИЙ АНАЛІЗ РЕАЛІЗАЦІЙ ЛІНІЙНОЇ ДИСКРЕТНОЇ ЗГОРТКИ")
    print(f"Вхідний сигнал x[n] (Nx={len(x)}): {fmt(x)}")
    print(f"Імпульсна характеристика h[n] (Nh={len(h)}): {fmt(h)}")
    print(f"Довжина результату Ny = Nx + Nh - 1 = {len(y_custom)}")
    print(f"Результат y_custom:   {fmt(y_custom)}")
    print(f"Результат np.convolve: {fmt(y_numpy)}")
    print(f"Результат scipy.signal.convolve: {fmt(y_scipy)}")
    print(f"Максимальне відхилення від NumPy: {np.max(np.abs(y_custom - y_numpy)):.2e}")
    print(f"Максимальне відхилення від SciPy: {np.max(np.abs(y_custom - y_scipy)):.2e}")
    assert np.allclose(y_custom, y_numpy) and np.allclose(y_custom, y_scipy)

    # Аналітичний розрахунок перших чотирьох тактів
    print("\nАНАЛІТИЧНИЙ РОЗРАХУНОК ПЕРШИХ ЧОТИРЬОХ ТАКТІВ:")
    for n in range(4):
        ks = [k for k in range(len(x)) if 0 <= n - k < len(h)]
        symbolic = " + ".join(f"x[{k}]h[{n - k}]" for k in ks)
        numeric = " + ".join(f"{paren(x[k])}·{paren(h[n - k])}" for k in ks)
        print(f"y[{n}] = {symbolic} = {numeric} = {y_custom[n] + 0.0:g}")
        assert abs(sum(x[k] * h[n - k] for k in ks) - y_custom[n]) < 1e-12

    # Час виконання на малих даних (усереднено, бо один запуск займає лише мікросекунди)
    t_custom = avg_time_us(lambda: manual_linear_convolution(x, h), 2000)
    t_numpy = avg_time_us(lambda: np.convolve(x, h, mode="full"), 2000)
    t_scipy = avg_time_us(lambda: signal.convolve(x, h, mode="full", method="direct"), 2000)
    print(f"\nЧас виконання власного алгоритму: {t_custom:.2f} мкс")
    print(f"Час виконання numpy.convolve:     {t_numpy:.2f} мкс")
    print(f"Час виконання scipy.convolve:     {t_scipy:.2f} мкс")

    # Часова складність прямого алгоритму: при Nx = Nh = N кількість множень N^2
    rng = np.random.default_rng(SEED)
    print("\nСКЛАДНІСТЬ ПРЯМОГО АЛГОРИТМУ (Nx = Nh = N):")
    prev = None
    for n_len in (100, 200, 400, 800):
        xr, hr = rng.standard_normal(n_len), rng.standard_normal(n_len)
        manual_linear_convolution(xr, hr)  # «прогрів» інтерпретатора перед вимірюванням
        t_us = min(avg_time_us(lambda: manual_linear_convolution(xr, hr), 1) for _ in range(7))
        ratio = f"{t_us / prev:.2f}" if prev else "-"
        print(f"N = {n_len:4d} | множень Nx*Nh = {n_len * n_len:7d} | час = {t_us / 1e3:8.2f} мс | "
              f"t(N)/t(N/2) = {ratio} | {t_us * 1e3 / n_len ** 2:6.1f} нс/множення")
        prev = t_us

    # Рисунок 1: x[n], h[n] (верхній ряд) та порівняння реалізацій (нижній ряд)
    fig = plt.figure(figsize=(11, 7.5))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.4, 1])
    ax_x, ax_h, ax_y = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    n_x, n_h, n_y = np.arange(len(x)), np.arange(len(h)), np.arange(len(y_custom))
    ax_x.stem(n_x, x, linefmt="k-", markerfmt="ko", basefmt="k-")
    ax_x.set_title("Вхідна послідовність x[n]")
    ax_h.stem(n_h, h, linefmt="m-", markerfmt="mo", basefmt="k-")
    ax_h.set_title("Імпульсна характеристика h[n]")
    ax_y.stem(n_y, y_custom, linefmt="b-", markerfmt="bo", basefmt="k-", label="Власна згортка (manual)")
    ax_y.plot(n_y, y_numpy, "rx", markersize=10, label="np.convolve")
    ax_y.plot(n_y, y_scipy, "g+", markersize=12, label="scipy.signal.convolve")
    ax_y.set_title("Результат лінійної згортки y[n] = x[n] * h[n]")
    ax_y.set_ylim(top=ax_y.get_ylim()[1] * 1.5)         # запас зверху під легенду
    ax_y.legend(loc="upper right", ncol=3)
    for ax, ticks in zip((ax_x, ax_h, ax_y), (n_x, n_h, n_y)):
        ax.set_xticks(ticks)
        ax.set_xlabel("Індекс відліку, n")
        ax.set_ylabel("Амплітуда")
        ax.grid(True)
    fig.suptitle("Варіант 19: порівняння алгоритмів лінійної згортки", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "linear_vs_builtin_conv.png", dpi=200)
    return y_custom


# ----------------------------------------------------------------------------
# БЛОК 4. Ковзне середнє та диференціатор  -> elementary_systems_resp.png
# ----------------------------------------------------------------------------

def study_elementary_systems():
    n_arr = np.arange(N_PTS)
    x_rect = np.where(n_arr < L_RECT, 1.0, 0.0)              # u[n] - u[n - L_rect]
    x_exp = A_EXP * ALPHA ** n_arr                            # A * alpha^n * u[n]
    h_ma = np.ones(M_MA) / M_MA                               # h_ma[n] = (1/M) sum delta[n-k]
    h_diff = np.array([1.0, -1.0])                            # y[n] = x[n] - x[n-1]

    # Згортка повної довжини (Nx + Nh - 1): хвіст відгуку не обрізається
    y_ma_rect = signal.convolve(x_rect, h_ma, mode="full")
    y_ma_exp = signal.convolve(x_exp, h_ma, mode="full")
    y_diff_rect = signal.convolve(x_rect, h_diff, mode="full")
    y_diff_exp = signal.convolve(x_exp, h_diff, mode="full")

    print("\n" + "=" * 79)
    print(f"ЕЛЕМЕНТАРНІ СИСТЕМИ: прямокутний імпульс L = {L_RECT}, "
          f"експоненційний A = {A_EXP}, alpha = {ALPHA}, MA: M = {M_MA}")
    print(f"h_ma[n] = {fmt(h_ma)}, h_diff[n] = {fmt(h_diff)}")
    print(f"x_rect: {fmt(x_rect[:8])} ...")
    print(f"MA(x_rect), n = 0..7:   {fmt(y_ma_rect[:8], 4)}")
    print(f"Diff(x_rect), n = 0..7: {fmt(y_diff_rect[:8], 4)}")
    print(f"x_exp, n = 0..7:        {fmt(x_exp[:8], 4)}")
    print(f"MA(x_exp), n = 0..7:    {fmt(y_ma_exp[:8], 4)}")
    print(f"Diff(x_exp), n = 0..7:  {fmt(y_diff_exp[:8], 4)}")
    print(f"Сума відліків: MA(x_rect) = {y_ma_rect.sum():.4f} (сума x_rect = {x_rect.sum():.1f}); "
          f"Diff(x_rect) = {y_diff_rect.sum():.4f}")
    print(f"Макс. |відгук| диференціатора: прямокутний {np.max(np.abs(y_diff_rect)):.3f}, "
          f"експоненційний {np.max(np.abs(y_diff_exp)):.3f}")
    # Перевірка: диференціатор експоненти y[n] = A*alpha^(n-1)*(alpha - 1) при n >= 1
    n_chk = np.arange(1, N_PTS)
    assert np.allclose(y_diff_exp[1:N_PTS], A_EXP * ALPHA ** (n_chk - 1) * (ALPHA - 1))

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    xmax = len(y_ma_rect) - 0.5
    rows = [
        ("x_rect[n]", x_rect, y_ma_rect, y_diff_rect),
        ("x_exp[n]", x_exp, y_ma_exp, y_diff_exp),
    ]
    for r, (name, xin, y_ma, y_df) in enumerate(rows):
        axes[r, 0].stem(np.arange(len(xin)), xin, linefmt="k-", markerfmt="ko", basefmt="k-")
        axes[r, 0].set_title(f"Вхід {name}")
        axes[r, 1].stem(np.arange(len(y_ma)), y_ma, linefmt="b-", markerfmt="bo", basefmt="k-")
        axes[r, 1].set_title(f"Ковзне середнє (M = {M_MA})")
        axes[r, 2].stem(np.arange(len(y_df)), y_df, linefmt="r-", markerfmt="ro", basefmt="k-")
        axes[r, 2].set_title("Диференціатор x[n] − x[n−1]")
        for c in range(3):
            axes[r, c].set_xlim(-0.8, xmax)
            axes[r, c].set_xlabel("n")
            axes[r, c].set_ylabel("Амплітуда")
            axes[r, c].grid(True)
    fig.suptitle("Варіант 19: проходження імпульсів через елементарні ЛСД-системи", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "elementary_systems_resp.png", dpi=200)


# ----------------------------------------------------------------------------
# БЛОК 5. Система 2-го порядку  -> system_2nd_order_resp.png
# ----------------------------------------------------------------------------

def study_second_order_system():
    # y[n] + a1*y[n-1] + a2*y[n-2] = b0*x[n] + b1*x[n-1] + b2*x[n-2]
    b_coeffs = np.array([B0, B1, B2])
    a_coeffs = np.array([1.0, A1C, A2C])
    n_arr = np.arange(N_SIM)
    delta_in = np.zeros(N_SIM)
    delta_in[0] = 1.0                    # одиничний імпульс Кронекера delta[n]
    step_in = np.ones(N_SIM)             # одиничний стрибок u[n]

    h_sim = simulate_difference_equation(b_coeffs, a_coeffs, delta_in)
    g_sim = simulate_difference_equation(b_coeffs, a_coeffs, step_in)
    h_scipy = signal.lfilter(b_coeffs, a_coeffs, delta_in)
    g_scipy = signal.lfilter(b_coeffs, a_coeffs, step_in)

    poles = np.roots(a_coeffs)                          # корені z^2 + a1*z + a2 = 0
    zeros = np.roots(b_coeffs)
    dc_gain = b_coeffs.sum() / a_coeffs.sum()           # H(z=1): усталене значення g[n]

    print("\n" + "=" * 79)
    print("СИСТЕМА 2-ГО ПОРЯДКУ")
    print(f"y[n] {A1C:+g}·y[n-1] {A2C:+g}·y[n-2] = {B0:g}·x[n] {B1:+g}·x[n-1] {B2:+g}·x[n-2]")
    print(f"Полюси: {fmt(np.sort(poles.real)[::-1])} (|z| < 1: "
          f"{'система стійка' if np.all(np.abs(poles) < 1) else 'система нестійка'})")
    print(f"Нулі: {fmt(np.sort(zeros.real))}")
    print(f"Перші 8 відліків h[n] (Direct): {fmt(h_sim[:8], 5)}")
    print(f"Перші 8 відліків h[n] (SciPy):  {fmt(h_scipy[:8], 5)}")
    print(f"Розбіжність h: {np.max(np.abs(h_sim - h_scipy)):.2e}")
    print(f"Перші 8 відліків g[n] (Direct): {fmt(g_sim[:8], 5)}")
    print(f"Розбіжність g: {np.max(np.abs(g_sim - g_scipy)):.2e}")
    print(f"Усталене значення g[inf] = H(1) = (b0+b1+b2)/(1+a1+a2) = {dc_gain:.5f}; "
          f"g[{N_SIM - 1}] = {g_sim[-1]:.5f}")
    print(f"Сума h[n] за {N_SIM} відліків = {h_sim.sum():.5f}")
    assert np.allclose(h_sim, h_scipy) and np.allclose(g_sim, g_scipy)
    assert np.allclose(g_sim, np.cumsum(h_sim))          # перехідна = накопичена сума h[n]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].stem(n_arr, h_sim, linefmt="b-", markerfmt="bo", basefmt="k-",
                 label="Прямий рекурентний розрахунок")
    axes[0].plot(n_arr, h_scipy, "rx", markersize=8, label="scipy.signal.lfilter")
    axes[0].set_title("Імпульсна характеристика h[n]")
    axes[0].set_ylabel("Амплітуда, h[n]")
    axes[1].stem(n_arr, g_sim, linefmt="g-", markerfmt="go", basefmt="k-",
                 label="Перехідна характеристика g[n]")
    axes[1].plot(n_arr, g_scipy, "mx", markersize=8, label="scipy.signal.lfilter")
    axes[1].axhline(dc_gain, color="k", ls="--", lw=1.0, label=f"усталене значення H(1) = {dc_gain:.4f}")
    axes[1].set_title("Перехідна характеристика g[n]")
    axes[1].set_ylabel("Амплітуда, g[n]")
    for ax in axes:
        ax.set_xlabel("Індекс відліку, n")
        ax.grid(True)
        ax.legend()
    fig.suptitle("Варіант 19: характеристики рекурентної системи 2-го порядку", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "system_2nd_order_resp.png", dpi=200)


# ----------------------------------------------------------------------------
# БЛОК 6. Кругова та лінійна згортка  -> circular_vs_linear_conv.png
# ----------------------------------------------------------------------------

def study_circular_convolution():
    x, h = X_VAR, H_VAR
    n_x, n_h = len(x), len(h)
    n_lin = n_x + n_h - 1                                # мінімальна довжина без накладання

    y_lin = manual_linear_convolution(x, h)
    y_circ = manual_circular_convolution(x, h)                       # N = 8, без доповнення
    y_circ_pad = manual_circular_convolution(x, h, n_points=n_lin)   # N = L = 11, із нулями
    # Перевірка через ШПФ: кругова згортка = ОДПФ(ДПФ(x)*ДПФ(h))
    y_fft = np.real(np.fft.ifft(np.fft.fft(pad_to(x, n_x)) * np.fft.fft(pad_to(h, n_x))))
    y_fft_pad = np.real(np.fft.ifft(np.fft.fft(pad_to(x, n_lin)) * np.fft.fft(pad_to(h, n_lin))))
    # Накладання (аліасинг у часі): відліки лінійної згортки з n >= N повертаються на початок
    y_wrapped = y_lin[:n_x].copy()
    y_wrapped[: n_lin - n_x] += y_lin[n_x:]

    print("\n" + "=" * 79)
    print("КРУГОВА ТА ЛІНІЙНА ЗГОРТКА")
    print(f"Лінійна згортка (довжина {n_lin}):        {fmt(y_lin)}")
    print(f"Кругова згортка, N = {n_x} (без доповнення): {fmt(y_circ)}")
    print(f"Кругова згортка, L = {n_lin} (zero-padding):  {fmt(y_circ_pad)}")
    print(f"Накладання: y_c[n] = y[n] + y[n+{n_x}] для n = 0..{n_lin - n_x - 1}; "
          f"перевірка {fmt(y_wrapped)}")
    print(f"Спотворені відліки: n = 0..{n_lin - n_x - 1}; "
          f"відхилення від лінійної: {fmt(y_circ[: n_lin - n_x] - y_lin[: n_lin - n_x])}")
    print(f"Max |y_circ(N={n_x})[n>={n_lin - n_x}] - y_lin[n]|: "
          f"{np.max(np.abs(y_circ[n_lin - n_x:] - y_lin[n_lin - n_x:n_x])):.2e}")
    print(f"Max |y_circ(L={n_lin}) - y_lin| = {np.max(np.abs(y_circ_pad - y_lin)):.2e}")
    print(f"Додано нулів: до x[n] - {n_lin - n_x}, до h[n] - {n_lin - n_h} (L = Nx + Nh - 1 = {n_lin})")
    print(f"Перевірка ШПФ: {np.max(np.abs(y_fft - y_circ)):.2e}, {np.max(np.abs(y_fft_pad - y_circ_pad)):.2e}")
    assert np.allclose(y_wrapped, y_circ)
    assert np.allclose(y_circ_pad, y_lin)
    assert np.allclose(y_fft, y_circ) and np.allclose(y_fft_pad, y_circ_pad)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.stem(np.arange(n_x), y_circ, linefmt="r-", markerfmt="ro", basefmt="k-",
            label=f"Кругова, N = {n_x} (з накладанням)")
    ax.plot(np.arange(n_lin), y_lin, "b--s", markersize=5, label="Істинна лінійна згортка")
    ax.axvspan(-0.5, n_lin - n_x - 0.5, color="orange", alpha=0.18, label="відліки з накладанням")
    ax.set_title("Без доповнення нулями (аліасинг у часі)")
    ax.set_xticks(np.arange(n_lin))
    ax = axes[1]
    ax.stem(np.arange(n_lin), y_circ_pad, linefmt="g-", markerfmt="go", basefmt="k-",
            label=f"Кругова, Zero-Padding (L = {n_lin})")
    ax.plot(np.arange(n_lin), y_lin, "kx", markersize=9, label="Істинна лінійна згортка")
    ax.set_title("З доповненням нулями (Zero-Padding)")
    ax.set_xticks(np.arange(n_lin))
    for ax in axes:
        ax.set_ylim(top=ax.get_ylim()[1] * 1.35)        # запас зверху під легенду
        ax.set_xlabel("Індекс відліку, n")
        ax.set_ylabel("Амплітуда")
        ax.grid(True)
        ax.legend(loc="upper right")
    fig.suptitle("Варіант 19: кругова та лінійна згортка", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "circular_vs_linear_conv.png", dpi=200)


# ----------------------------------------------------------------------------
# БЛОК 7. Точка входу
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ЛР2: ЛСД-системи та дискретна згортка (варіант 19)")
    parser.add_argument("--show", action="store_true", help="показати вікна з графіками")
    args = parser.parse_args()

    print(f"Варіант 19: x[n] = {fmt(X_VAR)}, h[n] = {fmt(H_VAR)}")
    print(f"[a1, a2, b0, b1, b2] = [{A1C:g}, {A2C:g}, {B0:g}, {B1:g}, {B2:g}], "
          f"L = {L_RECT}, A = {A_EXP:g}, alpha = {ALPHA:g}, M = {M_MA}")
    study_linear_convolution()
    study_elementary_systems()
    study_second_order_system()
    study_circular_convolution()
    print("\nМоделювання завершено успішно. Усі графічні файли збережено до директорії 'figures/'.")
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
