#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Лабораторна робота №4: Синтез цифрових КІХ та НІХ фільтрів та аналіз стійкості у z-площині
Дисципліна: «Обробка сигналів та зображень»
Варіант 19. Виконав: Смолін Олександр Олександрович

Стек: Python 3.10+, NumPy, SciPy (scipy.signal), Matplotlib

Що робить скрипт:
  1. Аналізує передавальну функцію H(z) варіанта: нулі, полюси, стійкість
     (геометрично за |p| і алгебраїчно за умовами Шура-Куна для 2-го порядку),
     імпульсні характеристики стійкої, граничної та нестійкої конфігурацій.
  2. Синтезує смуговий КІХ-фільтр (firwin, вікно Хеммінга) і смуговий
     НІХ-фільтр Баттерворта (butter, білінійне перетворення), будує АЧХ, ФЧХ
     та груповий час затримки (ГЧЗ), перевіряє лінійність фази КІХ.
  3. Фільтрує зашумлений сигнал обома фільтрами, оцінює придушення завади,
     збереження корисної складової та виграш за відношенням сигнал/завада+шум.
  4. Зберігає рисунки у каталог figures/.

Запуск:  python lab4_filters_zplane.py          (рисунки лише зберігаються)
         python lab4_filters_zplane.py --show   (додатково показати вікна)
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# ----------------------------------------------------------------------------
# БЛОК 1. Параметри варіанта, каталоги та налаштування відображення
# ----------------------------------------------------------------------------

# --- Індивідуальне завдання: варіант 19 ---
# H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)
B_BASE = np.array([0.22, 0.0, -0.22])      # [b0, b1, b2]
A_BASE = np.array([1.0, -1.45, 0.90])      # [1, a1, a2]
FS = 3200.0                                # частота дискретизації, Гц
FC1, FC2 = 600.0, 1100.0                   # частоти зрізу смугового фільтра (СФ), Гц
N_FIR = 67                                 # кількість відліків КІХ-фільтра
N_IIR = 3                                  # порядок НІХ-прототипа Баттерворта
A1_SIG, F1_SIG = 1.3, 300.0                # завада в смузі затримки: A1 [В], f1 [Гц]
A2_SIG, F2_SIG = 2.2, 850.0                # корисна складова в смузі пропускання: A2 [В], f2 [Гц]
SIGMA = 0.35                               # СКВ гаусового шуму, В

# --- Параметри досліджень ---
A2_UNSTABLE = 1.25                         # a2 нестійкої конфігурації (|p| = sqrt(a2) > 1)
A2_MARGINAL = 1.00                         # a2 граничної конфігурації (|p| = 1)
N_IMP = 30                                 # довжина імпульсної характеристики, відліків
T_TOTAL = 0.5                              # тривалість сигналу, с
N_SKIP = 100                               # відліків перехідного процесу, що пропускаються в оцінках
GD_MASK_DB = -40.0                         # ФЧХ та ГЧЗ показуються там, де |H| > цього рівня, дБ
FREQ_TABLE = [300, 500, 600, 850, 1100, 1300, 1500]   # частоти для таблиці АЧХ, Гц
F_STOP1, F_STOP2 = 500.0, 1300.0                    # межі смуг затримки для порівняння за крутизною, Гц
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
plt.rcParams["axes.edgecolor"] = "#222222"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["grid.color"] = "#d9d9d9"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.7


def to_db(value, floor=1e-12):
    """Модуль коефіцієнта передачі -> дБ з нижньою межею."""
    return 20.0 * np.log10(np.maximum(value, floor))


def fmt_complex(values, digits=4):
    """Рядок для виводу комплексних чисел (0.725+0.6119j)."""
    return "[" + ", ".join(f"{v.real:.{digits}f}{v.imag:+.{digits}f}j" for v in np.asarray(values, dtype=complex)) + "]"


def plot_zplane(b_coeffs, a_coeffs, ax, title):
    """z-площина з одиничним колом, нулями ('o') та полюсами ('x')."""
    zeros, poles, _ = signal.tf2zpk(b_coeffs, a_coeffs)
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(theta), np.sin(theta), "k--", lw=1.2, label="Одиничне коло (|z| = 1)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    if len(zeros) > 0:
        ax.plot(zeros.real, zeros.imag, "go", markersize=9, mew=2, fillstyle="none",
                label=f"Нулі (N = {len(zeros)})")
    if len(poles) > 0:
        ax.plot(poles.real, poles.imag, "rx", markersize=9, mew=2, label=f"Полюси (N = {len(poles)})")
    ax.set_title(title)
    ax.set_xlabel("Дійсна частина, Re(z)")
    ax.set_ylabel("Уявна частина, Im(z)")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8)


# ----------------------------------------------------------------------------
# БЛОК 2. Аналіз стійкості: нулі, полюси, імпульсна характеристика
# ----------------------------------------------------------------------------

def schur_cohn_2nd_order(a1, a2):
    """Алгебраїчний критерій стійкості для 1 + a1 z^-1 + a2 z^-2 (трикутник стійкості)."""
    c1 = 1 + a1 + a2 > 0          # D(1) > 0
    c2 = 1 - a1 + a2 > 0          # D(-1) > 0
    c3 = abs(a2) < 1
    return bool(c1), bool(c2), bool(c3)


def analyze_system(b, a):
    """Нулі, полюси, модулі, імпульсна характеристика та висновок про стійкість."""
    zeros, poles, gain = signal.tf2zpk(b, a)
    delta = np.zeros(N_IMP)
    delta[0] = 1.0
    h = signal.lfilter(b, a, delta)
    return dict(zeros=zeros, poles=poles, gain=gain, mod=np.abs(poles), h=h,
                stable=bool(np.all(np.abs(poles) < 1.0)),
                tail=float(np.max(np.abs(h[-10:]))),
                jury=schur_cohn_2nd_order(a[1], a[2]))


def study_stability():
    """Стійка (варіант 19), гранична та нестійка конфігурації H(z)."""
    b = B_BASE
    cases = [
        ("Стійка (варіант 19)", A_BASE),
        ("Гранична", np.array([1.0, A_BASE[1], A2_MARGINAL])),
        ("Нестійка", np.array([1.0, A_BASE[1], A2_UNSTABLE])),
    ]
    res = [(name, a, analyze_system(b, a)) for name, a in cases]
    base = res[0][2]

    print("=" * 100)
    print("АНАЛІЗ ПЕРЕДАВАЛЬНОЇ ФУНКЦІЇ ВАРІАНТА 19")
    print("=" * 100)
    print("H(z) = (0.22 - 0.22 z^-2) / (1 - 1.45 z^-1 + 0.90 z^-2)")
    print(f"Нулі: {fmt_complex(base['zeros'])}, коефіцієнт підсилення k0 = {base['gain']:.2f}")
    print(f"Полюси: {fmt_complex(base['poles'])}, модулі |p| = {base['mod'][0]:.4f} "
          f"(= sqrt(a2) = {np.sqrt(A_BASE[2]):.4f})")
    ang = float(np.angle(base['poles'][0]))
    print(f"Кут полюса Ω = {ang:.4f} рад -> резонансна частота f = Ω*fs/(2π) = {ang * FS / (2 * np.pi):.1f} Гц")
    w, h = signal.freqz(B_BASE, A_BASE, worN=8192, fs=FS)
    mag = np.abs(h)
    k_pk = int(np.argmax(mag))
    band = np.where(mag >= mag[k_pk] / np.sqrt(2))[0]
    print(f"АЧХ: максимум {mag[k_pk]:.3f} ({to_db(mag[k_pk]):.2f} дБ) на {w[k_pk]:.1f} Гц, "
          f"смуга за рівнем -3 дБ: {w[band[0]]:.1f}...{w[band[-1]]:.1f} Гц; "
          f"|H(1)| = {abs(np.polyval(B_BASE[::-1], 1) / np.polyval(A_BASE[::-1], 1)):.2f} (z = 1), "
          f"|H(-1)| = {abs(np.polyval(B_BASE[::-1], -1) / np.polyval(A_BASE[::-1], -1)):.2f} (z = -1)")
    print()
    print(f"{'Конфігурація':<22} | {'a2':>5} | {'Полюси':>22} | {'|p|':>6} | "
          f"{'D(1)>0':>6} | {'D(-1)>0':>7} | {'|a2|<1':>6} | {'max|h| (n=20..29)':>17} | {'Висновок':>13}")
    print("-" * 100)
    for name, a, r in res:
        verdict = "стійка" if r['stable'] else ("гранична" if abs(r['mod'][0] - 1) < 1e-9 else "нестійка")
        yn = lambda v: "так" if v else "ні"
        print(f"{name:<22} | {a[2]:5.2f} | {fmt_complex(r['poles'][:1]) + ', c.c.':>22} | {r['mod'][0]:6.4f} | "
              f"{yn(r['jury'][0]):>6} | {yn(r['jury'][1]):>7} | {yn(r['jury'][2]):>6} | "
              f"{r['tail']:17.4g} | {verdict:>13}")
    print("=" * 100 + "\n")

    # Рисунок: z-площини та імпульсні характеристики
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))
    for row, (idx, color, label) in enumerate(((0, "b", "стійка"), (2, "r", "нестійка"))):
        name, a, r = res[idx]
        plot_zplane(b, a, axes[row, 0],
                    f"{label.capitalize()} система: |p| = {r['mod'][0]:.3f}, a$_2$ = {a[2]:.2f}")
        ax = axes[row, 1]
        ax.vlines(np.arange(N_IMP), 0, r['h'], colors=color, lw=1.2)
        ax.plot(np.arange(N_IMP), r['h'], "o", color=color, ms=4)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title("Збіжна імпульсна характеристика h[n]" if r['stable']
                     else "Розбіжна імпульсна характеристика h[n]")
        ax.set_xlabel("Такт, n")
        ax.set_ylabel("Амплітуда, h[n]")
        ax.grid(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "zplane_stable_vs_unstable.png", dpi=200)
    return res


# ----------------------------------------------------------------------------
# БЛОК 3. Синтез КІХ (firwin) та НІХ (butter) смугових фільтрів
# ----------------------------------------------------------------------------

def gain_at(w, h, freq):
    """Коефіцієнт передачі (дБ) у точці сітки, найближчій до freq."""
    return float(to_db(np.abs(h[np.argmin(np.abs(w - freq))])))


def band_edges(w, h, level_db):
    """Нижня та верхня частоти, на яких АЧХ перетинає level_db відносно максимуму."""
    mag_db = to_db(np.abs(h))
    above = np.where(mag_db >= mag_db.max() + level_db)[0]
    return float(w[above[0]]), float(w[above[-1]])


def study_filters():
    """Синтез фільтрів, АЧХ/ФЧХ/ГЧЗ, перевірка лінійності фази та стійкості."""
    fir = signal.firwin(numtaps=N_FIR, cutoff=[FC1, FC2], fs=FS, pass_zero=False, window="hamming")
    b_iir, a_iir = signal.butter(N=N_IIR, Wn=[FC1, FC2], btype="bandpass", fs=FS)

    w, h_fir = signal.freqz(fir, 1.0, worN=4096, fs=FS)
    _, h_iir = signal.freqz(b_iir, a_iir, worN=4096, fs=FS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # на нулях АЧХ КІХ групова затримка не визначена
        _, gd_fir = signal.group_delay((fir, 1.0), w=w, fs=FS)
        _, gd_iir = signal.group_delay((b_iir, a_iir), w=w, fs=FS)

    z_iir, p_iir, _ = signal.tf2zpk(b_iir, a_iir)
    _, p_fir, _ = signal.tf2zpk(fir, [1.0])
    delta = np.zeros(4000)
    delta[0] = 1.0
    h_imp_iir = signal.lfilter(b_iir, a_iir, delta)
    noise_gain_fir = float(np.sum(fir ** 2))
    noise_gain_iir = float(np.sum(h_imp_iir ** 2))
    mask_fir = to_db(np.abs(h_fir)) > GD_MASK_DB
    mask_iir = to_db(np.abs(h_iir)) > GD_MASK_DB
    pass_band = (w >= FC1) & (w <= FC2)

    print("=" * 100)
    print("СИНТЕЗ ТА ПОРІВНЯННЯ СМУГОВИХ ФІЛЬТРІВ (fs = 3200 Гц, смуга 600...1100 Гц)")
    print("=" * 100)
    print(f"КІХ: firwin, {N_FIR} відліків ({N_FIR - 1}-й порядок), вікно Хеммінга; "
          f"НІХ: butter, прототип {N_IIR}-го порядку -> смуговий {2 * N_IIR}-го порядку")
    print(f"Кількість коефіцієнтів: КІХ - {len(fir)} (b), НІХ - {len(b_iir)} (b) та {len(a_iir)} (a)")
    print(f"Множень на відлік: КІХ - {len(fir)} (з урахуванням симетрії {(len(fir) + 1) // 2}), "
          f"НІХ - {len(b_iir) + len(a_iir) - 1}")
    print(f"КІХ: симетрія коефіцієнтів h[n] = h[M-n]: {np.allclose(fir, fir[::-1])}; "
          f"полюсів поза z = 0: {int(np.sum(np.abs(p_fir) > 1e-12))} (усі {N_FIR - 1} полюсів у z = 0)")
    upper = p_iir[p_iir.imag > 0]
    print(f"НІХ: полюси {fmt_complex(upper[np.argsort(-np.abs(upper))], 3)} (+ спряжені), "
          f"модулі {np.round(np.sort(np.abs(p_iir))[::2], 4).tolist()}, max|p| = {np.max(np.abs(p_iir)):.4f} < 1")
    print(f"ГЧЗ КІХ: {np.min(gd_fir[mask_fir]):.3f}...{np.max(gd_fir[mask_fir]):.3f} відліків "
          f"(теор. (N-1)/2 = {(N_FIR - 1) / 2:.0f} відліків = {(N_FIR - 1) / 2 / FS * 1e3:.2f} мс)")
    gd_pb = gd_iir[pass_band]
    print(f"ГЧЗ НІХ у смузі пропускання: {np.min(gd_pb):.2f}...{np.max(gd_pb):.2f} відліків "
          f"({np.min(gd_pb) / FS * 1e3:.2f}...{np.max(gd_pb) / FS * 1e3:.2f} мс)")
    e_fir = band_edges(w, h_fir, -6.02)
    e_iir = band_edges(w, h_iir, -3.01)
    print(f"Межі смуги: КІХ за рівнем -6 дБ: {e_fir[0]:.1f}...{e_fir[1]:.1f} Гц; "
          f"НІХ за рівнем -3 дБ: {e_iir[0]:.1f}...{e_iir[1]:.1f} Гц")
    print(f"Коефіцієнт підсилення шуму sum h^2: КІХ = {noise_gain_fir:.4f}, НІХ = {noise_gain_iir:.4f}")
    print()
    print(f"{'f, Гц':>6} | {'КІХ, дБ':>9} | {'НІХ, дБ':>9}")
    gains = []
    for f in FREQ_TABLE:
        g_f, g_i = gain_at(w, h_fir, f), gain_at(w, h_iir, f)
        gains.append((f, g_f, g_i))
        print(f"{f:6d} | {g_f:9.2f} | {g_i:9.2f}")
    print()
    # НІХ тієї ж крутизни, що й КІХ: >= 50 дБ на 500 та 1300 Гц при спаді -3 дБ на краях смуги
    wp, ws, g_pass, g_stop = [FC1, FC2], [F_STOP1, F_STOP2], 3.0, 50.0
    n_b, wn_b = signal.buttord(wp, ws, g_pass, g_stop, fs=FS)
    n_e, wn_e = signal.ellipord(wp, ws, g_pass, g_stop, fs=FS)
    designs = [
        ("Баттерворт", n_b, signal.butter(n_b, wn_b, btype="bandpass", fs=FS)),
        ("Еліптичний", n_e, signal.ellip(n_e, g_pass, g_stop, wn_e, btype="bandpass", fs=FS)),
    ]
    print(f"Порівняння за крутизною: придушення не менше {g_stop:.0f} дБ на {F_STOP1:.0f} та {F_STOP2:.0f} Гц")
    print(f"{'Фільтр':<12} | {'Порядок прототипа':>17} | {'Порядок СФ':>10} | {'Множень':>7} | "
          f"{'max|p|':>6} | {'A(500), дБ':>10} | {'A(1300), дБ':>11}")
    print(f"{'КІХ':<12} | {'—':>17} | {N_FIR - 1:10d} | {len(fir):7d} | {0.0:6.4f} | "
          f"{gain_at(w, h_fir, F_STOP1):10.2f} | {gain_at(w, h_fir, F_STOP2):11.2f}")
    for name, n_proto, (bb, aa) in designs:
        w_d, h_d = signal.freqz(bb, aa, worN=4096, fs=FS)
        print(f"{name:<12} | {n_proto:17d} | {2 * n_proto:10d} | {len(bb) + len(aa) - 1:7d} | "
              f"{np.max(np.abs(np.roots(aa))):6.4f} | {gain_at(w_d, h_d, F_STOP1):10.2f} | "
              f"{gain_at(w_d, h_d, F_STOP2):11.2f}")
    print()
    print("Попереднє спотворення частот (білінійне перетворення): f_a = (fs/π)·tan(π f/fs)")
    for f in (FC1, FC2, F1_SIG, F2_SIG):
        print(f"  f = {f:6.1f} Гц -> f_a = {FS / np.pi * np.tan(np.pi * f / FS):8.1f} Гц")
    print("=" * 100 + "\n")

    # Рисунок: АЧХ, ФЧХ, ГЧЗ
    fig, axes = plt.subplots(3, 1, figsize=(11, 10.5))
    ax = axes[0]
    ax.plot(w, to_db(np.abs(h_fir), 1e-5), "b-", lw=1.8, label=f"КІХ (Hamming, {N_FIR} відліків)")
    ax.plot(w, to_db(np.abs(h_iir), 1e-5), "r--", lw=1.8, label=f"НІХ (Butterworth, {2 * N_IIR}-й порядок)")
    for f in (FC1, FC2):
        ax.axvline(f, color="k", ls=":", lw=1.0)
    ax.axhline(-3, color="gray", ls=":", lw=1.0)
    ax.axvline(F1_SIG, color="m", ls="-.", lw=1.0, label=f"$f_1$ = {F1_SIG:.0f} Гц (завада)")
    ax.axvline(F2_SIG, color="g", ls="-.", lw=1.0, label=f"$f_2$ = {F2_SIG:.0f} Гц (корисна)")
    ax.set_title("Порівняння АЧХ синтезованих фільтрів (дБ)")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Коефіцієнт передачі, дБ")
    ax.set_xlim(0, FS / 2)
    ax.set_ylim(-130, 5)
    ax.grid(True)
    ax.legend(loc="lower center", ncol=2)
    ax = axes[1]
    ax.plot(w[mask_fir], np.unwrap(np.angle(h_fir))[mask_fir], "b.", ms=2.5, label="КІХ: лінійна ФЧХ")
    ax.plot(w[mask_iir], np.unwrap(np.angle(h_iir))[mask_iir], "r.", ms=2.5, label="НІХ: нелінійна ФЧХ")
    ax.set_title(f"Фазочастотна характеристика (де |H| > {GD_MASK_DB:.0f} дБ)")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Фаза, рад")
    ax.set_xlim(0, FS / 2)
    ax.grid(True)
    ax.legend(loc="upper right", markerscale=4)
    ax = axes[2]
    ax.plot(w[mask_fir], gd_fir[mask_fir], "b.", ms=2.5,
            label=f"КІХ: постійна затримка ({(N_FIR - 1) // 2} відліків)")
    ax.plot(w[mask_iir], gd_iir[mask_iir], "r.", ms=2.5, label="НІХ: змінна затримка")
    ax.set_title(f"Груповий час затримки (де |H| > {GD_MASK_DB:.0f} дБ)")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Затримка, відліків")
    ax.set_xlim(0, FS / 2)
    ax.set_ylim(0, 40)
    ax.grid(True)
    ax.legend(loc="center right", markerscale=4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "filter_frequency_responses.png", dpi=200)

    return dict(fir=fir, b_iir=b_iir, a_iir=a_iir, w=w, h_fir=h_fir, h_iir=h_iir,
                noise_gain_fir=noise_gain_fir, noise_gain_iir=noise_gain_iir, gains=gains)


# ----------------------------------------------------------------------------
# БЛОК 4. Фільтрація зашумленого сигналу та спектральна оцінка
# ----------------------------------------------------------------------------

def magnitude_spectrum(data, rate):
    """Односторонній амплітудний спектр (В) та вісь частот (Гц)."""
    n_len = len(data)
    spec = np.fft.fft(data)[: n_len // 2]
    return np.arange(n_len // 2) * rate / n_len, 2.0 * np.abs(spec) / n_len


def power(x):
    """Середня потужність (В^2) усталеної частини відгуку, без перехідного процесу."""
    return float(np.mean(np.asarray(x)[N_SKIP:] ** 2))


def study_filtering(flt):
    """Фільтрація сигналу s = A1 sin(2π f1 t) + A2 sin(2π f2 t) + v(t)."""
    fir, b_iir, a_iir = flt['fir'], flt['b_iir'], flt['a_iir']
    t = np.arange(0, T_TOTAL, 1.0 / FS)
    n_len = len(t)
    rng = np.random.default_rng(SEED)
    s_interf = A1_SIG * np.sin(2 * np.pi * F1_SIG * t)      # завада в смузі затримки
    s_useful = A2_SIG * np.sin(2 * np.pi * F2_SIG * t)      # корисна складова в смузі пропускання
    s_noise = rng.normal(0.0, SIGMA, n_len)
    s_input = s_interf + s_useful + s_noise

    y_fir = signal.lfilter(fir, 1.0, s_input)
    y_iir = signal.lfilter(b_iir, a_iir, s_input)
    delay = (N_FIR - 1) // 2
    y_fir_aligned = np.full(n_len, np.nan)                 # компенсація затримки КІХ без циклічного зсуву
    y_fir_aligned[: n_len - delay] = y_fir[delay:]

    f_axis, m_in = magnitude_spectrum(s_input, FS)
    _, m_fir = magnitude_spectrum(y_fir, FS)
    _, m_iir = magnitude_spectrum(y_iir, FS)
    k1 = int(np.argmin(np.abs(f_axis - F1_SIG)))
    k2 = int(np.argmin(np.abs(f_axis - F2_SIG)))

    # Лінійність: кожну складову фільтруємо окремо для оцінки потужностей на виході
    comp = {}
    for name, (b, a) in (("fir", (fir, [1.0])), ("iir", (b_iir, a_iir))):
        comp[name] = dict(useful=power(signal.lfilter(b, a, s_useful)),
                          interf=power(signal.lfilter(b, a, s_interf)),
                          noise=power(signal.lfilter(b, a, s_noise)))
    p_useful_in, p_interf_in, p_noise_in = power(s_useful), power(s_interf), power(s_noise)
    sinr_in = 10 * np.log10(p_useful_in / (p_interf_in + p_noise_in))
    sinr = {k: 10 * np.log10(v['useful'] / (v['interf'] + v['noise'])) for k, v in comp.items()}

    print("=" * 100)
    print("ФІЛЬТРАЦІЯ ЗАШУМЛЕНОГО СИГНАЛУ")
    print("=" * 100)
    print(f"Сигнал: A1 = {A1_SIG} В, f1 = {F1_SIG:.0f} Гц (завада); A2 = {A2_SIG} В, f2 = {F2_SIG:.0f} Гц "
          f"(корисна); σ = {SIGMA} В; N = {n_len} відліків, Δf = {FS / n_len:.1f} Гц "
          f"(f1, f2 - бін {k1} та {k2}, кратні сітці)")
    print()
    print(f"{'':<14} | {'A(300 Гц), В':>12} | {'A(850 Гц), В':>12} | {'Придушення 300 Гц, дБ':>21} | "
          f"{'Збереження 850 Гц, %':>21}")
    rows = [("Вхід", m_in[k1], m_in[k2])]
    print(f"{'Вхід':<14} | {m_in[k1]:12.4f} | {m_in[k2]:12.4f} | {'—':>21} | {'—':>21}")
    summary = {}
    for name, m in (("Після КІХ", m_fir), ("Після НІХ", m_iir)):
        sup = 20 * np.log10(m[k1] / m_in[k1])
        keep = m[k2] / m_in[k2] * 100
        rows.append((name, m[k1], m[k2]))
        summary[name] = dict(a1=m[k1], a2=m[k2], sup=sup, keep=keep)
        print(f"{name:<14} | {m[k1]:12.4f} | {m[k2]:12.4f} | {sup:21.1f} | {keep:21.1f}")
    print()
    print(f"Потужності (n >= {N_SKIP}): вхід: корисна {p_useful_in:.4f}, завада {p_interf_in:.4f}, "
          f"шум {p_noise_in:.4f} В^2 (σ^2 = {SIGMA ** 2:.4f})")
    print(f"{'':<14} | {'корисна, В^2':>12} | {'завада, В^2':>12} | {'шум, В^2':>10} | "
          f"{'шум теор., В^2':>14} | {'SINR, дБ':>9}")
    print(f"{'Вхід':<14} | {p_useful_in:12.4f} | {p_interf_in:12.4f} | {p_noise_in:10.4f} | "
          f"{SIGMA ** 2:14.4f} | {sinr_in:9.2f}")
    for name, key, gain in (("Після КІХ", "fir", flt['noise_gain_fir']), ("Після НІХ", "iir", flt['noise_gain_iir'])):
        c = comp[key]
        print(f"{name:<14} | {c['useful']:12.4f} | {c['interf']:12.6f} | {c['noise']:10.4f} | "
              f"{SIGMA ** 2 * gain:14.4f} | {sinr[key]:9.2f}")
    print(f"Виграш за SINR: КІХ {sinr['fir'] - sinr_in:+.2f} дБ, НІХ {sinr['iir'] - sinr_in:+.2f} дБ")

    # Із чого складається залишок на 300 Гц: кожна складова фільтрується окремо (лінійність)
    print(f"Залишок на {F1_SIG:.0f} Гц після фільтра, амплітуда у біні {k1}, В "
          f"(теоретично A1·|H(f1)|: КІХ {A1_SIG * 10 ** (gain_at(flt['w'], flt['h_fir'], F1_SIG) / 20):.4f}, "
          f"НІХ {A1_SIG * 10 ** (gain_at(flt['w'], flt['h_iir'], F1_SIG) / 20):.4f})")
    print(f"{'':<14} | {'завада':>8} | {'корисна':>8} | {'шум':>8} | {'сума':>8}")
    for name, (b, a) in (("Після КІХ", (fir, [1.0])), ("Після НІХ", (b_iir, a_iir))):
        parts = [magnitude_spectrum(signal.lfilter(b, a, x), FS)[1][k1] for x in (s_interf, s_useful, s_noise)]
        total = magnitude_spectrum(signal.lfilter(b, a, s_input), FS)[1][k1]
        print(f"{name:<14} | {parts[0]:8.4f} | {parts[1]:8.4f} | {parts[2]:8.4f} | {total:8.4f}")
    print("=" * 100 + "\n")

    # Рисунок: осцилограми та спектри
    ms = t * 1000
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    ax = axes[0, 0]
    ax.plot(ms, s_input, color="gray", alpha=0.7, lw=1.0, label="Вхідний зашумлений сигнал")
    ax.plot(ms, s_useful, "k-", lw=1.6, label=f"Корисна складова ({F2_SIG:.0f} Гц)")
    ax.set_title("Вхідний сигнал до фільтрації")
    ax.set_xlabel("Час, мс")
    ax.set_ylabel("Амплітуда, В")
    ax.set_xlim(0, 15)
    ax.set_ylim(-4.5, 6.0)
    ax.grid(True)
    ax.legend(loc="upper right")
    ax = axes[0, 1]
    ax.plot(ms, s_useful, "k--", lw=1.4, label="Еталонна корисна складова")
    ax.plot(ms, y_fir_aligned, "b-", lw=1.5, label="КІХ (затримку вирівняно)")
    ax.plot(ms, y_iir, "r-", lw=1.3, alpha=0.8, label="НІХ (Баттерворт)")
    ax.set_title("Результат фільтрації у часовій області")
    ax.set_xlabel("Час, мс")
    ax.set_ylabel("Амплітуда, В")
    ax.set_xlim(0, 15)
    ax.set_ylim(-2.8, 3.8)
    ax.grid(True)
    ax.legend(loc="upper right")
    ax = axes[1, 0]
    ax.vlines(f_axis, 0, m_in, colors="k", lw=0.9)
    ax.axvspan(FC1, FC2, color="g", alpha=0.12, label=f"Смуга пропускання {FC1:.0f}...{FC2:.0f} Гц")
    ax.set_title(f"Амплітудний спектр вхідного сигналу (піки {F1_SIG:.0f} Гц та {F2_SIG:.0f} Гц)")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Амплітуда, В")
    ax.set_xlim(0, FS / 2)
    ax.grid(True)
    ax.legend(loc="upper right")
    ax = axes[1, 1]
    ax.plot(f_axis, m_fir, "b-", lw=1.5, label="Спектр після КІХ-фільтра")
    ax.plot(f_axis, m_iir, "r--", lw=1.3, label="Спектр після НІХ-фільтра")
    ax.axvspan(FC1, FC2, color="g", alpha=0.12)
    ax.set_title(f"Амплітудний спектр після фільтрації (завада {F1_SIG:.0f} Гц придушена)")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Амплітуда, В")
    ax.set_xlim(0, FS / 2)
    ax.grid(True)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "signal_filtering_results.png", dpi=200)
    return summary, sinr, sinr_in


# ----------------------------------------------------------------------------
# ГОЛОВНА ПРОГРАМА
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ЛР4: цифрові фільтри та z-площина (варіант 19)")
    parser.add_argument("--show", action="store_true", help="показати вікна з рисунками")
    args = parser.parse_args()

    study_stability()
    flt = study_filters()
    study_filtering(flt)
    print("Роботу виконано. Рисунки збережено у каталозі figures/.")
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
