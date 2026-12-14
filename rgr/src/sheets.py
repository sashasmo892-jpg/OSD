# -*- coding: utf-8 -*-
"""Модуль 6. Аркуші графічної частини (дашборди Matplotlib, формат A3 ландшафт)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import plots as P
from .audio_dither import amplitude_spectrum

A3 = (16.5, 11.7)


def _title(fig, text, sub):
    fig.suptitle(text, fontsize=15, weight="bold", y=0.985)
    fig.text(0.5, 0.945, sub, ha="center", fontsize=10, style="italic")


def sheet1(C, path):
    cfg = C["cfg"]; res = C["res"]; t = C["t"]
    fig = plt.figure(figsize=A3)
    gs = fig.add_gridspec(3, 4, hspace=0.45, wspace=0.32, left=0.05, right=0.985, top=0.9, bottom=0.06)
    _title(fig, "Аркуш 1. Дизеризація при низькорозрядному квантуванні та цифрова фільтрація",
           f"fs = {cfg.FS/1e3:.0f} кГц, N = {cfg.BITS_MAIN} біти, f1 = {cfg.F1:.0f} Гц, f2 = {cfg.F2:.0f} Гц, смуга 0…{cfg.BAND_HZ/1e3:.0f} кГц")
    n = int(0.004 * cfg.FS)
    a = fig.add_subplot(gs[0, 0:2]); a.plot(t[:n] * 1e3, C["s"][:n], color="#444", lw=1.2, label="s(t)")
    a.step(t[:n] * 1e3, res["none"]["q"][:n], where="mid", color=P.COL["none"], lw=1, label="без дизеру")
    a.step(t[:n] * 1e3, res["tpdf"]["q"][:n], where="mid", color=P.COL["tpdf"], lw=0.8, label="TPDF")
    a.set_xlabel("t, мс"); a.set_ylabel("U, В"); a.set_title("Квантування 4-бітне", fontsize=10); a.legend(fontsize=8)
    for i, k in enumerate(("none", "tpdf")):
        a = fig.add_subplot(gs[0, 2 + i]); f, A = amplitude_spectrum(res[k]["q"], cfg.FS, "blackman")
        a.plot(f / 1e3, P.db(A), color=P.COL[k], lw=0.5); a.set_xlim(0, 12); a.set_ylim(-120, 0)
        a.set_title(f"{P.NAME[k]}, SFDR = {res[k]['sfdr']:.1f} дБ", fontsize=10); a.set_xlabel("f, кГц"); a.set_ylabel("дБ")
    a = fig.add_subplot(gs[1, 0])
    for k in cfg.DITHER_METHODS: a.plot(cfg.BITS_SWEEP, C["vb"][k]["snr_band"], "o-", color=P.COL[k], ms=3, label=P.NAME[k])
    a.set_xlabel("N, біт"); a.set_ylabel("SNR у смузі, дБ"); a.legend(fontsize=7); a.set_title("SNR у смузі 0…4 кГц", fontsize=10)
    a = fig.add_subplot(gs[1, 1])
    for k in cfg.DITHER_METHODS: a.plot(cfg.BITS_SWEEP, C["vb"][k]["sfdr"], "o-", color=P.COL[k], ms=3)
    a.set_xlabel("N, біт"); a.set_ylabel("SFDR, дБ"); a.set_title("SFDR", fontsize=10)
    a = fig.add_subplot(gs[1, 2]); sub = C["sub"]
    for k in ("none", "tpdf"):
        a.plot(sub[k]["f"] / 1e3, P.db(sub[k]["a"] / sub["amp_in"]), color=P.COL[k], lw=0.5, label=P.NAME[k])
    a.set_xlim(0, 4); a.set_ylim(-80, 20); a.set_xlabel("f, кГц"); a.text(2.0, -10, "без дизеру: q[n] ≡ 0", ha="center", fontsize=9, color="#7f7f7f"); a.set_title("Тон 0,35Δ", fontsize=10); a.legend(fontsize=7)
    a = fig.add_subplot(gs[1, 3])
    for w, c in zip(("rect", "hann", "hamming", "blackman"), ("#7f7f7f", "#1f77b4", "#d62728", "#2ca02c")):
        d = C["win"][w]; k = np.argmax(d["clean_a"]); sel = slice(max(k - 60, 0), k + 61)
        a.plot(d["clean_f"][sel], P.db(d["clean_a"][sel] / d["clean_a"][k]), color=c, lw=1, label=w)
    a.set_ylim(-140, 3); a.set_xlabel("f, Гц"); a.set_title("Вікна: спектр чистого тону", fontsize=10); a.legend(fontsize=7)
    a = fig.add_subplot(gs[2, 0]); a.set_aspect("equal")
    from matplotlib.patches import Circle
    a.add_patch(Circle((0, 0), 1, fill=False, color="#555")); z, p = C["z_iir"], C["p_iir"]
    a.plot(z.real, z.imag, "o", mfc="none", color="#1f77b4"); a.plot(p.real, p.imag, "x", color="#d62728", ms=7, mew=1.6)
    a.set_xlim(-1.6, 1.6); a.set_ylim(-1.6, 1.6); a.set_title("Нулі й полюси НІХ", fontsize=10)
    a = fig.add_subplot(gs[2, 1])
    for fr, c, nme in ((C["fr_fir"], "#d62728", "КІХ"), (C["fr_iir"], "#1f77b4", "НІХ")): a.plot(fr[0] / 1e3, fr[1], color=c, label=nme)
    a.set_ylim(-100, 5); a.set_xlabel("f, кГц"); a.set_ylabel("|H|, дБ"); a.legend(fontsize=8); a.set_title("АЧХ", fontsize=10)
    a = fig.add_subplot(gs[2, 2:4]); a.axis("off")
    rows = [["Метод", "SNR, дБ", "SNR смуга, дБ", "SFDR, дБ"]] + [[P.NAME[k], f"{res[k]['snr']:.1f}", f"{res[k]['snr_band']:.1f}", f"{res[k]['sfdr']:.1f}"] for k in cfg.DITHER_METHODS]
    tb = a.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center"); tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.8)
    a.set_title("Підсумкові метрики (N = 4)", fontsize=10)
    fig.savefig(path, facecolor="white", dpi=150); plt.close(fig)


def sheet2(C, path):
    cfg = C["cfg"]; img = C["img"]
    fig = plt.figure(figsize=A3)
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.18, left=0.03, right=0.985, top=0.9, bottom=0.05)
    _title(fig, "Аркуш 2. Попередня обробка томограми: колірні простори, амплітудні перетворення, фільтрація",
           "псевдоколір, HSV/CIELab, гамма-корекція, еквалізація, MSE/PSNR, 2D-ШПФ")
    def put(i, j, im, ttl, cmap="gray"):
        a = fig.add_subplot(gs[i, j]); a.imshow(im, cmap=cmap, vmin=0 if im.ndim == 2 else None, vmax=255 if im.ndim == 2 else None); a.axis("off"); a.set_title(ttl, fontsize=10); return a
    put(0, 0, img, "Оригінал"); put(0, 1, C["bgr"][..., ::-1], "Псевдоколір (JET)")
    put(0, 2, C["chs"]["V"], "Канал V (HSV)"); put(0, 3, C["chs"]["L"], "Канал L (CIELab)")
    put(1, 0, C["gamma_imgs"][0], f"γ = {cfg.GAMMAS[0]}"); put(1, 1, C["gamma_imgs"][3], f"γ = {cfg.GAMMAS[3]}")
    put(1, 2, C["win_img"], f"Лінійне вікно {cfg.WIN_LOW}…{cfg.WIN_HIGH}"); put(1, 3, C["eq"], "Еквалізація гістограми")
    d = C["den"]["Гаусів шум"]; s = C["den"]["Імпульсний шум"]
    put(2, 0, d["Без фільтра"]["img"], f"Гаусів шум, PSNR {d['Без фільтра']['psnr']:.1f} дБ")
    put(2, 1, d["Median"]["img"], f"Median, PSNR {d['Median']['psnr']:.1f} дБ")
    put(2, 2, s["Median"]["img"], f"Імп. шум → Median, PSNR {s['Median']['psnr']:.1f} дБ")
    a = fig.add_subplot(gs[2, 3]); names = ["Box", "Gauss", "Median", "Bilateral"]; x = np.arange(4)
    a.bar(x - 0.2, [d[k]["psnr"] for k in names], 0.4, label="гаусів", color="#1f77b4"); a.bar(x + 0.2, [s[k]["psnr"] for k in names], 0.4, label="імпульсний", color="#d62728")
    a.set_xticks(x); a.set_xticklabels(names, fontsize=8); a.set_ylabel("PSNR, дБ"); a.legend(fontsize=8); a.set_ylim(15, 38); a.grid(True, alpha=0.3)
    fig.savefig(path, facecolor="white", dpi=150); plt.close(fig)


def sheet3(C, path):
    cfg = C["cfg"]
    fig = plt.figure(figsize=A3)
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.18, left=0.03, right=0.985, top=0.9, bottom=0.05)
    _title(fig, "Аркуш 3. Виділення контурів крововиливу: Оцу, морфологія, Собель, Шарр, Кенні",
           f"Кенні: пороги {cfg.CANNY_LOW}/{cfg.CANNY_HIGH}, допуск {cfg.TOL_PX} px; фантом синтетичний")
    crop = (slice(90, 300), slice(230, 440)); seg = C["seg"]; img = C["rect"]
    def put(i, j, im, ttl):
        a = fig.add_subplot(gs[i, j]); a.imshow(im, cmap="gray", vmin=0, vmax=255) if im.ndim == 2 else a.imshow(im); a.axis("off"); a.set_title(ttl, fontsize=10)
    put(0, 0, img, "Випрямлена томограма"); put(0, 1, P.overlay_mask(img, seg["raw"], (1, .8, 0)), f"Поріг Оцу t2 = {seg['t2']}")
    put(0, 2, P.overlay_mask(img, seg["mask"]), f"Маска: Dice = {C['dice']:.3f}"); put(0, 3, P.overlay_mask(img, C["gt"], (0, 1, 0)), "Істинна маска")
    from .image_pipeline import boundary_of
    for j, k in enumerate(("Sobel", "Scharr", "Canny")):
        e = C["edges"][k]; rgb = np.dstack([C["win_img"]] * 3).astype(float) / 255 * 0.55
        rgb[e > 0] = (1, .15, .15); rgb[boundary_of(C["gt"]) & ~(e > 0)] = (.2, .9, .2)
        m = C["edge_m"][k]; put(1, j, rgb[crop], f"{k}: P = {m['precision']:.2f}, R = {m['recall']:.2f}, F1 = {m['f1']:.2f}")
    a = fig.add_subplot(gs[1, 3]); hi = [r["high"] for r in C["sweep"]]
    a.plot(hi, [r["precision"] for r in C["sweep"]], "o-", label="P"); a.plot(hi, [r["recall"] for r in C["sweep"]], "s-", label="R"); a.plot(hi, [r["f1"] for r in C["sweep"]], "^-", label="F1")
    a.axvline(cfg.CANNY_HIGH, color="#555", ls=":"); a.legend(fontsize=8); a.set_xlabel("верхній поріг"); a.set_title("Підбір порогів Кенні", fontsize=10)
    a = fig.add_subplot(gs[2, :]); a.axis("off")
    rows = [[k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}", f"{v['mean_dist']:.2f}", str(v["n_pixels"])] for k, v in C["edge_table"].items()]
    tb = a.table(cellText=rows, colLabels=["Метод", "Точність", "Повнота", "F1", "Середня відстань, px", "Пікселів"], loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.7)
    fig.savefig(path, facecolor="white", dpi=150); plt.close(fig)
