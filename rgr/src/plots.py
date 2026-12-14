# -*- coding: utf-8 -*-
"""Модуль 5. Побудова рисунків та аркушів графічної частини (Matplotlib)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
    "mathtext.fontset": "stix",
})
COL = {"none": "#7f7f7f", "rpdf": "#1f77b4", "tpdf": "#d62728", "shaped": "#2ca02c"}
NAME = {"none": "без дизеру", "rpdf": "RPDF", "tpdf": "TPDF", "shaped": "TPDF + формування шуму"}
W = 6.6  # ширина рисунка в записці, дюйми


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def db(a, floor=1e-9):
    return 20 * np.log10(np.maximum(a, floor))


# ---------------------------------------------------------------------------
# Розділ 1
# ---------------------------------------------------------------------------

def fig_scheme(path):
    fig, ax = plt.subplots(figsize=(W, 2.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 28); ax.axis("off")
    boxes = ["Аналоговий\nсигнал s(t)\n+ шум v(t)", "Антиаліасин-\nговий ФНЧ", "Дискретиза-\nція\nfs = 48 кГц",
             "Дизер d[n]\n(RPDF, TPDF)", "Квантувач\nN = 3…8 біт", "Цифровий\nФНЧ\n(КІХ, НІХ)"]
    step, wb = 16.2, 13.4
    for i, txt in enumerate(boxes):
        x = 0.6 + i * step
        ax.add_patch(FancyBboxPatch((x, 11), wb, 13, boxstyle="round,pad=0.25", fc="#eef3fb", ec="#33527a", lw=1))
        ax.text(x + wb / 2, 17.5, txt, ha="center", va="center", fontsize=7.4)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + wb + 0.5, 17.5), (x + step - 0.2, 17.5), arrowstyle="-|>", mutation_scale=8, color="#33527a"))
    ax.text(50, 4.5, "метрики: SNR, SNR у смузі 0…4 кГц, SFDR, THD  →  вибір методу дизеризації", ha="center", fontsize=8.5, style="italic")
    save(fig, path)


def fig_aliasing(al, path):
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.7))
    ax[0].plot(al["t_fine"] * 1e3, al["x_fine"], color="#aaaaaa", lw=1, label="x(t), 5 кГц")
    ax[0].plot(al["t"] * 1e3, al["x"], "o", color="#d62728", ms=4, label="відліки, fs = 8 кГц")
    tt = al["t_fine"]
    ax[0].plot(tt * 1e3, -np.sin(2 * np.pi * al["f_alias"] * tt), "--", color="#1f77b4", lw=1, label="аліас, 3 кГц")
    ax[0].set_xlabel("t, мс"); ax[0].set_ylabel("x, В"); ax[0].legend(fontsize=7, loc="upper right")
    ax[0].set_xlim(0, 2)
    ax[1].plot(al["f"], db(al["a"]), color="#1f77b4")
    ax[1].axvline(5000, color="#999", ls=":"); ax[1].axvline(al["f_alias"], color="#d62728", ls="--")
    ax[1].set_xlabel("f, Гц"); ax[1].set_ylabel("|X(f)|, дБ"); ax[1].set_ylim(-120, 5)
    ax[1].annotate(f"{al['f_peak']:.0f} Гц", (al["f_peak"], 0), (al["f_peak"] + 250, -25), fontsize=8, arrowprops=dict(arrowstyle="->"))
    fig.tight_layout(); save(fig, path)


def fig_quant(t, s, out, bits, path):
    fig, ax = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True)
    n = int(0.004 * 48000)
    ax[0].plot(t[:n] * 1e3, s[:n], color="#444", lw=1.2, label="s(t)")
    ax[0].step(t[:n] * 1e3, out[bits]["q"][:n], where="mid", color="#d62728", lw=1, label=f"{bits}-бітне квантування")
    ax[0].set_ylabel("U, В"); ax[0].legend(fontsize=8, ncol=2)
    for b, c in zip((3, bits, 8), ("#2ca02c", "#d62728", "#1f77b4")):
        ax[1].plot(t[:n] * 1e3, out[b]["e"][:n], color=c, lw=0.9, label=f"N = {b}, Δ = {out[b]['delta']*1e3:.1f} мВ")
    ax[1].set_xlabel("t, мс"); ax[1].set_ylabel("e = q − s, В"); ax[1].legend(fontsize=7.5, ncol=3, loc="lower center")
    fig.tight_layout(); save(fig, path)


def fig_dither_spectra(t, s, res, cfg, bits, path):
    fig, ax = plt.subplots(2, 2, figsize=(W, 4.8), sharex=True, sharey=True)
    from src.audio_dither import amplitude_spectrum
    for a, k in zip(ax.ravel(), cfg.DITHER_METHODS):
        f, A = amplitude_spectrum(res[k]["q"], cfg.FS, "blackman")
        a.plot(f / 1e3, db(A), color=COL[k], lw=0.5)
        a.set_title(f"{NAME[k]}: SFDR = {res[k]['sfdr']:.1f} дБ", fontsize=8.5)
        a.set_xlim(0, 12); a.set_ylim(-120, 0)
        a.axvline(cfg.BAND_HZ / 1e3, color="#555", ls=":", lw=0.8)
    for a in ax[1]: a.set_xlabel("f, кГц")
    for a in ax[:, 0]: a.set_ylabel("|Q(f)|, дБ")
    fig.tight_layout(); save(fig, path)


def fig_windows(win, cfg, path):
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
    for w, c in zip(("rect", "hann", "hamming", "blackman"), ("#7f7f7f", "#1f77b4", "#d62728", "#2ca02c")):
        d = win[w]
        k = np.argmax(d["clean_a"]); sel = slice(max(k - 60, 0), k + 61)
        ax[0].plot(d["clean_f"][sel], db(d["clean_a"][sel] / d["clean_a"][k]), color=c, lw=1, label=w)
        ax[1].plot(d["f"] / 1e3, db(d["a"]), color=c, lw=0.5, alpha=0.8, label=w)
    ax[0].set_xlabel("f, Гц"); ax[0].set_ylabel("відносно піка, дБ"); ax[0].set_ylim(-140, 3); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("f, кГц"); ax[1].set_ylabel("|Q(f)|, дБ"); ax[1].set_xlim(0, 6); ax[1].set_ylim(-120, 0)
    fig.tight_layout(); save(fig, path)


def fig_sublsb(sub, cfg, path):
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.6), sharey=False)
    n = 400
    ax[0].plot(sub["t"][:n] * 1e3, sub["s"][:n] * 1e3, color="#444", label="s(t)")
    ax[0].step(sub["t"][:n] * 1e3, sub["none"]["q"][:n] * 1e3, color="#7f7f7f", where="mid", label="без дизеру")
    ax[0].step(sub["t"][:n] * 1e3, sub["tpdf"]["q"][:n] * 1e3, color="#d62728", lw=0.7, where="mid", label="TPDF")
    ax[0].set_xlabel("t, мс"); ax[0].set_ylabel("U, мВ"); ax[0].legend(fontsize=6.5)
    for a, k in zip(ax[1:], ("none", "tpdf")):
        a.plot(sub[k]["f"] / 1e3, db(sub[k]["a"] / sub["amp_in"]), color=COL[k], lw=0.5)
        a.set_xlim(0, 4); a.set_ylim(-80, 20); a.set_xlabel("f, кГц")
        a.axvline(cfg.F_SUBLSB / 1e3, color="#555", ls=":", lw=0.8)
        a.set_title(NAME[k], fontsize=8.5)
    ax[1].text(2.0, -30, "q[n] ≡ 0:\nтон зник", ha="center", fontsize=9, color="#7f7f7f")
    ax[1].set_ylabel("відносно A, дБ")
    fig.tight_layout(); save(fig, path)


def fig_vs_bits(vb, cfg, quant, path):
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
    for k in cfg.DITHER_METHODS:
        ax[0].plot(cfg.BITS_SWEEP, vb[k]["snr_band"], "o-", color=COL[k], ms=3.5, lw=1, label=NAME[k])
        ax[1].plot(cfg.BITS_SWEEP, vb[k]["sfdr"], "o-", color=COL[k], ms=3.5, lw=1, label=NAME[k])
    ax[0].plot(cfg.BITS_SWEEP, [quant[b]["snr_theory_sig"] + 10 * np.log10(cfg.FS / 2 / cfg.BAND_HZ) for b in cfg.BITS_SWEEP], "k--", lw=0.8, label="теорія Δ²/12 + 10lg(OSR)")
    ax[0].set_xlabel("розрядність N, біт"); ax[0].set_ylabel("SNR у смузі 0…4 кГц, дБ"); ax[0].legend(fontsize=6.5)
    ax[1].set_xlabel("розрядність N, біт"); ax[1].set_ylabel("SFDR, дБ")
    fig.tight_layout(); save(fig, path)


def fig_zplane(z_iir, p_iir, b_fir, path):
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.1))
    zf = np.roots(b_fir)
    for a, (z, p, ttl) in zip(ax, ((z_iir, p_iir, "НІХ Баттерворта, порядок 4"), (zf, np.array([]), "КІХ, 129 відліків"))):
        a.add_patch(Circle((0, 0), 1, fill=False, color="#555", lw=0.8))
        a.plot(np.real(z), np.imag(z), "o", mfc="none", color="#1f77b4", ms=5 if len(z) < 20 else 3)
        if len(p): a.plot(np.real(p), np.imag(p), "x", color="#d62728", ms=7, mew=1.6)
        a.set_aspect("equal"); a.set_xlim(-1.6, 1.6); a.set_ylim(-1.6, 1.6); a.set_title(ttl, fontsize=9)
        a.set_xlabel("Re z"); a.set_ylabel("Im z"); a.axhline(0, color="#aaa", lw=0.5); a.axvline(0, color="#aaa", lw=0.5)
    fig.tight_layout(); save(fig, path)


def fig_freqresp(fr_fir, fr_iir, cfg, path):
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.7))
    for fr, c, n in ((fr_fir, "#d62728", "КІХ"), (fr_iir, "#1f77b4", "НІХ")):
        f, m, ph, gd = fr
        ax[0].plot(f / 1e3, m, color=c, lw=1, label=n)
        ax[1].plot(f / 1e3, ph, color=c, lw=1)
        ax[2].plot(f / 1e3, gd, color=c, lw=1)
    ax[0].set_ylim(-100, 5); ax[0].set_ylabel("|H|, дБ"); ax[0].legend(fontsize=7)
    ax[1].set_ylabel("φ, рад"); ax[2].set_ylabel("τг, відліків"); ax[2].set_ylim(0, 80)
    for a in ax:
        a.set_xlabel("f, кГц"); a.axvline(cfg.FC / 1e3, color="#555", ls=":", lw=0.8)
    fig.tight_layout(); save(fig, path)


def fig_filtering(spec, cfg, path):
    from src.audio_dither import amplitude_spectrum
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True)
    for a, key, ttl in zip(ax, ("fir", "iir"), ("КІХ-фільтр", "НІХ-фільтр")):
        f, A = amplitude_spectrum(spec["q"], cfg.FS, "blackman"); a.plot(f / 1e3, db(A), color="#bbbbbb", lw=0.5, label="до фільтра")
        f, A = amplitude_spectrum(spec[key], cfg.FS, "blackman"); a.plot(f / 1e3, db(A), color="#d62728" if key == "fir" else "#1f77b4", lw=0.5, label="після фільтра")
        a.set_xlim(0, 24); a.set_ylim(-120, 0); a.set_xlabel("f, кГц"); a.set_title(ttl, fontsize=9); a.legend(fontsize=7, loc="upper right")
    ax[0].set_ylabel("|Y(f)|, дБ")
    fig.tight_layout(); save(fig, path)


# ---------------------------------------------------------------------------
# Розділ 2
# ---------------------------------------------------------------------------

def _show(a, img, ttl=None, cmap="gray"):
    a.imshow(img, cmap=cmap, vmin=0, vmax=255 if img.ndim == 2 else None); a.axis("off")
    if ttl: a.set_title(ttl, fontsize=8)


def overlay_mask(gray, mask, color=(1, 0, 0), alpha=0.45):
    rgb = np.dstack([gray] * 3).astype(float) / 255.0
    m = mask > 0
    rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(color)
    return rgb


def fig_phantom(img, masks, path):
    import cv2
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    _show(ax[0], img, "а) томограма (фантом)")
    _show(ax[1], overlay_mask(img, masks["hem"]), "б) істинна маска крововиливу")
    h = np.bincount(img.ravel(), minlength=256)
    ax[2].semilogy(h + 1, color="#444", lw=0.8); ax[2].set_xlabel("рівень яскравості"); ax[2].set_ylabel("кількість пікселів")
    ax[2].set_title("в) гістограма", fontsize=8)
    fig.tight_layout(); save(fig, path)


def fig_channels(chs, path):
    fig, ax = plt.subplots(2, 4, figsize=(W, 3.5))
    items = [("R", "R"), ("G", "G"), ("B", "B"), ("V", "V (HSV)"), ("H", "H (HSV)"), ("S", "S (HSV)"), ("L", "L (CIELab)"), ("a", "a (CIELab)")]
    for a, (k, t) in zip(ax.ravel(), items):
        _show(a, chs[k], t)
    fig.tight_layout(); save(fig, path)


def fig_pseudo(bgr, path):
    fig, ax = plt.subplots(figsize=(W * 0.5, 2.6))
    ax.imshow(bgr[..., ::-1]); ax.axis("off"); save(fig, path)


def fig_lut(gamma_imgs, win_img, lut_win, gammas, gamma_luts, base, path):
    fig = plt.figure(figsize=(W, 4.6))
    gs = fig.add_gridspec(2, 4)
    a = fig.add_subplot(gs[0, :2]); x = np.arange(256)
    for g, l in zip(gammas, gamma_luts): a.plot(x, l, lw=1.1, label=f"γ = {g}")
    a.plot(x, lut_win, "k--", lw=1, label="лінійне вікно"); a.set_xlabel("вхід"); a.set_ylabel("вихід"); a.legend(fontsize=7); a.set_aspect("equal")
    a2 = fig.add_subplot(gs[0, 2]); _show(a2, base, "оригінал")
    a3 = fig.add_subplot(gs[0, 3]); _show(a3, win_img, "вікно 60…200")
    for i, (g, im) in enumerate(zip(gammas, gamma_imgs)):
        a4 = fig.add_subplot(gs[1, i]); _show(a4, im, f"γ = {g}")
    fig.tight_layout(); save(fig, path)


def fig_equalize(img, eq, lut_eq, path):
    from src.image_pipeline import histogram, cdf_of
    fig, ax = plt.subplots(2, 3, figsize=(W, 4.0))
    _show(ax[0, 0], img, "оригінал"); _show(ax[1, 0], eq, "після еквалізації")
    for r, im in enumerate((img, eq)):
        ax[r, 1].bar(np.arange(256), histogram(im), width=1.0, color="#444"); ax[r, 1].set_yscale("log"); ax[r, 1].set_xlabel("рівень"); ax[r, 1].set_ylabel("кількість")
        ax[r, 2].plot(cdf_of(im), color="#d62728"); ax[r, 2].set_xlabel("рівень"); ax[r, 2].set_ylabel("CDF")
    fig.tight_layout(); save(fig, path)


def fig_denoise(den, clean, path):
    names = ["Без фільтра", "Box", "Gauss", "Median", "Bilateral"]
    fig, ax = plt.subplots(2, 5, figsize=(W, 3.0))
    crop = (slice(130, 260), slice(270, 400))
    for r, (nm, rows) in enumerate(den.items()):
        for c, k in enumerate(names):
            _show(ax[r, c], rows[k]["img"][crop], f"{k}\n{rows[k]['psnr']:.1f} дБ")
    fig.tight_layout(); save(fig, path)


def fig_psnr_bars(den, path):
    names = ["Без фільтра", "Box", "Gauss", "Median", "Bilateral"]
    fig, ax = plt.subplots(figsize=(W, 2.6)); w = 0.38
    for i, (nm, rows) in enumerate(den.items()):
        v = [rows[k]["psnr"] for k in names]
        b = ax.bar(np.arange(len(names)) + (i - 0.5) * w, v, w, label=nm, color=("#1f77b4", "#d62728")[i])
        for r, x in zip(b, v): ax.text(r.get_x() + r.get_width() / 2, x + 0.3, f"{x:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names); ax.set_ylabel("PSNR, дБ"); ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(15, 38); fig.tight_layout(); save(fig, path)


def fig_fft(fft, noisy, path):
    fig, ax = plt.subplots(2, 3, figsize=(W, 4.2))
    _show(ax[0, 0], noisy, "зображення з шумом")
    ax[0, 1].imshow(np.log1p(np.abs(fft["F"])), cmap="magma"); ax[0, 1].axis("off"); ax[0, 1].set_title("log(1+|F|), спектр", fontsize=8)
    ax[0, 2].imshow(fft["lp"], cmap="gray"); ax[0, 2].axis("off"); ax[0, 2].set_title(f"маска ФНЧ", fontsize=8)
    _show(ax[1, 0], fft["lp_img"], f"після ФНЧ, PSNR = {fft['psnr_lp']:.1f} дБ")
    ax[1, 1].imshow(fft["hp"], cmap="gray"); ax[1, 1].axis("off"); ax[1, 1].set_title("маска ФВЧ", fontsize=8)
    _show(ax[1, 2], fft["hp_img"], "після ФВЧ (виділення країв, ×4)")
    fig.tight_layout(); save(fig, path)


def fig_homography(photo, src_pts, rect, img, sens, path):
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1.25, 1, 1.15]})
    ax[0].imshow(photo, cmap="gray", vmin=0, vmax=255); ax[0].axis("off")
    p = np.array(src_pts + [src_pts[0]]); ax[0].plot(p[:, 0], p[:, 1], "-o", color="#ffd400", ms=3.5, lw=1)
    for i, (x, y) in enumerate(src_pts): ax[0].text(x + 10, y - 8, str(i + 1), color="#ffd400", fontsize=8, weight="bold")
    ax[0].set_title("а) фото плівки", fontsize=8)
    _show(ax[1], rect, "б) після випрямлення")
    ax[2].errorbar(sens["sigma"], sens["psnr_mean"], yerr=sens["psnr_std"], fmt="o-", color="#d62728", ms=4, lw=1, capsize=2)
    ax[2].set_xlabel("σ похибки вибору точок, px"); ax[2].set_ylabel("PSNR відносно оригіналу, дБ"); ax[2].set_title("в) чутливість", fontsize=8)
    fig.tight_layout(); save(fig, path)


def fig_otsu(img, seg, masks, path):
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    h = np.bincount(seg["filtered"][seg["roi"]].ravel(), minlength=256)
    ax[0].bar(np.arange(256), h, width=1, color="#777")
    for t, c, l in ((seg["t1"], "#1f77b4", f"t1 = {seg['t1']}"), (seg["t2"], "#d62728", f"t2 = {seg['t2']}")): ax[0].axvline(t, color=c, lw=1.4, label=l)
    ax[0].set_xlim(0, 220); ax[0].set_xlabel("рівень (усередині черепа)"); ax[0].set_ylabel("пікселів"); ax[0].legend(fontsize=8)
    _show(ax[1], overlay_mask(img, seg["raw"], (1, 0.8, 0)), "поріг t2")
    _show(ax[2], overlay_mask(img, seg["mask"], (1, 0, 0)), "після морфології")
    fig.tight_layout(); save(fig, path)


def fig_morph(seg, gt, path):
    fig, ax = plt.subplots(1, 4, figsize=(W, 1.9))
    for a, (k, t) in zip(ax, (("raw", "поріг"), ("opened", "відкриття"), ("closed", "закриття"), ("mask", "+ фільтр площі"))):
        _show(a, (seg[k] * 255).astype(np.uint8)[110:300, 230:420] if False else (seg[k] * 255).astype(np.uint8)[100:290, 230:430], t)
    fig.tight_layout(); save(fig, path)


def fig_edges(win_img, roi, edges, gt, path):
    from src.image_pipeline import boundary_of
    fig, ax = plt.subplots(1, 4, figsize=(W, 1.95))
    crop = (slice(90, 300), slice(230, 440))
    _show(ax[0], win_img[crop], "вхід (вікно + білат.)")
    g = boundary_of(gt)
    for a, (k, e) in zip(ax[1:], edges.items()):
        rgb = np.dstack([win_img] * 3).astype(float) / 255.0 * 0.55
        rgb[(e > 0)] = (1, 0.15, 0.15)
        rgb[g & ~(e > 0)] = (0.2, 0.9, 0.2)
        a.imshow(rgb[crop]); a.axis("off"); a.set_title(k, fontsize=8)
    fig.tight_layout(); save(fig, path)


def fig_canny_sweep(sweep, cfg, path):
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.7))
    hi = [r["high"] for r in sweep]
    ax[0].plot(hi, [r["precision"] for r in sweep], "o-", color="#1f77b4", ms=3.5, lw=1, label="точність")
    ax[0].plot(hi, [r["recall"] for r in sweep], "s-", color="#2ca02c", ms=3.5, lw=1, label="повнота")
    ax[0].plot(hi, [r["f1"] for r in sweep], "^-", color="#d62728", ms=3.5, lw=1, label="F1")
    ax[0].axvline(cfg.CANNY_HIGH, color="#555", ls=":"); ax[0].set_xlabel("верхній поріг Кенні (нижній = high/3)"); ax[0].legend(fontsize=7)
    ax[1].plot(hi, [r["n_roi"] for r in sweep], "o-", color="#444", ms=3.5, lw=1); ax[1].set_yscale("log")
    ax[1].axvline(cfg.CANNY_HIGH, color="#555", ls=":"); ax[1].set_xlabel("верхній поріг Кенні"); ax[1].set_ylabel("пікселів контуру в черепі")
    fig.tight_layout(); save(fig, path)
