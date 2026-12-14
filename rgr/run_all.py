# -*- coding: utf-8 -*-
"""
Запуск повного експерименту РГР (варіант 19): генерує всі рисунки, аркуші графічної
частини, WAV-файли, зображення фантома та файл metrics.json із числовими результатами.

    python run_all.py
"""
import json
import numpy as np
import cv2
from scipy.io import wavfile

import config as cfg
from src import audio_dither as ad, filters as fl, phantom as ph, image_pipeline as ip, plots as P, sheets as S


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size < 200 else None
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


def main():
    cfg.FIG_DIR.mkdir(exist_ok=True); cfg.AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    F = lambda n: str(cfg.FIG_DIR / n)
    M = {}
    rng = np.random.default_rng(cfg.SEED)

    # ======================= Розділ 1 =======================
    al = ad.study_aliasing(cfg)
    M["aliasing"] = dict(f_tone=cfg.F_ALIAS_TONE, fs=cfg.FS_ALIAS, f_peak=al["f_peak"], f_alias=al["f_alias"])
    t, s, qo = ad.study_quantization(cfg, rng)
    M["quant"] = {b: {k: v for k, v in d.items() if k not in ("q", "e")} for b, d in qo.items()}
    bits = cfg.BITS_MAIN
    tm, sm, res = ad.study_dither_methods(cfg, bits)
    M["dither"] = {k: {kk: vv for kk, vv in d.items() if kk != "q"} for k, d in res.items()}
    win = ad.study_windows(cfg, bits)
    M["windows"] = {w: {k: v for k, v in d.items() if k not in ("f", "a", "clean_f", "clean_a")} for w, d in win.items()}
    sub = ad.study_sublsb(cfg)
    M["sublsb"] = dict(amp_in=sub["amp_in"], delta=sub["delta"],
                       **{k: dict(amp=sub[k]["amp"], nonzero=sub[k]["nonzero"]) for k in ("none", "rpdf", "tpdf")})
    vb = ad.study_dither_vs_bits(cfg)
    M["vs_bits"] = vb

    # Цифрові фільтри
    b_fir, a_fir = fl.design_fir_lowpass(cfg.FC, cfg.FS, cfg.N_FIR, "hamming")
    b_iir, a_iir, z_iir, p_iir, k_iir, sos = fl.design_iir_butter(cfg.FC, cfg.FS, cfg.N_IIR)
    fr_fir = fl.frequency_response(b_fir, a_fir, cfg.FS); fr_iir = fl.frequency_response(b_iir, a_iir, cfg.FS)
    st = fl.stability_report(a_iir)
    probe = [3000.0, 4000.0, 5000.0, 6000.0, 8000.0, 12000.0]
    om_c = fl.prewarp(cfg.FC, cfg.FS)
    M["filters"] = dict(
        fir=dict(taps=int(cfg.N_FIR), delay=(cfg.N_FIR - 1) / 2, atten={int(f): float(v) for f, v in zip(probe, fl.attenuation_at(b_fir, a_fir, cfg.FS, probe))}),
        iir=dict(order=cfg.N_IIR, b=b_iir, a=a_iir, zeros=[[z.real, z.imag] for z in z_iir], poles=[[p.real, p.imag] for p in p_iir],
                 pole_mag=st["mag"], max_pole=st["max_mag"], stable=st["stable"], omega_c=om_c, gain=float(k_iir),
                 gd_dc=float(fr_iir[3][0]), gd_fc=float(np.interp(cfg.FC, fr_iir[0], fr_iir[3])),
                 atten={int(f): float(v) for f, v in zip(probe, fl.attenuation_at(b_iir, a_iir, cfg.FS, probe))},
                 analog_poles=[[p.real, p.imag] for p in fl.analog_butter_poles(cfg.N_IIR, om_c)]))
    clean = cfg.A1 * np.sin(2 * np.pi * cfg.F1 * tm) + cfg.A2 * np.sin(2 * np.pi * cfg.F2 * tm)
    filt = {}
    for k in cfg.DITHER_METHODS:
        q = res[k]["q"]
        y_fir = fl.apply_fir_compensated(b_fir, q); y_iir = fl.apply_iir_zero_phase(sos, q)
        filt[k] = dict(snr_in=ad.snr_db(clean, q, cfg.N_SKIP), snr_fir=ad.snr_db(clean, y_fir, cfg.N_SKIP), snr_iir=ad.snr_db(clean, y_iir, cfg.N_SKIP))
        if k == "tpdf":
            spec = dict(q=q, fir=y_fir, iir=y_iir)
    M["filtering"] = filt

    P.fig_scheme(F("fig_1_1_scheme.png")); P.fig_aliasing(al, F("fig_1_2_aliasing.png"))
    P.fig_quant(t, s, qo, bits, F("fig_1_3_quant.png")); P.fig_dither_spectra(tm, sm, res, cfg, bits, F("fig_1_4_dither_spectra.png"))
    P.fig_sublsb(sub, cfg, F("fig_1_5_sublsb.png")); P.fig_vs_bits(vb, cfg, qo, F("fig_1_6_vs_bits.png"))
    P.fig_windows(win, cfg, F("fig_1_7_windows.png")); P.fig_zplane(z_iir, p_iir, b_fir, F("fig_1_8_zplane.png"))
    P.fig_freqresp(fr_fir, fr_iir, cfg, F("fig_1_9_freqresp.png")); P.fig_filtering(spec, cfg, F("fig_1_10_filtering.png"))

    for k in ("none", "tpdf"):  # WAV для прослуховування (16 біт PCM, амплітуда ±V_FS)
        wavfile.write(str(cfg.AUDIO_DIR / f"signal_{bits}bit_{k}.wav"), int(cfg.FS), np.int16(np.clip(res[k]["q"], -1, 1) * 32767 * 0.9))
    wavfile.write(str(cfg.AUDIO_DIR / "signal_original.wav"), int(cfg.FS), np.int16(np.clip(sm, -1, 1) * 32767 * 0.9))

    # ======================= Розділ 2 =======================
    img, masks = ph.make_phantom(cfg.IMG_SIZE, cfg.HEM_CENTER, cfg.SEED)
    cv2.imwrite(str(cfg.DATA_DIR / "ct_phantom.png"), img); cv2.imwrite(str(cfg.DATA_DIR / "ct_hem_mask.png"), masks["hem"])
    M["phantom"] = dict(stats=ip.region_stats(img, masks), entropy=ip.entropy_bits(img), hem_area=int((masks["hem"] > 0).sum()))
    P.fig_phantom(img, masks, F("fig_2_1_phantom.png"))

    bgr = ip.to_pseudocolor(img); chs = ip.colour_spaces(bgr)
    P.fig_pseudo(bgr, F("fig_2_2a_pseudo.png")); P.fig_channels(chs, F("fig_2_2_channels.png"))
    M["channels"] = {k: dict(mean=float(chs[k].mean()), std=float(chs[k].std())) for k in "RGBHSVLab"}

    gam_luts = [ip.gamma_lut(g) for g in cfg.GAMMAS]; gam_imgs = [ip.apply_lut(img, l) for l in gam_luts]
    lut_win = ip.linear_lut(cfg.WIN_LOW, cfg.WIN_HIGH); win_img = ip.apply_lut(img, lut_win)
    eq, lut_eq = ip.equalize_manual(img)
    eq_cv = cv2.equalizeHist(img)
    P.fig_lut(gam_imgs, win_img, lut_win, cfg.GAMMAS, gam_luts, img, F("fig_2_3_lut.png")); P.fig_equalize(img, eq, lut_eq, F("fig_2_4_equalize.png"))
    amp = {"оригінал": img, "вікно": win_img, "еквалізація": eq}
    amp.update({f"γ={g}": im for g, im in zip(cfg.GAMMAS, gam_imgs)})
    M["amplitude"] = {k: dict(**ip.region_stats(v, masks), entropy=ip.entropy_bits(v)) for k, v in amp.items()}
    M["amplitude"]["eq_vs_cv2_maxdiff"] = int(np.abs(eq.astype(int) - eq_cv.astype(int)).max())

    den = ip.study_denoising(img, cfg, rng)
    M["denoise"] = {n: {k: dict(mse=v["mse"], psnr=v["psnr"]) for k, v in rows.items()} for n, rows in den.items()}
    P.fig_denoise(den, img, F("fig_2_5_denoise.png")); P.fig_psnr_bars(den, F("fig_2_6_psnr.png"))
    noisy = den["Гаусів шум"]["Без фільтра"]["img"]
    fft = ip.study_fft(img, noisy, cfg)
    M["fft"] = dict(mse_lp=fft["mse_lp"], psnr_lp=fft["psnr_lp"], psnr_noisy=fft["psnr_noisy"], energy_kept=fft["energy_kept"])
    P.fig_fft(fft, noisy, F("fig_2_7_fft.png"))

    # Гомографія
    photo, H_true = ph.make_photo(img, cfg.SRC_POINTS, cfg.PHOTO_SIZE)
    rect, H_dlt, H_cv, dst = ip.rectify(photo, cfg.SRC_POINTS, cfg.IMG_SIZE)
    sig = [0, 0.5, 1, 2, 3, 5]; pm, ps = [], []
    for sg in sig:
        vals = []
        for k in range(20 if sg > 0 else 1):
            r2 = np.random.default_rng(cfg.SEED + 100 + k)
            pts = np.array(cfg.SRC_POINTS, float) + r2.normal(0, sg, (4, 2))
            rr, _, _, _ = ip.rectify(photo, pts.tolist(), cfg.IMG_SIZE); vals.append(ip.psnr(img, rr))
        pm.append(float(np.mean(vals))); ps.append(float(np.std(vals)))
    sens = dict(sigma=sig, psnr_mean=pm, psnr_std=ps)
    reproj = ip.apply_h(H_dlt, np.array(cfg.SRC_POINTS, float)) - np.array(dst, float)
    M["homography"] = dict(H_dlt=H_dlt, H_cv=H_cv, max_diff=float(np.abs(H_dlt - H_cv).max()), reproj_err=float(np.abs(reproj).max()),
                           psnr_rect=ip.psnr(img, rect), mse_rect=ip.mse(img, rect), sens=sens, cond=float(np.linalg.cond(H_dlt)))
    P.fig_homography(photo, cfg.SRC_POINTS, rect, img, sens, F("fig_2_8_homography.png"))

    # Сегментація та контури на випрямленій томограмі
    seg = ip.segment_hemorrhage(rect, cfg, "Bilateral"); gt = masks["hem"]
    dice, iou = ip.dice_iou(seg["mask"], gt)
    M["segmentation"] = dict(t0=seg["t0"], t_bone=seg["t_bone"], t1=seg["t1"], t2=seg["t2"], dice=dice, iou=iou,
                             area_pred=int(seg["mask"].sum()), area_gt=int((gt > 0).sum()),
                             dice_raw=ip.dice_iou(seg["raw"], gt)[0], dice_opened=ip.dice_iou(seg["opened"], gt)[0], dice_closed=ip.dice_iou(seg["closed"], gt)[0],
                             otsu_cv2=float(cv2.threshold(rect, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]), otsu_own=ip.otsu_threshold(rect)[0])
    # стійкість сегментації до шуму та вибору фільтра
    rob = {}
    for nm, nimg in (("Гаусів шум", noisy), ("Імпульсний шум", den["Імпульсний шум"]["Без фільтра"]["img"])):
        rob[nm] = {}
        for dn in ("None", "Bilateral", "Median", "Gauss"):
            sg = ip.segment_hemorrhage(nimg, cfg, dn); rob[nm][dn] = dict(dice=ip.dice_iou(sg["mask"], gt)[0], t2=sg["t2"])
    M["seg_robust"] = rob
    P.fig_otsu(rect, seg, masks, F("fig_2_9_otsu.png")); P.fig_morph(seg, gt, F("fig_2_10_morph.png"))

    wimg = ip.apply_lut(seg["filtered"], lut_win); roi = seg["roi"]
    near = cv2.dilate(gt, np.ones((31, 31), np.uint8)) > 0
    edges = {}; edge_m = {}
    for k in ("Sobel", "Scharr"):
        e, mg, th = ip.gradient_edges(wimg, k, roi); edges[k] = e; edge_m[k] = dict(ip.boundary_prf(e, gt, near, cfg.TOL_PX), thr=th)
    ec = ip.canny_edges(wimg, cfg.CANNY_LOW, cfg.CANNY_HIGH) & roi; edges["Canny"] = ec; edge_m["Canny"] = ip.boundary_prf(ec, gt, near, cfg.TOL_PX)
    table = dict(edge_m)
    # варіанти Кенні: без вікна, без фільтрації, на зашумленому зображенні
    var = {}
    e = ip.canny_edges(seg["filtered"], cfg.CANNY_LOW, cfg.CANNY_HIGH) & roi; var["Кенні без вікна 60…200"] = ip.boundary_prf(e, gt, near, cfg.TOL_PX)
    e = ip.canny_edges(ip.apply_lut(rect, lut_win), cfg.CANNY_LOW, cfg.CANNY_HIGH) & roi; var["Кенні без фільтрації"] = ip.boundary_prf(e, gt, near, cfg.TOL_PX)
    sgn = ip.segment_hemorrhage(noisy, cfg, "Bilateral"); w2 = ip.apply_lut(sgn["filtered"], lut_win)
    e = ip.canny_edges(w2, cfg.CANNY_LOW, cfg.CANNY_HIGH) & sgn["roi"]; var["Кенні, гаусів шум + білатеральний"] = ip.boundary_prf(e, gt, near, cfg.TOL_PX)
    w3 = ip.apply_lut(noisy, lut_win); e = ip.canny_edges(w3, cfg.CANNY_LOW, cfg.CANNY_HIGH) & sgn["roi"]; var["Кенні, гаусів шум без фільтрації"] = ip.boundary_prf(e, gt, near, cfg.TOL_PX)
    sweep = []
    for hi in (30, 45, 60, 75, 90, 105, 120, 150, 180, 210, 240):
        e = ip.canny_edges(wimg, hi // 3, hi) & roi; r = ip.boundary_prf(e, gt, near, cfg.TOL_PX); r.update(high=hi, low=hi // 3, n_roi=int(e.sum())); sweep.append(r)
    M["edges"] = dict(main=edge_m, variants=var, sweep=sweep)
    P.fig_edges(wimg, roi, edges, gt, F("fig_2_11_edges.png")); P.fig_canny_sweep(sweep, cfg, F("fig_2_12_sweep.png"))
    cv2.imwrite(str(cfg.FIG_DIR / "photo_film.png"), photo)

    # Аркуші графічної частини
    C = dict(cfg=cfg, res=res, t=tm, s=sm, vb=vb, sub=sub, win=win, z_iir=z_iir, p_iir=p_iir, fr_fir=fr_fir, fr_iir=fr_iir,
             img=img, bgr=bgr, chs=chs, gamma_imgs=gam_imgs, win_img=wimg, eq=eq, den=den, rect=rect, seg=seg, gt=gt, dice=dice,
             edges=edges, edge_m=edge_m, edge_table=table, sweep=sweep)
    C["win_img"] = win_img
    S.sheet1(C, F("sheet_1_audio.png")); S.sheet2(C, F("sheet_2_preprocessing.png"))
    C["win_img"] = wimg; S.sheet3(C, F("sheet_3_contours.png"))

    with open(cfg.BASE_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(jsonable(M), fh, ensure_ascii=False, indent=1)
    print("Готово: рисунки у", cfg.FIG_DIR, "; метрики у metrics.json")


if __name__ == "__main__":
    main()
