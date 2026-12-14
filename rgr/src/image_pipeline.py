# -*- coding: utf-8 -*-
"""
Модуль 4. Конвеєр цифрової обробки томограми.

Етапи: колірні простори (RGB, HSV, CIELab), амплітудні перетворення (лінійне
контрастування, гамма-корекція через LUT, еквалізація гістограми), просторова
та частотна фільтрація зі метриками MSE і PSNR, матриця гомографії за чотирма
точками, порогова сегментація методом Оцу, морфологія та виділення контурів
операторами Собеля, Шарра і детектором Кенні.
"""
import numpy as np
import cv2
from scipy import ndimage as ndi


# ---------------------------------------------------------------------------
# 2.1 Колірні простори та амплітудні перетворення
# ---------------------------------------------------------------------------

def to_pseudocolor(gray):
    """Псевдокольорове зображення (палітра JET) для демонстрації колірних каналів, формат BGR."""
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def colour_spaces(bgr):
    """Розкладання на канали B, G, R, H, S, V та L, a, b (CIELab у масштабі OpenCV 0…255)."""
    b, g, r = cv2.split(bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h, s, v = cv2.split(hsv)
    l, a, bb = cv2.split(lab)
    return dict(R=r, G=g, B=b, H=h, S=s, V=v, L=l, a=a, b=bb, hsv=hsv, lab=lab)


def linear_lut(low, high):
    """Таблиця лінійного контрастування: y = 255·(x − low)/(high − low) з обрізанням."""
    x = np.arange(256, dtype=np.float32)
    return np.clip(255.0 * (x - low) / (high - low), 0, 255).astype(np.uint8)


def gamma_lut(gamma):
    """Таблиця гамма-корекції: y = 255·(x/255)^γ."""
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(255.0 * np.power(x, gamma), 0, 255).astype(np.uint8)


def apply_lut(gray, lut):
    """Поелементне перетворення яскравості через таблицю LUT."""
    return cv2.LUT(gray, lut)


def histogram(gray):
    """Гістограма рівнів 0…255."""
    return np.bincount(gray.ravel(), minlength=256).astype(np.float64)


def cdf_of(gray):
    """Нормована кумулятивна функція розподілу CDF."""
    h = histogram(gray)
    c = np.cumsum(h)
    return c / c[-1]


def equalize_manual(gray):
    """Глобальна еквалізація: y = round(255·(CDF(x) − CDF_min)/(1 − CDF_min))."""
    c = cdf_of(gray)
    cmin = c[c > 0][0]
    lut = np.round(255.0 * (c - cmin) / (1.0 - cmin)).clip(0, 255).astype(np.uint8)
    return lut[gray], lut


def entropy_bits(gray):
    """Ентропія гістограми, біт/піксель."""
    p = histogram(gray)
    p = p[p > 0] / gray.size
    return float(-np.sum(p * np.log2(p)))


def region_stats(gray, masks):
    """Середні яскравості крововиливу та паренхіми, СКВ паренхіми та контрастність CNR."""
    hem = masks["hem"] > 0
    par = (masks["brain"] > 0) & ~ndi.binary_dilation(masks["hem"] > 0, iterations=14) & ~(masks["ventricles"] > 0)
    par = ndi.binary_erosion(par, iterations=6)
    mh, mp, sp = float(gray[hem].mean()), float(gray[par].mean()), float(gray[par].std())
    return dict(mean_hem=mh, mean_par=mp, std_par=sp, cnr=abs(mh - mp) / max(sp, 1e-9), diff=mh - mp)


# ---------------------------------------------------------------------------
# 2.2 Шуми, просторова та частотна фільтрація, метрики
# ---------------------------------------------------------------------------

def add_gaussian(gray, sigma, rng):
    """Адитивний гаусів шум із СКВ sigma (рівнів 0…255)."""
    return np.clip(gray.astype(np.float64) + rng.normal(0, sigma, gray.shape), 0, 255).astype(np.uint8)


def add_salt_pepper(gray, amount, rng):
    """Імпульсний шум «сіль-перець»: частка amount пікселів стає 0 або 255 порівну."""
    out = gray.copy()
    r = rng.random(gray.shape)
    out[r < amount / 2] = 0
    out[(r >= amount / 2) & (r < amount)] = 255
    return out


def mse(a, b):
    """Середньоквадратична похибка MSE."""
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


def psnr(a, b):
    """Пікове відношення сигнал/шум PSNR = 10·lg(255²/MSE), дБ."""
    m = mse(a, b)
    return float("inf") if m == 0 else float(10 * np.log10(255.0 ** 2 / m))


def spatial_filters(gray, cfg):
    """Фільтри Box, Gauss, Median і Bilateral із параметрами технічного завдання."""
    return {
        "Box": cv2.blur(gray, (cfg.BOX_K, cfg.BOX_K)),
        "Gauss": cv2.GaussianBlur(gray, (cfg.GAUSS_K, cfg.GAUSS_K), cfg.GAUSS_SIGMA),
        "Median": cv2.medianBlur(gray, cfg.MEDIAN_K),
        "Bilateral": cv2.bilateralFilter(gray, cfg.BIL_D, cfg.BIL_SC, cfg.BIL_SS),
    }


def study_denoising(clean, cfg, rng):
    """Дві моделі шуму × чотири фільтри: зображення та таблиця MSE/PSNR."""
    noisy = {"Гаусів шум": add_gaussian(clean, cfg.NOISE_GAUSS_SIGMA, rng),
             "Імпульсний шум": add_salt_pepper(clean, cfg.NOISE_SP_AMOUNT, rng)}
    out = {}
    for name, img in noisy.items():
        flt = spatial_filters(img, cfg)
        rows = {"Без фільтра": dict(img=img, mse=mse(clean, img), psnr=psnr(clean, img))}
        for k, v in flt.items():
            rows[k] = dict(img=v, mse=mse(clean, v), psnr=psnr(clean, v))
        out[name] = rows
    return out


def freq_masks(shape, d0_low, d0_high):
    """Гаусові частотні маски: ФНЧ H = exp(−D²/(2D0²)) та ФВЧ H = 1 − exp(−D²/(2D0²))."""
    h, w = shape
    v, u = np.mgrid[0:h, 0:w]
    d2 = (u - w / 2) ** 2 + (v - h / 2) ** 2
    lp = np.exp(-d2 / (2 * d0_low ** 2))
    hp = 1.0 - np.exp(-d2 / (2 * d0_high ** 2))
    return lp, hp


def fft_filter(gray, mask):
    """Фільтрація в частотній області: g = Re{F^{-1}[ F{f}·H ]} із центруванням спектра."""
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    G = F * mask
    g = np.real(np.fft.ifft2(np.fft.ifftshift(G)))
    return np.clip(g, 0, 255).astype(np.uint8), F


def study_fft(clean, noisy, cfg):
    """2D-FFT: спектр, маски ФНЧ/ФВЧ і результати для зображення із гаусовим шумом."""
    lp, hp = freq_masks(noisy.shape, cfg.GLPF_D0, cfg.GHPF_D0)
    lp_img, F = fft_filter(noisy, lp)
    # ФВЧ застосовується до зображення без шуму для виділення границь
    hp_img_raw, _ = fft_filter(clean, hp)
    hp_img = np.clip(hp_img_raw.astype(np.float64) * 4.0, 0, 255).astype(np.uint8)
    energy_low = float(np.sum(np.abs(F * lp) ** 2) / np.sum(np.abs(F) ** 2))
    return dict(F=F, lp=lp, hp=hp, lp_img=lp_img, hp_img=hp_img, mse_lp=mse(clean, lp_img),
                psnr_lp=psnr(clean, lp_img), psnr_noisy=psnr(clean, noisy), energy_kept=energy_low)


# ---------------------------------------------------------------------------
# 2.3 Гомографія
# ---------------------------------------------------------------------------

def dlt_homography(src, dst):
    """
    Матриця гомографії 3×3 за чотирма парами точок (h33 = 1): розв'язання системи
    8×8 для u = (h11x + h12y + h13)/(h31x + h32y + 1), v = (h21x + h22y + h23)/(h31x + h32y + 1).
    """
    A, bvec = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); bvec.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); bvec.append(v)
    h = np.linalg.solve(np.array(A, dtype=np.float64), np.array(bvec, dtype=np.float64))
    return np.append(h, 1.0).reshape(3, 3)


def apply_h(H, pts):
    """Перетворення точок матрицею гомографії."""
    p = np.hstack([np.asarray(pts, dtype=np.float64), np.ones((len(pts), 1))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def rectify(photo, src_points, size):
    """Перспективне випрямлення чотирикутника src_points у квадрат size×size."""
    dst = [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]]
    H_dlt = dlt_homography(src_points, dst)
    H_cv = cv2.getPerspectiveTransform(np.float32(src_points), np.float32(dst))
    out = cv2.warpPerspective(photo, H_dlt, (size, size), flags=cv2.INTER_LINEAR)
    return out, H_dlt, H_cv, dst


# ---------------------------------------------------------------------------
# 2.4 Оцу, морфологія, контури
# ---------------------------------------------------------------------------

def otsu_threshold(values):
    """Поріг Оцу за максимумом міжкласової дисперсії σ_B²(t) = ω0·ω1·(μ0 − μ1)²."""
    hist = np.bincount(values.ravel().astype(np.uint8), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sb = np.nan_to_num(sb)
    return int(np.argmax(sb)), sb


def multi_otsu_3(values):
    """Два пороги методу Оцу для трьох класів повним перебором пар (t1, t2)."""
    hist = np.bincount(values.ravel().astype(np.uint8), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    P = np.concatenate([[0], np.cumsum(p)])
    M = np.concatenate([[0], np.cumsum(p * np.arange(256))])
    mu_t = M[-1]
    best, bt = -1.0, (0, 0)
    for t1 in range(1, 254):
        w0, m0 = P[t1 + 1], M[t1 + 1]
        if w0 <= 0:
            continue
        for t2 in range(t1 + 1, 255):
            w1 = P[t2 + 1] - P[t1 + 1]
            w2 = 1.0 - P[t2 + 1]
            if w1 <= 0 or w2 <= 0:
                continue
            mu0 = m0 / w0
            mu1 = (M[t2 + 1] - M[t1 + 1]) / w1
            mu2 = (mu_t - M[t2 + 1]) / w2
            sb = w0 * (mu0 - mu_t) ** 2 + w1 * (mu1 - mu_t) ** 2 + w2 * (mu2 - mu_t) ** 2
            if sb > best:
                best, bt = sb, (t1, t2)
    return bt


def intracranial_roi(img, erode_px=6):
    """
    Область внутрішньочерепного простору: поріг Оцу відокремлює голову від повітря,
    другий поріг Оцу серед пікселів голови — кістку; порожнину черепа отримують заповненням.
    """
    t0, _ = otsu_threshold(img)
    head = img > t0
    t_bone, _ = otsu_threshold(img[head])
    bone = img > t_bone
    bone = ndi.binary_opening(bone, iterations=1)
    cavity = ndi.binary_fill_holes(bone) & ~ndi.binary_dilation(bone, iterations=1)
    lab, n = ndi.label(cavity)
    if n > 1:
        sizes = ndi.sum(cavity, lab, range(1, n + 1))
        cavity = lab == (1 + int(np.argmax(sizes)))
    roi = ndi.binary_erosion(cavity, iterations=erode_px)
    return roi, t0, t_bone


def clean_mask(mask, k, min_area):
    """Морфологічне відкриття, закриття, видалення малих компонент і заповнення отворів."""
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = mask.astype(np.uint8) * 255
    opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, ker)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    keep = np.zeros_like(closed)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 255
    filled = ndi.binary_fill_holes(keep > 0)
    return m, opened, closed, filled


def segment_hemorrhage(img, cfg, denoise="Bilateral"):
    """
    Сегментація крововиливу: фільтрація → область внутрішньочерепного простору →
    трикласовий поріг Оцу → маска найяскравішого класу → морфологічне очищення.
    """
    flt = {"None": lambda x: x, "Bilateral": lambda x: cv2.bilateralFilter(x, cfg.BIL_D, cfg.BIL_SC, cfg.BIL_SS),
           "Median": lambda x: cv2.medianBlur(x, cfg.MEDIAN_K),
           "Gauss": lambda x: cv2.GaussianBlur(x, (cfg.GAUSS_K, cfg.GAUSS_K), cfg.GAUSS_SIGMA)}[denoise]
    f = flt(img)
    roi, t0, t_bone = intracranial_roi(f)
    t1, t2 = multi_otsu_3(f[roi])
    raw = roi & (f > t2)
    m, opened, closed, final = clean_mask(raw, cfg.MORPH_K, cfg.MIN_AREA)
    return dict(filtered=f, roi=roi, t0=t0, t_bone=t_bone, t1=t1, t2=t2, raw=raw, opened=opened > 0,
                closed=closed > 0, mask=final)


def dice_iou(pred, gt):
    """Коефіцієнти Дайса та Жаккара між бінарними масками."""
    p, g = pred > 0, gt > 0
    inter = np.logical_and(p, g).sum()
    return float(2 * inter / max(p.sum() + g.sum(), 1)), float(inter / max(np.logical_or(p, g).sum(), 1))


def boundary_of(mask):
    """Тонка межа бінарної маски (1 піксель)."""
    m = (mask > 0).astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0


def boundary_prf(edges, gt_mask, window, tol):
    """
    Точність, повнота та F1 контуру в околі крововиливу: піксель знайденого контуру вважається
    правильним, якщо лежить не далі tol від істинної межі, а піксель істинної межі —
    знайденим, якщо поруч є піксель контуру.
    """
    gtb = boundary_of(gt_mask)
    det = edges & window
    dist_to_gt = ndi.distance_transform_edt(~gtb)
    dist_to_det = ndi.distance_transform_edt(~det) if det.any() else np.full(gtb.shape, 1e9)
    prec = float(np.mean(dist_to_gt[det] <= tol)) if det.any() else 0.0
    rec = float(np.mean(dist_to_det[gtb] <= tol))
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    mean_err = float(np.mean(dist_to_gt[det])) if det.any() else float("nan")
    return dict(precision=prec, recall=rec, f1=f1, mean_dist=mean_err, n_pixels=int(det.sum()))


def gradient_edges(gray, kind, roi=None):
    """
    Границі за модулем градієнта Собеля або Шарра. Поріг — Оцу за гістограмою модуля,
    обчисленою в області roi (внутрішньочерепний простір), щоб яскравий край кістки
    не визначав поріг для слабких меж крововиливу.
    """
    g = gray.astype(np.float32)
    if kind == "Sobel":
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    else:
        gx, gy = cv2.Scharr(g, cv2.CV_32F, 1, 0), cv2.Scharr(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    area = np.ones(gray.shape, bool) if roi is None else roi
    scale = 255.0 / max(float(mag[area].max()), 1e-9)
    mag8 = np.clip(mag * scale, 0, 255).astype(np.uint8)
    vals = mag8[area]
    t, _ = otsu_threshold(vals[vals > 2]) if np.any(vals > 2) else (128, None)
    edges = (mag8 > t) & area
    return edges, mag8, int(t)


def canny_edges(gray, low, high):
    """Детектор Кенні (Гаусове згладжування, градієнт Собеля, пригнічення немаксимумів, гістерезис)."""
    return cv2.Canny(gray, low, high) > 0
