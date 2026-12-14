# -*- coding: utf-8 -*-
"""
Модуль 3. Синтетична томограма головного мозку з крововиливом.

Реальні знімки пацієнтів не використовуються: аксіальний зріз моделюється
набором еліпсів (череп, паренхіма, шлуночки) та нерівною гіперденсною
областю крововиливу з перифокальним набряком. Модель дає істинну маску
крововиливу, яка потрібна для кількісної оцінки сегментації та контурів.
"""
import numpy as np
import cv2
from scipy import ndimage as ndi

# Яскравість матеріалів у відносних одиницях 0…1
I_AIR, I_BONE, I_BRAIN, I_CSF, I_EDEMA, I_HEM = 0.02, 0.98, 0.42, 0.20, 0.36, 0.60


def _ellipse(xx, yy, cx, cy, a, b, angle_deg=0.0):
    """Індикатор еліпса з півосями a, b, центром (cx, cy) та кутом повороту."""
    th = np.deg2rad(angle_deg)
    x = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
    y = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
    return (x / a) ** 2 + (y / b) ** 2 <= 1.0


def smooth_field(shape, rng, sigma):
    """Гладке випадкове поле з нульовим середнім і одиничним СКВ (текстура тканин)."""
    f = ndi.gaussian_filter(rng.normal(size=shape), sigma)
    return (f - f.mean()) / f.std()


def make_phantom(size=512, center=(330, 190), seed=19, noise=0.02, blur=1.2):
    """
    Повертає (img_u8, masks): зображення 0…255 та словник бінарних масок
    (hem — істинний крововилив, brain — внутрішньочерепний простір,
    ventricles — шлуночки, edema — перифокальний набряк), значення 0/255.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    cx0, cy0 = size / 2, size / 2 + 6
    skull_out = _ellipse(xx, yy, cx0, cy0, 222, 242)
    skull_in = _ellipse(xx, yy, cx0, cy0, 205, 224)
    img = np.full((size, size), I_AIR)
    img[skull_out] = I_BONE
    img[skull_in] = I_BRAIN
    brain = skull_in.copy()
    # борозни та неоднорідність паренхіми
    tex = smooth_field((size, size), rng, 6) * 0.018 + smooth_field((size, size), rng, 2) * 0.008
    img = img + tex * brain
    # шлуночки (дві бічні частини «метелика») та міжпівкульна щілина
    ventr = (_ellipse(xx, yy, cx0 - 26, cy0 + 8, 20, 52, -12) | _ellipse(xx, yy, cx0 + 26, cy0 + 8, 20, 52, 12) |
             _ellipse(xx, yy, cx0, cy0 - 18, 14, 30))
    ventr &= brain
    img[ventr] = I_CSF + tex[ventr] * 0.4
    falx = (np.abs(xx - cx0) < 1.8) & (yy < cy0 - 70) & brain
    img[falx] = I_BRAIN - 0.08
    # крововилив: об'єднання двох еліпсів із нерівною межею
    cx, cy = center
    base = _ellipse(xx, yy, cx, cy, 46, 31, 25) | _ellipse(xx, yy, cx + 30, cy + 26, 26, 22, -20)
    dist_in = ndi.distance_transform_edt(base)
    dist_out = ndi.distance_transform_edt(~base)
    sdf = dist_in - dist_out
    wobble = smooth_field((size, size), rng, 7) * 3.2
    hem = (sdf + wobble) > 0
    hem = ndi.binary_opening(hem, iterations=2) & brain
    lab, n = ndi.label(hem)
    if n > 1:
        sizes = ndi.sum(hem, lab, range(1, n + 1))
        hem = lab == (1 + int(np.argmax(sizes)))
    hem = ndi.binary_fill_holes(hem)
    # перифокальний набряк (гіподенсне кільце навколо крововиливу)
    edema = ndi.binary_dilation(hem, iterations=9) & brain & ~hem & ~ventr
    img[edema] = I_EDEMA + tex[edema] * 0.6
    img[hem] = I_HEM + tex[hem] * 0.7
    # апаратне розмиття та шум реєстрації
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), blur)
    img = img + rng.normal(0.0, noise, img.shape)
    img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    masks = dict(hem=hem.astype(np.uint8) * 255, brain=brain.astype(np.uint8) * 255,
                 ventricles=ventr.astype(np.uint8) * 255, edema=edema.astype(np.uint8) * 255)
    return img_u8, masks


def make_photo(img_u8, src_points, photo_size=(800, 640), seed=19, noise=5.0):
    """
    Імітація фотографії рентгенівської плівки під кутом: зображення вкладається
    у чотирикутник src_points на темному фоні з віньєтуванням та шумом камери.
    """
    h, w = img_u8.shape
    rect = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    quad = np.float32(src_points)
    Hf = cv2.getPerspectiveTransform(rect, quad)
    pw, ph = photo_size
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    bg = 28 + 18 * (xx / pw) + 10 * (yy / ph)
    warped = cv2.warpPerspective(img_u8, Hf, photo_size, flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(img_u8, 255), Hf, photo_size, flags=cv2.INTER_NEAREST, borderValue=0)
    # віньєтування рівня освітлення в межах плівки
    cxp, cyp = quad[:, 0].mean(), quad[:, 1].mean()
    vig = 1.0 - 0.22 * (((xx - cxp) / pw) ** 2 + ((yy - cyp) / ph) ** 2) * 4
    photo = np.where(mask > 0, warped.astype(np.float32) * vig, bg)
    photo = cv2.GaussianBlur(photo, (0, 0), 0.9)
    rng = np.random.default_rng(seed + 3)
    photo = photo + rng.normal(0.0, noise, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8), Hf
