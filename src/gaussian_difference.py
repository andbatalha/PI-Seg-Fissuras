"""Gaussian differential segmentation and exact integer histogram Otsu."""
import cv2
import numpy as np

from .preprocessing import filter_components, grayscale


def otsu_level(sample):
    if not sample.size:
        return None, 'subconjunto vazio'
    histogram = np.bincount(sample.ravel())
    if np.count_nonzero(histogram) < 2:
        return None, 'apenas um nível'
    mass = np.cumsum(histogram, dtype=np.float64)
    moment = np.cumsum(histogram * np.arange(histogram.size), dtype=np.float64)
    valid = (mass > 0) & (mass < mass[-1])
    numerator = moment[valid] - mass[valid] * (moment[-1] / mass[-1])
    score = numerator**2 / (mass[valid] * (mass[-1] - mass[valid]))
    return int(np.flatnonzero(valid)[np.argmax(score)]), None


def segment_difference(image, params, diagnostics):
    ds, bs = float(params['detail_sigma']), float(params['background_sigma'])
    area, closing = int(params['min_area']), int(params['closing_size'])
    mode = params['threshold_mode']
    if not np.isfinite([ds, bs]).all() or ds < 0 or bs <= 0:
        raise ValueError('detail_sigma deve ser >= 0 e background_sigma > 0, ambos finitos')
    if mode not in ('full', 'below_mean') or area < 0 or closing < 0 or (closing and closing % 2 == 0):
        raise ValueError('Modo de Otsu, área ou tamanho de fechamento inválido')
    gray = grayscale(image)
    detail = gray if ds == 0 else cv2.GaussianBlur(gray, (0, 0), ds)
    background = cv2.GaussianBlur(detail, (0, 0), bs)
    diff = detail.astype(np.int16) - background.astype(np.int16)
    shifted = diff - diff.min()
    mean = float(shifted.mean())
    sample = shifted if mode == 'full' else shifted[shifted < mean]
    threshold, reason = otsu_level(sample)
    if diff.min() == diff.max():
        reason = 'imagem diferencial constante'
    initial = np.zeros_like(gray) if threshold is None else (shifted <= threshold).astype(np.uint8)
    mask = initial
    stages = [('grayscale', 'Grayscale', gray), ('detail', 'Imagem de detalhes', detail),
              ('background', 'Fundo gaussiano', background), ('difference', 'Diferencial assinado', diff),
              ('shifted', 'Diferencial deslocado', shifted), ('otsu_mask', 'Máscara de Otsu', initial)] if diagnostics else []
    if closing:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((closing, closing), np.uint8), iterations=1)
        if diagnostics:
            stages.append(('closing', 'Máscara após fechamento', mask))
    if area:
        mask, _ = filter_components(mask, area, connectivity=params['connectivity'])
    if not diagnostics:
        return mask
    stages.append(('final_mask', 'Máscara final', mask))
    values = {**params, 'diff_min': int(diff.min()), 'diff_max': int(diff.max()),
              'shifted_mean': mean, 'otsu_pixels': int(sample.size),
              'otsu_fraction': sample.size / shifted.size, 'otsu_threshold': threshold, 'reason': reason}
    return mask, {'differential_stages': stages, 'diagnostic_values': values,
                  'parameters': params}, params
