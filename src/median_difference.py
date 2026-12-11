"""Median background subtraction for dark cracks."""
import cv2
import numpy as np

from .gaussian_difference import otsu_level
from .preprocessing import filter_components, grayscale


def segment_median_difference(image, params, diagnostics):
    sigma = float(params['detail_sigma'])
    size = int(params['median_kernel_size'])
    area = int(params['min_area'])
    mode = params['threshold_mode']
    if not np.isfinite(sigma) or sigma < 0 or size != params['median_kernel_size'] or size < 3 or size % 2 == 0:
        raise ValueError('Use sigma finito não negativo e janela mediana ímpar >= 3')
    if area < 0 or area != params['min_area'] or mode not in ('full', 'above_mean'):
        raise ValueError('Área mínima ou modo de Otsu inválido')
    gray = grayscale(image)
    detail = gray if sigma == 0 else cv2.GaussianBlur(gray, (0, 0), sigma)
    try:
        background = cv2.medianBlur(detail, size)
    except cv2.error as exc:
        raise ValueError(f'Falha no filtro mediano OpenCV com janela {size}: {exc}') from exc
    signed = background.astype(np.int16) - detail.astype(np.int16)
    differential = np.maximum(signed, 0).astype(np.uint8)
    mean = float(differential.mean())
    sample = differential if mode == 'full' else differential[differential > mean]
    threshold, reason = otsu_level(sample)
    if differential.min() == differential.max():
        reason = 'imagem diferencial constante'
    initial = np.zeros_like(gray) if threshold is None else (differential > threshold).astype(np.uint8)
    mask = initial
    if area:
        mask, _ = filter_components(initial, area, connectivity=params['connectivity'])
    if not diagnostics:
        return mask
    stages = [('grayscale', 'Grayscale', gray), ('detail', 'Imagem de detalhes', detail),
              ('background', 'Fundo mediano', background), ('median_signed', 'Diferencial antes do truncamento', signed),
              ('positive_difference', 'Diferencial positivo', differential),
              ('otsu_mask', 'Máscara de Otsu', initial), ('final_mask', 'Máscara final', mask)]
    values = {**params, 'diff_min': int(differential.min()), 'diff_max': int(differential.max()),
              'diff_mean': mean, 'signed_min': int(signed.min()), 'signed_max': int(signed.max()),
              'otsu_pixels': int(sample.size), 'otsu_fraction': sample.size / differential.size,
              'otsu_threshold': threshold, 'reason': reason}
    return mask, {'differential_stages': stages, 'diagnostic_values': values,
                  'parameters': params}, params
