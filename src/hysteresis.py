"""Geodesic propagation constrained by a binary candidate mask."""
import cv2
import numpy as np

from .gaussian_difference import otsu_level
from .segmentation import segment


def reconstruct(strong_mask, weak_mask, connectivity=8, max_steps=None):
    strong = np.asarray(strong_mask, dtype=bool)
    weak = np.asarray(weak_mask, dtype=bool)
    if strong.ndim != 2 or strong.shape != weak.shape or connectivity not in (4, 8):
        raise ValueError('Máscaras ou conectividade inválidas')
    if max_steps is not None and (not isinstance(max_steps, int) or max_steps < 0):
        raise ValueError('max_steps deve ser um inteiro não negativo ou None')
    added = int(np.count_nonzero(strong & ~weak))
    weak = weak | strong
    if not strong.any():
        return strong, weak, 0, 'convergence', added
    if max_steps is None:
        count, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=connectivity)
        selected = np.zeros(count, dtype=bool)
        selected[labels[strong]] = True
        return selected[labels], weak, None, 'convergence', added
    kernel = np.ones((3, 3), np.uint8) if connectivity == 8 else np.array([[0,1,0],[1,1,1],[0,1,0]], np.uint8)
    current = strong
    for steps in range(max_steps + 1):
        following = (cv2.dilate(current.astype(np.uint8), kernel) != 0) & weak
        if np.array_equal(current, following):
            return current, weak, steps, 'convergence', added
        if steps == max_steps:
            return current, weak, steps, 'limit', added
        current = following


def weak_candidates_a(stages, delta):
    values = stages['diagnostic_values']
    threshold = min(int(values['otsu_threshold']), int(np.ceil(values['contrast_threshold'])) - 1)
    return threshold, threshold + delta, stages['preprocessed'] <= threshold + delta


def segment_hysteresis(image, params, diagnostics):
    strategy = params['strategy']
    source = params['seed_method']
    seed_params = params['seed_parameters']
    if strategy == 'control':
        result = segment(image, source, seed_params, diagnostics)
        if not diagnostics:
            return result
        mask, stages, _ = result
        return mask, stages, params
    strong, stages, _ = segment(image, source, seed_params, True)
    values = dict(stages.get('diagnostic_values', {}))
    threshold = values.get('otsu_threshold')
    delta = params.get('threshold_delta', 0)
    if strategy == 'A':
        threshold, weak_threshold, weak = weak_candidates_a(stages, delta)
        source_stages = stages['diagnostic_stages']
        panels = [(key, title, source_stages[key]) for key, title in (
            ('grayscale', 'Grayscale'), ('gaussian', 'Gaussian'), ('otsu_mask', 'Máscara de Otsu'),
            ('contrast_mask', 'Máscara de contraste'), ('combined_mask', 'Máscara combinada'))]
    else:
        panels = [panel for panel in stages['differential_stages'] if panel[0] != 'final_mask']
        arrays = {key: array for key, _, array in panels}
        if strategy == 'B':
            weak_threshold = None if threshold is None else threshold + delta
            weak = arrays['shifted'] <= weak_threshold if weak_threshold is not None else np.zeros_like(strong)
        elif strategy == 'C':
            weak_threshold, _ = otsu_level(arrays['positive_difference'])
            weak = arrays['positive_difference'] > weak_threshold if weak_threshold is not None else np.zeros_like(strong)
        elif strategy == 'D':
            weak_threshold = None if threshold is None else max(0, threshold - delta)
            weak = arrays['positive_difference'] > weak_threshold if weak_threshold is not None else np.zeros_like(strong)
        else:
            raise ValueError(f'Estratégia de reconstrução inválida: {strategy}')
    final, weak, steps, reason, added = reconstruct(strong, weak, params['connectivity'], params['max_steps'])
    mask = final.astype(np.uint8)
    if not diagnostics:
        return mask
    recovered = (final & (strong == 0)).astype(np.uint8)
    values.update(strong_threshold=threshold, weak_threshold=weak_threshold, propagation_steps=steps,
                  propagation_end=reason, weak_seed_pixels_added=added)
    panels.extend([('strong_mask', 'Sementes', strong), ('weak_mask', 'Candidatos', weak.astype(np.uint8)),
                   ('final_mask', 'Máscara final', mask), ('recovered_mask', 'Pixels recuperados', recovered)])
    return mask, {**stages, 'differential_stages': panels, 'diagnostic_values': values,
                  'strong_mask': strong, 'weak_mask': weak, 'recovered_mask': recovered}, params
