"""E05.2: rejection within a historical prediction, without annotated input."""
from copy import deepcopy

import cv2
import numpy as np

from .chromatic_diagnostics import channels

BASE = {'strategy': 'A', 'seed_method': 'B00.10', 'seed_reference': 'E02.6-11',
        'seed_parameters': {'sigma': 6, 'contrast_offset': 35, 'min_area': 4096, 'connectivity': 8},
        'threshold_delta': 5, 'max_steps': 32, 'connectivity': 8}
MEDIAN = {'detail_sigma': 0, 'median_kernel_size': 255, 'threshold_mode': 'above_mean',
          'min_area': 4096, 'connectivity': 8}
AUXILIARIES = {
    'S05': ('E06.1', {'detail_sigma': 0, 'background_sigma': 64, 'threshold_mode': 'below_mean',
                     'min_area': 4096, 'closing_size': 0, 'connectivity': 8}),
    'S06': ('E06.2', MEDIAN),
    'S07': ('E04.2', {'strategy': 'C', 'seed_method': 'E06.2', 'seed_reference': 'E06.2-B-06',
                     'seed_parameters': MEDIAN, 'threshold_delta': 0, 'max_steps': None, 'connectivity': 8})}


def refinement_configurations(group=None):
    result = []
    for name, representation, distance in [('A', 'grayscale', 32), ('B', 'lab_ab', 8),
                                            ('C', 'lab', 8), ('D', 'lab', 15)]:
        if group is not None and group != name:
            continue
        for index in range(1, 8):
            strategy = f'S{index:02d}'
            params = {'initial_method': 'E04.2', 'initial_parameters': deepcopy(BASE),
                      'seed_strategy': strategy, 'representation': representation,
                      'max_distance': distance, 'min_seeds': 64}
            if strategy in AUXILIARIES:
                params['auxiliary_method'], params['auxiliary_parameters'] = deepcopy(AUXILIARIES[strategy])
            result.append({'id': f'E05.2-{name}-{index:02d}', 'method': 'E05.2',
                           'groups': [f'E05.2-{name}'], 'parameters': params})
    if group in (None, 'CTRL'):
        result.append({'id': 'E05.2-CTRL-01', 'method': 'E05.2', 'groups': ['E05.2-CTRL'],
                       'parameters': {'initial_method': 'E04.2', 'initial_parameters': deepcopy(BASE),
                                      'seed_strategy': 'control', 'representation': 'grayscale',
                                      'max_distance': 32, 'min_seeds': 64}})
    if not result:
        raise ValueError('Grupo E05.2 inválido')
    return result


def select_seeds(initial, gray, strategy, auxiliary=None):
    initial = np.asarray(initial, dtype=bool)
    if strategy in ('S01', 'control'):
        return initial.copy()
    if strategy == 'S02':
        return cv2.erode(initial.astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
    if strategy in ('S03', 'S04'):
        if not initial.any():
            return initial.copy()
        percentile = np.percentile(gray[initial], 25 if strategy == 'S03' else 50, method='linear')
        return initial & (gray <= percentile)
    if strategy in AUXILIARIES:
        if auxiliary is None:
            raise ValueError('Máscara auxiliar ausente')
        return initial & (auxiliary != 0)
    raise ValueError('Estratégia de sementes inválida')


def refine(initial, seeds, features, max_distance, min_seeds=64, control=False):
    if not np.isfinite(max_distance) or max_distance < 0 or min_seeds < 1:
        raise ValueError('Distância deve ser finita e não negativa; mínimo de sementes deve ser positivo')
    initial, seeds = initial != 0, seeds != 0
    reason = ('empty_initial' if not initial.any() else
              'control' if control else 'insufficient_seeds' if seeds.sum() < min_seeds else None)
    signature = mad = None
    distance = np.full(initial.shape, np.nan)
    compatible = np.zeros_like(initial)
    final = initial.copy()
    if reason is None:
        signature = np.median(features[seeds], axis=0)
        mad = np.median(np.abs(features[seeds] - signature), axis=0)
        distance = np.linalg.norm(features - signature, axis=2)
        compatible = distance <= max_distance
        final = initial & compatible
    return final.astype(np.uint8), distance, compatible.astype(np.uint8), {
        'signature': None if signature is None else signature.tolist(),
        'mad': None if mad is None else mad.tolist(),
        'fallback': reason == 'insufficient_seeds', 'fallback_reason': reason}


def segment_refinement(image, params, diagnostics=False):
    from .segmentation import segment
    initial = segment(image, params['initial_method'], params['initial_parameters']) != 0
    converted = channels(image)
    auxiliary = None
    strategy = params['seed_strategy']
    if initial.any() and strategy in AUXILIARIES:
        auxiliary = segment(image, params['auxiliary_method'], params['auxiliary_parameters'])
    elif strategy in AUXILIARIES:
        auxiliary = np.zeros_like(initial)
    seeds = select_seeds(initial, converted['gray'], strategy, auxiliary)
    names = {'grayscale': ('gray',), 'lab_ab': ('a*', 'b*'), 'lab': ('L*', 'a*', 'b*')}[params['representation']]
    features = np.stack([converted[key] for key in names], axis=2).astype(np.float64)
    final, distance, compatible, values = refine(initial, seeds, features, params['max_distance'],
                                                 params['min_seeds'], strategy == 'control')
    if not diagnostics:
        return final
    values.update(seed_strategy=strategy, max_distance=params['max_distance'], features=list(names))
    removed = initial & (final == 0)
    panels = [('rgb', 'RGB original', image), ('initial_mask', 'Máscara inicial', initial.astype(np.uint8))]
    if auxiliary is not None:
        panels.append(('auxiliary_mask', 'Máscara auxiliar para consenso', auxiliary))
    panels.extend([('seeds_mask', 'Sementes selecionadas', seeds.astype(np.uint8)),
                   ('distance', 'Distância à assinatura', distance),
                   ('compatible_mask', 'Compatibilidade', compatible), ('final_mask', 'Máscara final', final),
                   ('removed_mask', 'Pixels removidos', removed.astype(np.uint8))])
    return final, {'differential_stages': panels, 'diagnostic_values': values,
                   'initial_mask': initial, 'refinement_seeds': seeds, 'removed_mask': removed}, params


REFINEMENT_COUNTS = ('initial_pixels', 'seed_pixels', 'removed_pixels', 'removed_tp', 'removed_fp',
                     'initial_tp', 'initial_fp', 'seed_tp', 'seed_fp', 'components_before', 'components_after',
                     'fallback_images', 'positive_became_empty', 'negative_became_empty')
REFINEMENT_RATIOS = {'seed_fraction': ('seed_pixels', 'initial_pixels'),
                     'removed_fraction': ('removed_pixels', 'initial_pixels'),
                     'removed_fp_fraction': ('removed_fp', 'removed_pixels'),
                     'original_fp_removed_fraction': ('removed_fp', 'initial_fp'),
                     'original_tp_lost_fraction': ('removed_tp', 'initial_tp'),
                     'seed_precision': ('seed_tp', 'seed_pixels')}


def refinement_metrics(stages, truth, prediction):
    initial, seeds, removed = (stages[k] != 0 for k in ('initial_mask', 'refinement_seeds', 'removed_mask'))
    real, final = truth != 0, prediction != 0
    assert not np.any(final & ~initial), 'Predição externa à máscara inicial'
    assert np.array_equal(removed, initial & ~final), 'Pixels removidos inconsistentes'
    tp, fp = int((removed & real).sum()), int((removed & ~real).sum())
    assert tp + fp == int(removed.sum())
    assert int((final & real).sum()) <= int((initial & real).sum())
    assert int((final & ~real).sum()) <= int((initial & ~real).sum())
    values = dict(zip(REFINEMENT_COUNTS, (
        int(initial.sum()), int(seeds.sum()), int(removed.sum()), tp, fp,
        int((initial & real).sum()), int((initial & ~real).sum()),
        int((seeds & real).sum()), int((seeds & ~real).sum()),
        cv2.connectedComponents(initial.astype(np.uint8), connectivity=8)[0] - 1,
        cv2.connectedComponents(final.astype(np.uint8), connectivity=8)[0] - 1,
        int(stages['diagnostic_values']['fallback']),
        int(real.any() and initial.any() and not final.any()),
        int(not real.any() and initial.any() and not final.any()))))
    return {**values, **ratios(values), 'refinement_diagnostics': stages['diagnostic_values']}


def ratios(values):
    return {key: values[a] / values[b] if values[b] else None
            for key, (a, b) in REFINEMENT_RATIOS.items()}


def summarize_refinement(rows):
    counts = {key: sum(row[key] for row in rows) for key in REFINEMENT_COUNTS}
    return {**counts, **ratios(counts)}
