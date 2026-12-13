"""E07.1: select whole candidate components by Zhang skeleton pixel counts."""
from copy import deepcopy

import cv2
import numpy as np
from skimage.morphology import skeletonize

BASELINE = {'sigma': 6, 'contrast_offset': 35, 'min_area': 4096, 'connectivity': 8}
HYSTERESIS = {'strategy': 'A', 'seed_method': 'B00.10', 'seed_reference': 'E02.6-11',
              'seed_parameters': deepcopy(BASELINE), 'threshold_delta': 5,
              'max_steps': 32, 'connectivity': 8}
STRUCTURAL_COUNTS = ('components_before', 'components_after', 'accepted_components',
    'rejected_components', 'accepted_area', 'rejected_area', 'skeleton_pixels',
    'structural_only_components', 'area_only_components', 'both_criteria_components',
    'added_pixels', 'added_tp', 'added_fp', 'removed_pixels', 'removed_tp', 'removed_fp')
STRUCTURAL_RATIOS = {'added_precision': ('added_tp', 'added_pixels'),
                     'removed_fp_fraction': ('removed_fp', 'removed_pixels')}


def structural_configurations(group=None):
    if group not in (None, 'A', 'B', 'CTRL'):
        raise ValueError('Grupo E07.1 inválido')
    configs = []
    for strategy in ('A', 'B'):
        if group not in (None, strategy):
            continue
        for index, threshold in enumerate((64, 128, 256), 1):
            configs.append({'id': f'E07.1-{strategy}-{index:02d}', 'method': 'E07.1',
                'groups': [f'E07.1-{strategy}'], 'parameters': {
                    **BASELINE, 'strategy': strategy, 'preliminary_min_area': 32,
                    'min_skeleton_pixels': threshold}})
    if group in (None, 'CTRL'):
        for index, area in enumerate((32, 262, 4096), 1):
            configs.append({'id': f'E07.1-CTRL-{index:02d}', 'method': 'E07.1',
                'groups': ['E07.1-CTRL'], 'parameters': {**BASELINE, 'strategy': 'control',
                    'control_method': 'B00.10', 'control_parameters': {**BASELINE, 'min_area': area}}})
        configs.append({'id': 'E07.1-CTRL-04', 'method': 'E07.1', 'groups': ['E07.1-CTRL'],
            'parameters': {**BASELINE, 'strategy': 'control', 'control_method': 'E04.2',
                           'control_parameters': deepcopy(HYSTERESIS)}})
    return configs


def prepare_components(candidate, connectivity=8):
    """One labeling and one whole-mask skeletonization per image/task."""
    candidate = np.asarray(candidate, dtype=bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=connectivity)
    skeleton = skeletonize(candidate, method='zhang')
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    lengths = np.bincount(labels[skeleton], minlength=count)
    areas[0] = 0
    lengths[0] = 0
    return labels, skeleton, areas, lengths


def select_components(labels, areas, lengths, strategy, threshold, min_area=4096):
    if strategy not in ('A', 'B') or threshold < 1:
        raise ValueError('Estratégia ou limiar estrutural inválido')
    structural = lengths >= threshold
    area = areas >= min_area if strategy == 'B' else np.zeros_like(structural)
    accepted = structural if strategy == 'A' else structural | area
    accepted = accepted.copy()
    accepted[0] = False
    return accepted[labels].astype(np.uint8), accepted, structural, area


def segment_structural(image, params, diagnostics=False):
    from .segmentation import segment
    # The historical segmenter provides the exact pre-area mask, grayscale and Gaussian.
    baseline, stages, _ = segment(image, 'B00.10', {key: params[key] for key in BASELINE}, True)
    raw = stages['pre_postprocessing_mask'] != 0
    # Reuse original labels even during preliminary filtering: no new components.
    count, original_labels, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    preliminary = stats[:, cv2.CC_STAT_AREA] >= params.get('preliminary_min_area', 32)
    preliminary[0] = False
    candidate = preliminary[original_labels]
    labels, skeleton, areas, lengths = prepare_components(candidate)
    strategy = params['strategy']
    if strategy == 'control':
        if params['control_method'] == 'B00.10':
            # Same historical area filter, avoiding repeated preprocessing.
            from .preprocessing import filter_components
            final, _ = filter_components(raw.astype(np.uint8), params['control_parameters']['min_area'], connectivity=8)
        else:
            final = segment(image, params['control_method'], params['control_parameters'])
        accepted = np.bincount(labels[final != 0], minlength=len(areas)) > 0
        accepted[0] = False
        structural = np.zeros_like(accepted)
        area = accepted.copy()
    else:
        final, accepted, structural, area = select_components(labels, areas, lengths, strategy,
                                                             params['min_skeleton_pixels'], params['min_area'])
        assert not np.any((final != 0) & ~candidate)
        assert np.array_equal(final != 0, accepted[labels])
        if strategy == 'B':
            assert not np.any((baseline != 0) & (final == 0))
    if not diagnostics:
        return final.astype(np.uint8)
    rejected = (labels != 0) & ~accepted[labels]
    active = np.arange(len(areas)) != 0
    values = {'components_before': int(active.sum()),
        'components_after': int(cv2.connectedComponents(final.astype(np.uint8), connectivity=8)[0]-1),
        'accepted_components': int(accepted.sum()), 'rejected_components': int((active & ~accepted).sum()),
        'accepted_area': int(areas[accepted].sum()), 'rejected_area': int(areas[active & ~accepted].sum()),
        'skeleton_pixels': int(lengths.sum()),
        'structural_only_components': int((accepted & structural & ~area).sum()),
        'area_only_components': int((accepted & ~structural & area).sum()),
        'both_criteria_components': int((accepted & structural & area).sum())}
    if strategy != 'control':
        assert values['components_after'] <= values['components_before']
    panels = [('rgb', 'RGB original', image), ('grayscale', 'Grayscale', stages['grayscale']),
              ('gaussian', 'Gaussian', stages['preprocessed']), ('raw_mask', 'Antes do filtro preliminar', raw.astype(np.uint8)),
              ('candidate_mask', 'Candidata após área ≥32', candidate.astype(np.uint8)),
              ('skeleton_mask', 'Esqueleto Zhang completo', skeleton.astype(np.uint8)),
              ('accepted_skeleton_mask', 'Esqueletos aceitos', (skeleton & accepted[labels]).astype(np.uint8)),
              ('rejected_skeleton_mask', 'Esqueletos rejeitados', (skeleton & rejected).astype(np.uint8)),
              ('accepted_mask', 'Componentes candidatos aceitos', accepted[labels].astype(np.uint8)),
              ('rejected_mask', 'Componentes candidatos rejeitados', rejected.astype(np.uint8)),
              ('final_mask', 'Máscara final', final), ('baseline_mask', 'E02.6-11 original', baseline),
              ('added_mask', 'Adicionados ao E02.6-11', ((final != 0) & (baseline == 0)).astype(np.uint8)),
              ('removed_mask', 'Removidos do E02.6-11', ((final == 0) & (baseline != 0)).astype(np.uint8))]
    return final.astype(np.uint8), {'differential_stages': panels, 'diagnostic_values': values,
        'structural_labels': labels, 'structural_areas': areas, 'structural_lengths': lengths,
        'structural_accepted': accepted, 'structural_criterion': structural, 'area_criterion': area,
        'structural_source': stages, 'structural_baseline': baseline, 'structural_strategy': strategy}, params


def structural_metrics(stages, truth, prediction):
    final, base, real = prediction != 0, stages['structural_baseline'] != 0, truth != 0
    added, removed = final & ~base, base & ~final
    values = dict(stages['diagnostic_values'])
    for name, mask in (('added', added), ('removed', removed)):
        values.update({name+'_pixels': int(mask.sum()), name+'_tp': int((mask & real).sum()),
                       name+'_fp': int((mask & ~real).sum())})
        assert values[name+'_tp'] + values[name+'_fp'] == values[name+'_pixels']
    if stages['structural_strategy'] == 'B':
        assert not removed.any()
        assert (final & real).sum() >= (base & real).sum()
        assert (final & ~real).sum() >= (base & ~real).sum()
    return {**values, **structural_ratios(values)}


def structural_ratios(values):
    return {key: values[a] / values[b] if values[b] else None
            for key, (a, b) in STRUCTURAL_RATIOS.items()}


def summarize_structural(rows):
    values = {key: sum(row[key] for row in rows) for key in STRUCTURAL_COUNTS}
    return {**values, **structural_ratios(values)}


def component_rows(stages, truth):
    labels = stages['structural_labels']
    areas, lengths, accepted = (stages[key] for key in
        ('structural_areas', 'structural_lengths', 'structural_accepted'))
    tp = np.bincount(labels[truth != 0], minlength=len(areas))
    structural, area = stages['structural_criterion'], stages['area_criterion']
    return [{'ID': i, 'Área': int(areas[i]), 'Pixels do esqueleto': int(lengths[i]),
             'Área/extensão': float(areas[i]/lengths[i]) if lengths[i] else None,
             'Situação': 'aceito' if accepted[i] else 'rejeitado',
             'Critério': ('controle histórico' if stages['structural_strategy'] == 'control' else
                 'ambos' if structural[i] and area[i] and accepted[i] else
                 'estrutural' if structural[i] and accepted[i] else
                 'área' if area[i] and accepted[i] else 'nenhum'),
             'TP': int(tp[i]), 'FP': int(areas[i]-tp[i])} for i in range(1, len(areas))]
