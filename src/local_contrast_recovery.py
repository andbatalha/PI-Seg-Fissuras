"""E10.3 seed area and marker-constrained local contrast recovery."""
from copy import deepcopy

import cv2
import numpy as np

from .growth_control import growth_configurations, segment_growth
from .hysteresis import reconstruct
from .preprocessing import gaussian, grayscale

A_FIELDS = ('seed_components', 'seed_pixels', 'initial_components', 'm5_tp', 'm5_fp',
            'm15_tp', 'm15_fp', 'spatial_lost_tp', 'selection_removed_tp', 'fn_absent_m15',
            'selection_rejected_components')
B_FIELDS = ('candidate_pixels', 'candidate_tp', 'candidate_fp', 'added_pixels', 'added_tp', 'added_fp',
            'reference_fn', 'recovered_absent_m15', 'recovered_after_spatial_loss',
            'recovered_after_selection_loss')
RATIOS = {'added_precision': ('added_tp','added_pixels'), 'reference_fn_recovered': ('added_tp','reference_fn')}
FIELDS = A_FIELDS + B_FIELDS + tuple(RATIOS)


def local_contrast_configurations(group=None):
    variants = {'A': ({'seed_area':2048}, {'seed_area':1024}),
                'B': tuple({'aux_sigma':2, 'kernel_size':63, 'threshold':n, 'max_steps':32} for n in (30,20)),
                'CTRL': ({},)}
    if group is not None and group not in variants:
        raise ValueError('Grupo E10.3 inválido')
    reference = growth_configurations('B')[1]['parameters']
    return [dict(id=f'E10.3-{name}-{i:02d}', method='E10.3', groups=[f'E10.3-{name}'],
                 parameters=dict(params, group=name, reference=deepcopy(reference)))
            for name, plans in variants.items() if group in (None,name) for i,params in enumerate(plans,1)]


def black_hat(image, sigma, size):
    smooth = gaussian(grayscale(image), sigma)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size,size))
    closed = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, kernel)
    return smooth, closed, cv2.subtract(closed, smooth)


def recover(marker, response, threshold, max_steps):
    weak = response >= threshold
    final = reconstruct(marker, marker | weak, 8, max_steps)[0]
    assert not np.any(marker & ~final) and not np.any(final & ~(marker | weak))
    return final, weak


def segment_local_contrast(image, params, diagnostics):
    from .segmentation import segment
    if not params:
        params = local_contrast_configurations('A')[0]['parameters']
    group = params['group']
    reference = deepcopy(params['reference'])
    if group == 'CTRL' and not diagnostics:
        return segment(image,'E10.1',reference)
    if group == 'A':
        reference['hysteresis']['seed_parameters']['min_area'] = params['seed_area']
    if group == 'CTRL':
        initial, stages, _ = segment(image,'E10.1',reference,True)
    elif diagnostics:
        initial, stages, _ = segment_growth(image, reference, True, include_seed=True)
    else:
        initial = segment_growth(image, reference, False)
    marker = initial != 0
    final = marker
    if group == 'B' and (marker.any() or diagnostics):
        smooth, closed, response = black_hat(image,params['aux_sigma'],params['kernel_size'])
        final, weak = recover(marker,response,params['threshold'],params['max_steps'])
    if not diagnostics:
        return final.astype(np.uint8)
    panels = list(stages['differential_stages'])
    stages = {**stages,'local_group':group,'local_reference':marker}
    if group == 'B':
        stages['local_weak'] = weak
        panels[-1] = ('reference_final_mask','Seleção estrutural da referência',initial)
        panels.extend([('aux_smooth','Gaussian auxiliar',smooth),('aux_closing','Fechamento em cinza',closed),
                       ('black_hat','Black-Hat na escala original',response),
                       ('weak_mask','Candidatos W',weak.astype(np.uint8)),
                       ('recovered_mask','Acréscimos por contraste local',(final & ~marker).astype(np.uint8)),
                       ('final_mask','Máscara final',final.astype(np.uint8))])
    stages['differential_stages'] = panels
    return final.astype(np.uint8),stages,params


def local_metrics(stages, truth, prediction):
    group = stages['local_group']
    real, final = truth != 0, prediction != 0
    growth = stages['growth']
    m5,m15 = growth['m5'],growth['m15']
    middle = stages['fusion_intermediate']
    counts = {}
    if group == 'A':
        seed = stages['growth_seed']
        components = cv2.connectedComponents(seed.astype(np.uint8),connectivity=8)[0]-1
        details = stages['fusion_components']
        raw = stages['growth_raw_seed']
        initial_components = cv2.connectedComponents(raw.astype(np.uint8),connectivity=8)[0]-1
        counts.update(seed_components=components, seed_pixels=int(np.count_nonzero(seed)), initial_components=initial_components,
                      m5_tp=int((m5 & real).sum()), m5_fp=int((m5 & ~real).sum()),
                      m15_tp=int((m15 & real).sum()), m15_fp=int((m15 & ~real).sum()),
                      spatial_lost_tp=int((m15 & ~middle & real).sum()),
                      selection_removed_tp=int((middle & ~final & real).sum()),
                      fn_absent_m15=int((real & ~m15).sum()),
                      selection_rejected_components=int((~details['accepted'][1:]).sum()))
    elif group == 'B':
        marker = stages['local_reference']
        candidates = stages['local_weak'] & ~marker
        added = final & ~marker
        tp = added & real
        counts.update(candidate_pixels=int(candidates.sum()),candidate_tp=int((candidates & real).sum()),
                      candidate_fp=int((candidates & ~real).sum()),added_pixels=int(added.sum()),
                      added_tp=int(tp.sum()),added_fp=int((added & ~real).sum()),reference_fn=int((real & ~marker).sum()),
                      recovered_absent_m15=int((tp & ~m15).sum()),
                      recovered_after_spatial_loss=int((tp & m15 & ~middle).sum()),
                      recovered_after_selection_loss=int((tp & middle).sum()))
        assert counts['added_tp']+counts['added_fp'] == counts['added_pixels']
        assert counts['added_tp'] == sum(counts[k] for k in ('recovered_absent_m15','recovered_after_spatial_loss',
                                                           'recovered_after_selection_loss'))
    return {**counts, **ratios(counts)}


def ratios(counts):
    return {key: counts[a]/counts[b] if counts[b] else None for key,(a,b) in RATIOS.items() if b in counts}


def summarize_local(rows):
    counts = {key:sum(row[key] for row in rows) for key in A_FIELDS+B_FIELDS if key in rows[0]}
    return {**counts, **ratios(counts)}
