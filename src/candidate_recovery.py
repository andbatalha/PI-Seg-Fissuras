"""E08.2: recovery of whole Guided Filter candidates."""
from copy import deepcopy

import cv2
import numpy as np

from . import consensus_fusion as fusion
from .structural_filter import prepare_components

EXTRA = ('guided_candidates', 'overlap_components', 'near_components', 'rejected_support',
         'recovered_area', 'recovered_below_4096', 'potential_tp', 'potential_fp', 'baseline_fn',
         'overlap_area', 'near_area', 'overlap_added_tp', 'overlap_added_fp',
         'near_added_tp', 'near_added_fp', 'fn_recovered')
RATIOS = {'potential_fn_fraction': ('potential_tp', 'baseline_fn'),
          'overlap_precision': ('overlap_added_tp', 'overlap_added_pixels'),
          'near_precision': ('near_added_tp', 'near_added_pixels')}
FIELDS = fusion.FIELDS + EXTRA + ('overlap_added_pixels', 'near_added_pixels') + tuple(RATIOS)


def recovery_configurations(group=None):
    plans = {'A': [(15,'GD'), (15,'D'), (5,'D')], 'B': [1,2,3], 'C': [2], 'CTRL': [1,2,3]}
    if group is not None and group not in plans:
        raise ValueError('Grupo E08.2 inválido')
    configs = []
    for name, variants in plans.items():
        if group not in (None, name):
            continue
        for index, variant in enumerate(variants, 1):
            params = {'group': name, 'main_delta': 5, 'selection': [256,.25],
                      'preliminary_area': 32, 'max_distance': 16, 'min_length': 64,
                      'min_median_support': .10}
            keys = 'M'
            if name == 'A':
                params['main_delta'], evidence = variant
                keys += evidence
            elif name in ('B','C'):
                params['recovery'] = variant
                keys += 'F'
                if name == 'C':
                    keys += 'GD'
                elif variant == 3:
                    keys += 'D'
            elif variant == 3:
                source = fusion.fusion_configurations('B')[1]
                params['control'] = dict(method=source['method'], parameters=source['parameters'])
            else:
                method, values = fusion.SOURCES['M']
                params['control'] = dict(method=method, parameters=dict(values, threshold_delta=5 if variant == 1 else 15))
            params['sources'] = {key: dict(method=fusion.SOURCES[key][0], parameters=deepcopy(fusion.SOURCES[key][1]))
                                 for key in keys}
            configs.append(dict(id=f'E08.2-{name}-{index:02d}', method='E08.2',
                                groups=[f'E08.2-{name}'], parameters=params))
    return configs


def recover(main, guided, raw_median, params):
    labels, skeleton, areas, lengths = prepare_components(guided)
    shared = np.bincount(labels[main], minlength=len(areas))
    overlap = shared > 0
    overlap[0] = False
    distances = np.full(len(areas), np.inf)
    if main.any():
        distance = cv2.distanceTransform((~main).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        np.minimum.at(distances, labels.ravel(), distance.ravel())
    distances[0] = np.inf
    close = (~overlap & (distances <= params['max_distance']) & (lengths >= params['min_length'])
             if params['recovery'] >= 2 else np.zeros_like(overlap))
    support = None
    rejected_support = np.zeros_like(close)
    if raw_median is not None:
        hits = np.bincount(labels[raw_median], minlength=len(areas))
        support = np.divide(hits, areas, out=np.zeros(len(areas)), where=areas != 0)
        rejected_support = close & (support < params['min_median_support'])
        close &= ~rejected_support
    accepted = overlap | close
    fused = main | accepted[labels]
    assert not np.any(main & ~fused) and not np.any(fused & ~(main | guided))
    return fused, dict(labels=labels, skeleton=skeleton, areas=areas, lengths=lengths,
                       shared=shared, distances=distances, support=support, accepted=accepted,
                       overlap=overlap, close=close, rejected_support=rejected_support)


def segment_recovery(image, params, diagnostics):
    from .segmentation import segment
    if not params:
        params = recovery_configurations('A')[0]['parameters']
    sources = params['sources']
    def run(key, **changes):
        source = sources[key]
        return segment(image, source['method'], dict(source['parameters'], **changes)) != 0
    control = params.get('control')
    if control and not diagnostics:
        return segment(image, control['method'], control['parameters'])
    m5 = run('M')
    main = m5 if params['main_delta'] == 5 else run('M', threshold_delta=params['main_delta'])
    masks = {'M': m5}
    group = params['group']
    for key in ('G','D'):
        if key in sources and not (key == 'D' and group == 'B'):
            masks[key] = run(key)
    guided = raw_guided = raw_median = recovery = selection = None
    intermediate = main
    if 'F' in sources:
        source = sources['F']
        f32, stages, _ = segment(image, source['method'],
                                 dict(source['parameters'], min_area=params['preliminary_area']), True)
        guided = f32 != 0
        raw_guided = stages['pre_postprocessing_mask'] != 0
        if group == 'B' and params['recovery'] == 3:
            raw_median = run('D', min_area=0)
            masks['D_raw'] = raw_median
        intermediate, recovery = recover(main, guided, raw_median, params)
    final = intermediate
    if group in ('A','C'):
        final, _, _, selection = fusion.fuse({**masks, 'M': intermediate}, {'selection': params['selection']})
    if control:
        final = m5 if control == sources['M'] else segment(image, control['method'], control['parameters']) != 0
    final = final.astype(np.uint8)
    if not diagnostics:
        return final
    panels = [('rgb','RGB original',image), ('main_mask','Máscara principal',main.astype(np.uint8)),
              ('baseline_mask','Referência líquida M5',m5.astype(np.uint8))]
    panels.extend((key+'_mask', 'Evidência '+key, mask.astype(np.uint8)) for key,mask in masks.items() if key != 'M')
    if recovery is not None:
        labels, accepted = recovery['labels'], recovery['accepted']
        panels.extend([('guided_raw_mask','Guided antes da área',raw_guided.astype(np.uint8)),
                       ('guided_mask','Guided F32',guided.astype(np.uint8)),
                       ('guided_skeleton_mask','Esqueleto F32',recovery['skeleton'].astype(np.uint8)),
                       ('guided_accepted_mask','Candidatos recuperados',accepted[labels].astype(np.uint8)),
                       ('guided_rejected_mask','Candidatos rejeitados',((labels != 0) & ~accepted[labels]).astype(np.uint8))])
    panels.append(('intermediate_mask','Máscara intermediária',intermediate.astype(np.uint8)))
    if selection is not None:
        panels.extend([('selection_skeleton_mask','Esqueleto da seleção',selection['skeleton'].astype(np.uint8)),
                       ('selection_accepted_mask','Componentes mantidos',final),
                       ('selection_rejected_mask','Componentes removidos',(intermediate & (final == 0)).astype(np.uint8))])
    panels.append(('final_mask','Máscara final',final))
    return final, dict(differential_stages=panels, fusion_masks=masks, fusion_components=selection,
                       fusion_intermediate=intermediate, fusion_control=bool(control), fusion_votes=None,
                       recovery_main=main, recovery_components=recovery, recovery_guided=guided), params


def recovery_metrics(stages, truth, prediction):
    real = truth != 0
    m5 = stages['fusion_masks']['M']
    main, middle = stages['recovery_main'], stages['fusion_intermediate']
    values = fusion.fusion_metrics(stages, truth, prediction)
    if not stages['fusion_control']:
        values.update(fusion.change_counts(main, middle, real, 'recovery_'))
        values.update(fusion.ratios(values))
    details = stages['recovery_components']
    if details is None:
        return values
    labels, accepted, areas = (details[key] for key in ('labels','accepted','areas'))
    potential = stages['recovery_guided'] & ~m5
    values.update(guided_candidates=len(accepted)-1, overlap_components=int(details['overlap'].sum()),
                  near_components=int(details['close'].sum()), rejected_support=int(details['rejected_support'].sum()),
                  recovered_area=int(areas[accepted].sum()), recovered_below_4096=int((accepted & (areas < 4096)).sum()),
                  potential_tp=int((potential & real).sum()), potential_fp=int((potential & ~real).sum()),
                  baseline_fn=int((real & ~m5).sum()), fn_recovered=int((middle & ~m5 & real).sum()))
    for name, subset in [('overlap',details['overlap']),('near',details['close'])]:
        added = subset[labels] & ~m5
        values.update({name+'_area': int(areas[subset].sum()), name+'_added_pixels': int(added.sum()),
                       name+'_added_tp':int((added & real).sum()), name+'_added_fp':int((added & ~real).sum())})
    return {**values, **extra_ratios(values)}


def extra_ratios(values):
    return {key: values[a]/values[b] if values[b] else None
            for key,(a,b) in RATIOS.items() if b in values}


def summarize_recovery(rows):
    totals = {key: sum(row[key] for row in rows) for key in (*EXTRA,'overlap_added_pixels','near_added_pixels')
              if key in rows[0]}
    return {**fusion.summarize_fusion(rows), **totals, **extra_ratios(totals)}


def recovery_table(details):
    rows = []
    for i in range(1,len(details['areas'])):
        distance = details['distances'][i]
        reason = ('sobreposição' if details['overlap'][i] else 'proximidade e estrutura' if details['close'][i]
                  else 'suporte insuficiente' if details['rejected_support'][i] else 'fora dos critérios')
        rows.append({'ID': i, 'Área': int(details['areas'][i]), 'Esqueleto': int(details['lengths'][i]),
                     'Sobreposição M5': int(details['shared'][i]), 'Distância': float(distance) if np.isfinite(distance) else None,
                     'Suporte': None if details['support'] is None else float(details['support'][i]),
                     'Aceito': bool(details['accepted'][i]), 'Motivo': reason})
    return rows
