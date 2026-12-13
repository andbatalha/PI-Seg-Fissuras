"""E10.1 lateral growth control with conditional structural recovery."""
import cv2
import numpy as np
from skimage.morphology import skeletonize

from . import consensus_fusion as fusion
from .candidate_recovery import recovery_configurations
from .hysteresis import reconstruct, weak_candidates_a

REGIONS = ('available', 'recovered', 'rejected', 'near_only', 'extension_only', 'both', 'fallback_added', 'selection_removed')
COUNTS = ('m5_pixels', 'm15_pixels', 'near_allowed', 'extension_allowed', 'overlap_allowed',
          'spatially_rejected', 'disconnected', 'segments', 'valid_segments', 'fallbacks',
          'before_selection', 'after_selection') + tuple(f'{name}_{kind}' for name in REGIONS for kind in ('pixels','tp','fp'))
RATIOS = {'near_precision': ('near_only_tp','near_only_pixels'),
          'extension_precision': ('extension_only_tp','extension_only_pixels'),
          'both_precision': ('both_tp','both_pixels'),
          'available_tp_preserved': ('recovered_tp','available_tp'),
          'available_fp_rejected': ('rejected_fp','available_fp')}
FIELDS = tuple(dict.fromkeys((*fusion.FIELDS, *COUNTS, *RATIOS)))


def growth_configurations(group=None):
    controls = recovery_configurations('A')[1:]
    plans = {'A': [{'delta': d} for d in (8,10,12)],
             'B': [{'radius': r} for r in (2,4)],
             'C': [{'radius': r, 'extension_radius': e, 'min_extension_skeleton_pixels':16}
                   for r,e in ((2,3),(2,5),(4,5))],
             'CTRL': [{'control': c['parameters']} for c in controls]}
    if group is not None and group not in plans:
        raise ValueError('Grupo E10.1 inválido')
    return [dict(id=f'E10.1-{g}-{i:02d}', method='E10.1', groups=[f'E10.1-{g}'],
                 parameters=dict(p, group=g, hysteresis=fusion.SOURCES['M'][1],
                                 median=fusion.SOURCES['D'][1], selection=[256,.25]))
            for g, variants in plans.items() if group in (None,g)
            for i,p in enumerate(variants,1)]


def distance_to(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def limit_growth(m5, m15, params):
    if np.any(m5 & ~m15):
        raise ValueError('Violação de inclusão E10.1: M5 contém pixels ausentes de M15.')
    q = m15 & ~m5
    near = np.zeros_like(q)
    extension = near.copy()
    permissive = external = valid = distance = None
    segments = valid_segments = 0
    fallback = bool(q.any() and not m5.any())
    allowed = m15 if fallback else m5
    middle = allowed
    if q.any() and not fallback:
        distance = distance_to(m5)
        near = q & (distance <= params['radius'])
        if 'extension_radius' in params:
            permissive = skeletonize(m15, method='zhang')
            external = permissive & (distance > params['radius'])
            count, labels = cv2.connectedComponents(external.astype(np.uint8), connectivity=8)
            sizes = np.bincount(labels.ravel(), minlength=count)
            keep = sizes >= params['min_extension_skeleton_pixels']
            keep[0] = False
            valid = keep[labels]
            segments, valid_segments = count-1, int(keep.sum())
            if valid.any():
                extension = q & (distance_to(valid) <= params['extension_radius'])
        allowed = m5 | near | extension
        middle = reconstruct(m5, allowed, 8)[0]
    assert not np.any(m5 & ~middle) and not np.any(middle & ~(allowed & m15))
    return middle, dict(m5=m5,m15=m15,q=q,near=near,extension=extension,allowed=allowed,
                        distance=distance,permissive=permissive,external=external,valid=valid,
                        segments=segments,valid_segments=valid_segments,fallback=fallback)


def hysteresis_masks(image, params, deltas, *, include_seed=False):
    from .segmentation import segment
    strong, stages, _ = segment(image, params['seed_method'], params['seed_parameters'], True)
    masks = [reconstruct(strong, weak_candidates_a(stages, delta)[2], params['connectivity'],
                        params['max_steps'])[0] for delta in deltas]
    return (masks, strong, stages['pre_postprocessing_mask']) if include_seed else masks


def segment_growth(image, params, diagnostics, *, include_seed=False):
    from .segmentation import segment
    if not params:
        params = growth_configurations('A')[0]['parameters']
    if 'control' in params:
        result = segment(image, 'E08.2', params['control'], diagnostics)
        if not diagnostics:
            return result
        mask, stages, _ = result
        return mask, stages, params
    growth = seed = raw_seed = None
    if params['group'] == 'A':
        middle, = hysteresis_masks(image, params['hysteresis'], [params['delta']])
    else:
        if include_seed:
            (m5,m15), seed, raw_seed = hysteresis_masks(image, params['hysteresis'], [5,15], include_seed=True)
        else:
            m5,m15 = hysteresis_masks(image, params['hysteresis'], [5,15])
        middle, growth = limit_growth(m5,m15,params)
    median = segment(image, 'E06.2', params['median']) != 0
    final, _, _, details = fusion.fuse({'M':middle,'D':median}, {'selection':params['selection']})
    final = final.astype(np.uint8)
    if not diagnostics:
        return final
    panels = [('rgb','RGB original',image)]
    if seed is not None:
        panels.append(('seed_mask','Sementes iniciais',seed))
    if growth is not None:
        for key,title in [('m5','Conservadora M5'),('m15','Permissiva M15'),('q','Acréscimos disponíveis Q'),
                          ('near','Expansão próxima'),('permissive','Esqueleto permissivo'),
                          ('external','Segmentos externos'),('valid','Segmentos válidos'),
                          ('extension','Recuperação estrutural'),('allowed','Máscara permitida')]:
            if growth[key] is not None:
                panels.append((key+'_mask',title,growth[key].astype(np.uint8)))
        if growth['distance'] is not None:
            panels.append(('distance','Distância euclidiana até M5 em pixels',growth['distance']))
    panels.extend([('middle_mask','Antes da seleção estrutural',middle.astype(np.uint8)),
                   ('D_mask','Evidência mediana D',median.astype(np.uint8)),
                   ('accepted_mask','Componentes aceitos',final),
                   ('rejected_mask','Componentes rejeitados',(middle & (final == 0)).astype(np.uint8)),
                   ('final_mask','Máscara final',final)])
    masks = {'M':middle if growth is None else growth['m5'],'D':median}
    return final, dict(differential_stages=panels,growth=growth,growth_seed=seed,growth_raw_seed=raw_seed,fusion_masks=masks,
                       fusion_votes=None,fusion_components=details,fusion_intermediate=middle,
                       fusion_control=False), params


def growth_metrics(stages, truth, prediction):
    if 'growth' not in stages:
        from .candidate_recovery import recovery_metrics
        return recovery_metrics(stages, truth, prediction)
    values = fusion.fusion_metrics(stages, truth, prediction)
    growth = stages['growth']
    middle, real = stages['fusion_intermediate'], truth != 0
    masks = {'selection_removed': middle & (prediction == 0)}
    values.update(before_selection=int(middle.sum()), after_selection=int(np.count_nonzero(prediction)))
    if growth is not None:
        m5,m15,q,near,extension,allowed = (growth[k] for k in ('m5','m15','q','near','extension','allowed'))
        added = middle & q
        masks.update(available=q,recovered=added,rejected=q & ~middle,near_only=added & near & ~extension,
                     extension_only=added & extension & ~near,both=added & near & extension,
                     fallback_added=added & ~(near | extension))
        values.update(m5_pixels=int(m5.sum()),m15_pixels=int(m15.sum()),near_allowed=int(near.sum()),
                      extension_allowed=int(extension.sum()),overlap_allowed=int((near & extension).sum()),
                      spatially_rejected=int((q & ~allowed).sum()),disconnected=int((allowed & ~middle).sum()),
                      segments=growth['segments'],valid_segments=growth['valid_segments'],fallbacks=int(growth['fallback']))
        assert sum(int(masks[k].sum()) for k in ('near_only','extension_only','both','fallback_added')) == int(added.sum())
    for name,mask in masks.items():
        values.update({name+'_pixels':int(mask.sum()),name+'_tp':int((mask & real).sum()),
                       name+'_fp':int((mask & ~real).sum())})
    return {**values, **ratios(values)}


def ratios(values):
    return {key: values[a]/values[b] if values[b] else None
            for key,(a,b) in RATIOS.items() if b in values}


def summarize_growth(rows):
    totals = {key:sum(row[key] for row in rows) for key in COUNTS if key in rows[0]}
    return {**fusion.summarize_fusion(rows), **totals, **ratios(totals)}
