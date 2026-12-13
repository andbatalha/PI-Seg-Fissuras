"""E08.1 fusion and whole-component selection."""
from copy import deepcopy

import numpy as np

from .adaptive_refinement import AUXILIARIES, BASE
from .structural_filter import prepare_components

SOURCES = {'M': ('E04.2', BASE), 'G': AUXILIARIES['S05'], 'D': AUXILIARIES['S06'],
           'R': AUXILIARIES['S07'], 'F': ('E06.4', dict(filter='guided', contrast_offset=35,
           min_area=4096, connectivity=8, radius=16, epsilon=0.009611687812379853))}
FUSIONS = {'G': 'G', 'D': 'D', 'R': 'R', 'F': 'F', 'intersection': 'GD', 'votes': 'GDF'}


def fusion_configurations(group=None):
    plans = {
        'A': [{'fusion': name} for name in FUSIONS],
        'B': [{'selection': [length, support]} for length, support in ((256,.10),(256,.25),(128,.25))],
        'C': [{'fusion': name, 'selection': [256,.25]} for name in ('R','intersection','votes')],
    }
    if group in (None, 'CTRL'):
        from .skeleton_connections import connection_configurations
        plans['CTRL'] = [{'control': ref} for ref in (SOURCES['M'], ('E04.2', dict(BASE, threshold_delta=15)),
                         ('E07.2', connection_configurations('A')[-1]['parameters']))]
    if group is not None and group not in plans:
        raise ValueError('Grupo E08.1 inválido')
    configs = []
    for name, variants in plans.items():
        if group not in (None, name):
            continue
        for index, params in enumerate(variants, 1):
            needed = set(FUSIONS.get(params.get('fusion'), ''))
            if 'selection' in params:
                needed.update('GD')
            sources = {key: {'method': method, 'parameters': deepcopy(values)}
                       for key, (method, values) in SOURCES.items() if key in needed or key == 'M'}
            params = deepcopy(params)
            if 'control' in params:
                params['control'] = dict(zip(('method','parameters'), params['control']))
            configs.append(dict(id=f'E08.1-{name}-{index:02d}', method='E08.1', groups=[f'E08.1-{name}'],
                                parameters=dict(params, sources=sources)))
    return configs


def fuse(masks, params):
    main = masks['M']
    mode = params.get('fusion')
    intermediate = main.copy()
    votes = None
    if mode == 'votes':
        votes = sum(masks[key].astype(np.uint8) for key in 'GDF')
        intermediate |= votes >= 2
    elif mode == 'intersection':
        votes = masks['G'].astype(np.uint8) + masks['D'].astype(np.uint8)
        intermediate |= votes == 2
    elif mode:
        intermediate |= masks[mode]
    assert not np.any(main & ~intermediate)
    assert not np.any(intermediate & ~np.logical_or.reduce(list(masks.values())))
    details = None
    final = intermediate
    if 'selection' in params:
        minimum_length, minimum_support = params['selection']
        labels, skeleton, areas, lengths = prepare_components(intermediate)
        differential = {key: masks[key] for key in ('G', 'D') if key in masks}
        if not differential:
            raise ValueError('A seleção estrutural exige pelo menos uma máscara diferencial (G ou D).')
        differential['E'] = np.logical_or.reduce(list(differential.values()))
        shared = {key: np.bincount(labels[mask], minlength=len(areas)) for key, mask in differential.items()}
        support = np.divide(shared['E'], areas, out=np.zeros(len(areas)), where=areas != 0)
        structure, evidence = lengths >= minimum_length, support >= minimum_support
        structure[0] = evidence[0] = False
        accepted = structure | evidence
        final = accepted[labels]
        assert not np.any(final & ~intermediate)
        details = dict(labels=labels, skeleton=skeleton, areas=areas, lengths=lengths, shared=shared,
                       support=support, structure=structure, evidence=evidence, accepted=accepted)
    return final, intermediate, votes, details


def segment_fusion(image, params, diagnostics):
    from .segmentation import segment
    if not params:
        params = fusion_configurations('A')[0]['parameters']
    def run(source):
        return segment(image, source['method'], source['parameters']) != 0
    control = params.get('control')
    if control and not diagnostics:
        return run(control).astype(np.uint8)
    masks = {key: run(source) for key, source in params['sources'].items()}
    final, intermediate, votes, details = fuse(masks, params)
    if control:
        final = masks['M'] if control == params['sources']['M'] else run(control)
        intermediate = final
    final = final.astype(np.uint8)
    if not diagnostics:
        return final
    panels = [('rgb','RGB original',image)]
    panels.extend((key+'_mask', 'Máscara '+key, mask.astype(np.uint8)) for key, mask in masks.items())
    if votes is not None:
        voters = FUSIONS[params['fusion']]
        panels.append(('consensus', 'Votos ' + ' + '.join(voters), votes*(255//len(voters))))
    panels.append(('intermediate_mask','Máscara intermediária',intermediate.astype(np.uint8)))
    if details is not None:
        panels.extend([('skeleton_mask','Esqueleto candidato',details['skeleton'].astype(np.uint8)),
                       ('accepted_mask','Componentes aceitos',final),
                       ('rejected_mask','Componentes rejeitados',(intermediate & (final == 0)).astype(np.uint8))])
    panels.append(('final_mask','Máscara final',final))
    return final, dict(differential_stages=panels, fusion_masks=masks, fusion_intermediate=intermediate,
                       fusion_votes=votes, fusion_components=details, fusion_control=bool(control)), params


def change_counts(before, after, truth, prefix):
    result = {}
    for name, mask in (('added', after & ~before), ('removed', before & ~after)):
        key = prefix + name
        result.update({key+'_pixels': int(mask.sum()), key+'_tp': int((mask & truth).sum()),
                       key+'_fp': int((mask & ~truth).sum())})
        assert result[key+'_tp'] + result[key+'_fp'] == result[key+'_pixels']
    assert int((after & truth).sum()) - int((before & truth).sum()) == result[prefix+'added_tp']-result[prefix+'removed_tp']
    assert int((after & ~truth).sum()) - int((before & ~truth).sum()) == result[prefix+'added_fp']-result[prefix+'removed_fp']
    return result


RATIOS = {prefix+name: (prefix+a, prefix+b) for prefix in ('','recovery_','selection_')
          for name,a,b in (('added_precision','added_tp','added_pixels'),('removed_fp_fraction','removed_fp','removed_pixels'))}
FIELDS = tuple(prefix+name+'_'+kind for prefix in ('','recovery_','selection_')
               for name in ('added','removed') for kind in ('pixels','tp','fp')) + tuple(RATIOS) + (
               'components_before','components_after','structure_only','support_only','both','rejected_components','rejected_area')
HISTOGRAM_EDGES = [0, .10, .25, .50, .75, 1]


def ratios(counts):
    return {key: counts[a]/counts[b] if counts.get(b) else None
            for key,(a,b) in RATIOS.items() if b in counts}


def fusion_metrics(stages, truth, prediction):
    masks = stages['fusion_masks']
    main, intermediate, final, real = masks['M'], stages['fusion_intermediate'], prediction != 0, truth != 0
    result = change_counts(main, final, real, '')
    if not stages['fusion_control']:
        result.update(change_counts(main, intermediate, real, 'recovery_'))
        result.update(change_counts(intermediate, final, real, 'selection_'))
    aux = {}
    for key, mask in masks.items():
        if key == 'M':
            continue
        extra = mask & ~main
        aux[key] = dict(TP=int((mask & real).sum()), FP=int((mask & ~real).sum()),
                        FN=int((~mask & real).sum()), TN=int((~mask & ~real).sum()),
                        extra_tp=int((extra & real).sum()), extra_fp=int((extra & ~real).sum()),
                        shared=int((mask & main).sum()))
    histograms = {}
    details = stages['fusion_components']
    if details is not None:
        accepted, structure, evidence = (details[k] for k in ('accepted','structure','evidence'))
        rejected = ~accepted.copy()
        rejected[0] = False
        result.update(components_before=len(accepted)-1, components_after=int(accepted.sum()),
                      structure_only=int((structure & ~evidence).sum()), support_only=int((evidence & ~structure).sum()),
                      both=int((structure & evidence).sum()), rejected_components=int(rejected.sum()),
                      rejected_area=int(details['areas'][rejected].sum()))
        for key, subset in [('accepted',accepted),('rejected',rejected)]:
            histograms[key] = np.histogram(details['support'][subset], bins=HISTOGRAM_EDGES)[0].tolist()
    votes = stages['fusion_votes']
    consensus = ({str(i): int(((votes == i) & ~main).sum()) for i in range(1, 1+sum(k in masks for k in 'GDF'))}
                 if votes is not None else {})
    return {**result, **ratios(result), 'fusion_diagnostics': dict(auxiliary=aux, consensus=consensus,
                                                                  support_histograms=histograms)}


def summarize_fusion(rows):
    counts = {key: sum(row[key] for row in rows) for key in FIELDS if key not in RATIOS and key in rows[0]}
    aux, votes, hist = {}, {}, {}
    for row in rows:
        diag = row['fusion_diagnostics']
        for key, values in diag['auxiliary'].items():
            totals = aux.setdefault(key, {})
            for field, value in values.items():
                totals[field] = totals.get(field, 0) + value
        for key, value in diag['consensus'].items():
            votes[key] = votes.get(key, 0) + value
        for key, values in diag['support_histograms'].items():
            hist[key] = [a+b for a,b in zip(hist.get(key, [0]*len(values)), values)]
    for values in aux.values():
        total = values['extra_tp']+values['extra_fp']
        values['extra_precision'] = values['extra_tp']/total if total else None
    return {**counts, **ratios(counts), 'auxiliary': aux, 'consensus': votes,
            'support_histogram_edges': HISTOGRAM_EDGES, 'support_histograms': hist}


def component_table(details):
    shared = details['shared']
    return [{'ID': i, 'Área': int(details['areas'][i]), 'Esqueleto': int(details['lengths'][i]),
             **{f'Pixels em comum com {key}': int(shared[key][i]) for key in ('G', 'D') if key in shared},
             'Suporte': float(details['support'][i]), 'Aceito': bool(details['accepted'][i]),
             'Critério': 'ambos' if details['structure'][i] and details['evidence'][i] else
             'estrutura' if details['structure'][i] else 'suporte' if details['evidence'][i] else 'nenhum'}
            for i in range(1,len(details['areas']))]
