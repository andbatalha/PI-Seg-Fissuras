"""Parameter sweeps: original algorithms, independent configurations and checkpoints."""
import csv
import io
import json
import time
import itertools
from datetime import datetime, timezone
from pathlib import Path

from .segmentation import DEFAULTS
from .evaluation import ISOLATED_FIELDS, ISOLATED_METHODS, RECOVERY_FIELDS, summarize_evaluation

GROUPS = {
    'E02.1': ('sigma', [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]),
    'E02.2': ('contrast_offset', [10, 15, 20, 25, 30, 35, 40, 50]),
    'E02.3': ('min_area', [32, 64, 128, 262, 512, 1024, 2048]),
    'E02.4': ('connectivity', [4, 8]),
}
GROUPS['E02.5-B'] = {
    'E02.5-B': ('__cartesian__', {
        'sigma': [8, 10, 14], 'contrast_offset': [25, 35, 42],
        'min_area': [262, 2048, 4096, 8192], 'connectivity': [8]})}
GROUPS['E02.6'] = {
    'E02.6': ('__cartesian__', {'sigma':[4,6], 'contrast_offset':[25,35],
        'min_area':[2048,4096,8192], 'connectivity':[8]})}
GROUPS['E03.1-A']={'E03.1-A':('__cartesian__',{'sigma':[4,6],'contrast_offset':[35],
    'min_area':[4096],'min_axis_ratio':[2,3,4],'connectivity':[8],'geometric_mode':['and']})}
GROUPS['E03.1-B']={'E03.1-B':('__cartesian__',{'sigma':[4,6],'contrast_offset':[35],
    'high_area':[4096],'low_area':[262,1024],'min_axis_ratio':[2,3,4],
    'connectivity':[8],'geometric_mode':['or']})}
GROUPS['E03.1-C']={'E03.1-C':('__cartesian__',{'sigma':[4,6],'contrast_offset':[35],
    'min_area':[262,1024],'connectivity':[8]})}


E06_GROUPS = {
    f'E06.1-{group}': ('__cartesian__', {
        'detail_sigma': [0] if group == 'C' else [0, 2],
        'background_sigma': [16, 32, 64],
        'threshold_mode': 'full' if group == 'A' else 'below_mean',
        'min_area': 0 if group == 'C' else [0, 1024, 4096],
        'closing_size': 3 if group == 'C' else 0,
        'connectivity': 8,
    }) for group in 'ABC'
}


E062_GROUPS = {
    f'E06.2-{group}': ('__cartesian__', {
        'detail_sigma': [0, 2] if group == 'A' else 0,
        'median_kernel_size': [63, 127, 255],
        'threshold_mode': 'above_mean' if group == 'B' else 'full',
        'min_area': 0 if group == 'C' else [1024, 4096],
        'connectivity': 8,
    }) for group in 'ABC'
}


def hysteresis_configurations(group=None):
    configs = []
    sources = [
        ('A', 'E02.6-05', 'B00.10', dict(sigma=4, contrast_offset=35, min_area=4096, connectivity=8), [5, 15]),
        ('A', 'E02.6-11', 'B00.10', dict(sigma=6, contrast_offset=35, min_area=4096, connectivity=8), [5, 15]),
        ('B', 'E06.1-B-09', 'E06.1', dict(detail_sigma=0, background_sigma=64, threshold_mode='below_mean', min_area=4096, closing_size=0, connectivity=8), [10]),
        ('C', 'E06.2-B-06', 'E06.2', dict(detail_sigma=0, median_kernel_size=255, threshold_mode='above_mean', min_area=4096, connectivity=8), [0]),
        ('D', 'E06.2-A-06', 'E06.2', dict(detail_sigma=0, median_kernel_size=255, threshold_mode='full', min_area=4096, connectivity=8), [10]),
    ]
    groups = {}
    controls = []
    for strategy, reference, source, parameters, deltas in sources:
        axes = dict(seed_reference=reference, seed_method=source, seed_parameters=parameters, connectivity=8)
        groups.setdefault(strategy, []).append({**axes, 'strategy': strategy, 'threshold_delta': deltas, 'max_steps': [32, None]})
        controls.append({**axes, 'strategy': 'control', 'threshold_delta': 0, 'max_steps': None})
    groups['CTRL'] = controls
    for name, bases in groups.items():
        if group and group != name:
            continue
        prefix = 'E04.2-' + name
        variants = []
        for axes in bases:
            variants.extend(configurations('E04.2', {prefix: ('__cartesian__', axes)}))
        for i, config in enumerate(variants, 1):
            config['id'] = f'{prefix}-{i:02d}'
        configs.extend(variants)
    return configs


def edge_preserving_configurations(group=None):
    groups = {
        'A': [dict(filter='bilateral', diameter=d, sigma_space=s, sigma_color=c)
              for d, s in ((9, 2), (17, 4), (25, 6)) for c in (15, 30)],
        'B': [dict(filter='guided', radius=r, epsilon=(e/255)**2)
              for r, e in itertools.product((4, 8, 16), (10, 25))],
        'C': [dict(filter='median', kernel_size=k) for k in (5, 9, 15)],
        'CTRL': [dict(filter='gaussian', sigma=s, reference=ref)
                 for s, ref in ((4, 'E02.6-05'), (6, 'E02.6-11'))],
    }
    return [
        {'id': f'E06.4-{name}-{i:02d}', 'method': 'E06.4', 'groups': [f'E06.4-{name}'],
         'parameters': {**DEFAULTS['E06.4'], **params}}
        for name, variants in groups.items() if group is None or group == name
        for i, params in enumerate(variants, 1)
    ]


def configurations(method, groups, fixed=None):
    configs = {}
    for group, (parameter, values) in groups.items():
        if parameter == '__cartesian__':
            axes={key:value if isinstance(value,list) else [value] for key,value in values.items()}
            candidates=(dict(zip(axes,items)) for items in itertools.product(*(axes[k] for k in axes)))
        else:
            candidates=({parameter:value} for value in values)
        for candidate in candidates:
            params = {**DEFAULTS[method], **(fixed or {}), **candidate}
            signature = json.dumps(params, sort_keys=True)
            if signature in configs:
                configs[signature]['groups'].append(group)
            else:
                ordinal=sum(item['id'].startswith(group+'-') for item in configs.values())+1
                configs[signature] = {'id': f'{group}-{ordinal:02d}',
                                      'method': method, 'parameters': params, 'groups': [group]}
    return list(configs.values())


def _historical(runner, method, params, selected, partition):
    """Reuse only a validated, exact set of per-image results with identical parameters."""
    from .consolidation import _read_per_image, _read_saved_metrics, _validate_method_in_run
    folder = runner.RESULTS / 'B00-CONSOLIDATED'
    try:
        config = json.loads((folder/'configuration.json').read_text(encoding='utf-8'))
        metadata = config.get('consolidation') or {}
        if (config.get('partition') or metadata.get('partition')) != partition:
            return None
        normalized = {**config, 'parameters': config.get('parameters') or metadata.get('parameters')}
        if normalized['parameters'].get(method) != params:
            return None
        if set((config.get('image_ids') or {}).get(method, [])) != {r['id'] for r in selected}:
            return None
        items, _, errors = _validate_method_in_run(method, normalized, _read_saved_metrics(folder/'metrics.json'),
                                                  _read_per_image(folder/'per_image.csv'),
                                                  {r['id']: r for r in selected}, partition)
        return items if not errors else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _atomic(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def _checkpoint(folder, configs, items, provenance, partition, seed, processing, elapsed, *, validation_status=None):
    completed = [c for c in configs if c['id'] in items]
    metrics = {key: summarize_evaluation(value) for key, value in items.items()}
    baseline = next((metrics[c['id']]['global']['IoU'] for c in completed
                     if c['method']=='B00.10' and c['parameters']==DEFAULTS['B00.10']), None)
    config = {'run_id': folder.name, 'created_at': datetime.now(timezone.utc).isoformat(),
              'partition': partition, 'seed': seed, 'methods': list(items),
              'elapsed_seconds': elapsed,
              'parameters': {c['id']:c['parameters'] for c in completed},
              'sweep': {'configurations': configs, 'completed': list(items), 'provenance': provenance},
              'method_mapping': {c['id']:c['method'] for c in completed},
              'processing': processing,
              'image_ids': {key:[x['id'] for x in rows] for key,rows in items.items()},
              'category_counts': {key:{cat:sum(x['category']==cat for x in rows)
                                      for cat in ('positive','negative')} for key,rows in items.items()}}
    if validation_status is not None:
        config['validation_status'] = validation_status
        config['sweep']['completed'] = [key for key in items if validation_status[key]['complete']]
    fields = ['method','id','category','TP','TN','FP','FN','IoU','Precision','Recall','F1','FPR','predicted_crack_fraction','processing_seconds']
    extra_fields = ISOLATED_FIELDS if any(c['method'] in ISOLATED_METHODS for c in completed) else ()
    if any(c['method'] == 'E04.2' for c in completed):
        extra_fields += RECOVERY_FIELDS
    if any(c['method'] == 'E05.2' for c in completed):
        from .adaptive_refinement import REFINEMENT_COUNTS, REFINEMENT_RATIOS
        extra_fields += REFINEMENT_COUNTS + tuple(REFINEMENT_RATIOS) + ('refinement_diagnostics',)
    if any(c['method'] == 'E07.1' for c in completed):
        from .structural_filter import STRUCTURAL_COUNTS, STRUCTURAL_RATIOS
        extra_fields += STRUCTURAL_COUNTS + tuple(STRUCTURAL_RATIOS)
    if any(c['method'] == 'E07.2' for c in completed):
        from .skeleton_connections import COUNTS, DERIVED
        extra_fields += COUNTS + DERIVED
    if any(c['method'] == 'E08.1' for c in completed):
        from .consensus_fusion import FIELDS
        extra_fields += FIELDS + ('fusion_diagnostics',)
    if any(c['method'] == 'E08.2' for c in completed):
        from .candidate_recovery import FIELDS
        extra_fields += FIELDS + ('fusion_diagnostics',)
    if any(c['method'] == 'E10.1' for c in completed):
        from .growth_control import FIELDS
        extra_fields += FIELDS + ('fusion_diagnostics',)
    if any(c['method'] == 'E10.2' for c in completed):
        from .branch_refinement import FIELDS
        extra_fields += FIELDS + ('branch_diagnostics',)
    if any(c['method'] == 'E10.3' for c in completed):
        from .local_contrast_recovery import FIELDS
        extra_fields += FIELDS
    if any(c['method'] == 'E11' for c in completed):
        from .aggressive_segmentation import FIELDS
        extra_fields += FIELDS
    if any(c['method'] == 'E12' for c in completed):
        from .adaptive_resegmentation import FIELDS
        extra_fields += FIELDS
    if any(c['method'] == 'E13' for c in completed):
        from .directional_segmentation import FIELDS
        extra_fields += FIELDS
    extra_fields = tuple(dict.fromkeys(extra_fields))
    fields.extend(extra_fields)
    stream=io.StringIO(); writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
    for key, rows in items.items():
        for row in rows:
            writer.writerow({'method':key,'id':row['id'],'category':row['category'],**row['counts'],
                             **{k:row['metrics'].get(k) for k in ('IoU','Precision','Recall','F1','FPR')},
                             'predicted_crack_fraction':row.get('predicted_crack_fraction'),
                             'processing_seconds':row.get('processing_seconds'),
                             **{key:json.dumps(row.get(key), ensure_ascii=False) if key in ('refinement_diagnostics', 'fusion_diagnostics', 'branch_diagnostics', 'local_histograms', 'directional_diagnostics') and key in row else row.get(key) for key in extra_fields}})
    _atomic(folder/'per_image.csv',stream.getvalue())
    _atomic(folder/'metrics.json',json.dumps(metrics,indent=2,ensure_ascii=False))
    comparison=[]
    for c in completed:
        key=c['id']; summary=metrics[key]; g=summary['global']; neg=summary['negative']['metrics'] or {}; pos=summary['positive']['metrics'] or {}
        comparison.append({'configuration':key,'groups':','.join(c['groups']),'method':c['method'],
          'parameters':json.dumps(c['parameters'],sort_keys=True),'images':len(items[key]),
          'IoU_global':g['IoU'],'IoU_positive':pos.get('IoU'),'Precision':g['Precision'],'Recall':g['Recall'],
          'F1':g['F1'],'FPR_global':g['FPR'],'FPR_negative':neg.get('FPR'),
          'negative_false_positive_pixels':neg.get('false_positive_pixels'),
          'negative_empty_prediction_percent':100*neg['empty_prediction_fraction'] if neg.get('empty_prediction_fraction') is not None else None,
          'processing_seconds':elapsed[key], 'source':provenance[key],
          'IoU_difference_baseline':g['IoU']-baseline if g['IoU'] is not None and baseline is not None else None,
          **summary.get('refinement', {}), **summary.get('structural', {}), **summary.get('connections', {})})
    if any(c['method'] in ('E08.1', 'E08.2', 'E10.1', 'E10.2', 'E10.3', 'E11', 'E12', 'E13') for c in completed):
        for row in comparison:
            fusion = metrics[row['configuration']].get('fusion') or metrics[row['configuration']].get('branches') or metrics[row['configuration']].get('local_contrast') or metrics[row['configuration']].get('aggressive') or metrics[row['configuration']].get('resegmentation') or metrics[row['configuration']].get('directional', {})
            row.update({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict,list)) else value
                        for key, value in fusion.items()})
    stream=io.StringIO()
    if comparison:
        if validation_status is not None:
            for row in comparison:
                key = row['configuration']
                status = validation_status[key]
                row.update(Accuracy=metrics[key]['global']['Accuracy'], **metrics[key]['counts'],
                           failures=len(status['failures']), expected_images=status['expected_images'],
                           complete=status['complete'])
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(key for row in comparison for key in row))); writer.writeheader(); writer.writerows(comparison)
    _atomic(folder/'comparison.csv',stream.getvalue())
    # Configuration is the commit marker: only fully persisted configurations appear here.
    _atomic(folder/'configuration.json',json.dumps(config,indent=2,ensure_ascii=False))


def run_sweep_menu(r):
    choice=r._choose('Varredura:', [('1','E02.1 â€” Gaussian','E02.1'),('2','E02.2 â€” Contraste','E02.2'),
                                    ('3','E02.3 â€” Ãrea','E02.3'),('4','E02.4 â€” Conectividade','E02.4'),
                                    ('5','Todos os grupos E02','all'),('6','Personalizada','custom'),
                                    ('7','E02.5-B â€” Busca combinatÃ³ria','E02.5-B'),
                                    ('8','E02.6 ? Menor suaviza??o','E02.6'),('9','E03.1-A ? Restritiva','E03.1-A'),('10','E03.1-B ? Recupera??o','E03.1-B'),('11','E03.1-C ? Controle','E03.1-C'),('12','Todos os grupos E03.1','all-e03'),('13','E06.1 - Imagem diferencial','e06'),('14','E06.2 - Fundo mediano','e062'),('15','E04.2 - Histerese','e042'),('16','E06.4 - Preservacao de bordas','e064'),('17','E05.2 - Refinamento adaptativo','e052'),('18','E07.1 - Filtragem estrutural','e071'),('19','E07.2 - Conexao condicionada','e072'),('20','E08.1 - Fusao por consenso','e081'),('21','E08.2 - Recuperacao de candidatos','e082'),('22','E10.1 - Controle de crescimento','e101'),('23','E10.2 - Refinamento localizado','e102'),('24','E10.3 - Sementes e contraste local','e103'),('25','E11 - Morfologia agressiva','e11'),('26','E12 - Ressegmentacao adaptativa','e12'),('27','E13 - Deteccao direcional e adaptativa','e13')])
    if choice is None: return
    reconstruction_plan = None
    edge_plan = None
    refinement_plan = None
    structural_plan = None
    connection_plan = None
    fusion_plan = None
    candidate_plan = None
    growth_plan = None
    branch_plan = None
    local_plan = None
    aggressive_plan = None
    resegmentation_plan = None
    directional_plan = None
    if choice == 'e13':
        from .directional_segmentation import directional_configurations
        group = r._choose('Grupo E13:', [('1','A - Filtros direcionais','A'), ('2','B - Hessiana','B'),
            ('3','C - Limiar adaptativo','C'), ('4','D - Consenso','D'), ('5','Controles','CTRL'), ('6','Todos','all')])
        if group is None: return
        directional_plan = directional_configurations(None if group == 'all' else group)
    if choice == 'e12':
        from .adaptive_resegmentation import resegmentation_configurations
        group = r._choose('Grupo E12:', [('1','A - Limiar local','A'), ('2','B - Contornos ativos','B'),
            ('3','C - Inicializacao M15','C'), ('4','Controles','CTRL'), ('5','Todos','all')])
        if group is None: return
        resegmentation_plan = resegmentation_configurations(None if group == 'all' else group)
    if choice == 'e11':
        from .aggressive_segmentation import aggressive_configurations
        group = r._choose('Grupo E11:', [('1','A - Transformar referencia','A'), ('2','B - Pipeline morfologico','B'),
            ('3','Controle','CTRL'), ('4','Todos','all')])
        if group is None: return
        aggressive_plan = aggressive_configurations(None if group == 'all' else group)
    if choice == 'e103':
        from .local_contrast_recovery import local_contrast_configurations
        group = r._choose('Grupo E10.3:', [('1','A - Sementes','A'), ('2','B - Contraste local','B'),
            ('3','Controle','CTRL'), ('4','Todos','all')])
        if group is None: return
        local_plan = local_contrast_configurations(None if group == 'all' else group)
    if choice == 'e102':
        from .branch_refinement import branch_configurations
        group = r._choose('Grupo E10.2:', [('1','A - Cor','A'), ('2','B - Cor e geometria','B'),
            ('3','Controle','CTRL'), ('4','Todos','all')])
        if group is None: return
        branch_plan = branch_configurations(None if group == 'all' else group)
    if choice == 'e101':
        from .growth_control import growth_configurations
        group = r._choose('Grupo E10.1:', [('1','A - Histerese intermediaria','A'), ('2','B - Limite espacial','B'),
            ('3','C - Extensoes estruturais','C'), ('4','Controles','CTRL'), ('5','Todos','all')])
        if group is None: return
        growth_plan = growth_configurations(None if group == 'all' else group)
    if choice == 'e082':
        from .candidate_recovery import recovery_configurations
        group = r._choose('Grupo E08.2:', [('1','A - Selecao estrutural','A'), ('2','B - Recuperacao','B'),
            ('3','C - Recuperacao e selecao','C'), ('4','Controles','CTRL'), ('5','Todos','all')])
        if group is None: return
        candidate_plan = recovery_configurations(None if group == 'all' else group)
    if choice == 'e081':
        from .consensus_fusion import fusion_configurations
        group = r._choose('Grupo E08.1:', [('1','A - Recuperacao','A'), ('2','B - Selecao estrutural','B'),
            ('3','C - Fusao combinada','C'), ('4','Controles','CTRL'), ('5','Todos','all')])
        if group is None: return
        fusion_plan = fusion_configurations(None if group == 'all' else group)
    if choice == 'e072':
        from .skeleton_connections import connection_configurations
        group = r._choose('Grupo E07.2:', [('1', 'A - Conexoes', 'A'), ('2', 'Controles', 'CTRL'), ('3', 'Todos', 'all')])
        if group is None: return
        connection_plan = connection_configurations(None if group == 'all' else group)
    if choice == 'e071':
        from .structural_filter import structural_configurations
        group = r._choose('Grupo E07.1:', [('1', 'A - Estrutural', 'A'), ('2', 'B - Recuperação estrutural', 'B'), ('3', 'Controles', 'CTRL'), ('4', 'Todos os grupos E07.1', 'all')])
        if group is None: return
        structural_plan = structural_configurations(None if group == 'all' else group)
    if choice == 'e052':
        from .adaptive_refinement import refinement_configurations
        group = r._choose('Grupo E05.2:', [(str(i), 'E05.2-' + g, g) for i, g in enumerate(('A', 'B', 'C', 'D', 'CTRL'), 1)] + [('6', 'Todos os grupos E05.2', 'all')])
        if group is None: return
        refinement_plan = refinement_configurations(None if group == 'all' else group)
    if choice == 'e064':
        group = r._choose('Grupo E06.4:', [
            ('1', 'Bilateral', 'A'), ('2', 'Guided Filter', 'B'),
            ('3', 'Mediano', 'C'), ('4', 'Controles Gaussian', 'CTRL'),
            ('5', 'Todos os grupos E06.4', 'all')])
        if group is None:
            return
        edge_plan = edge_preserving_configurations(None if group == 'all' else group)
    if choice == 'e042':
        group = r._choose('Grupo E04.2:', [
            (str(i), 'E04.2-' + name, name)
            for i, name in enumerate(('A', 'B', 'C', 'D', 'CTRL'), 1)
        ] + [('6', 'Todos os grupos E04.2', 'all')])
        if group is None:
            return
        reconstruction_plan = hysteresis_configurations(None if group == 'all' else group)
    if choice == 'e06':
        choice = r._choose('Grupo E06.1:', [
            ('1', 'E06.1-A - Otsu convencional', 'E06.1-A'),
            ('2', 'E06.1-B - Otsu restrito', 'E06.1-B'),
            ('3', 'E06.1-C - Otsu restrito e fechamento', 'E06.1-C'),
            ('4', 'Todos os grupos E06.1', 'all-e06')])
        if choice is None:
            return
    if choice == 'e062':
        choice = r._choose('Grupo E06.2:', [
            ('1', 'E06.2-A - Otsu convencional', 'E06.2-A'),
            ('2', 'E06.2-B - Otsu restrito', 'E06.2-B'),
            ('3', 'E06.2-C - Controle sem filtro de area', 'E06.2-C'),
            ('4', 'Todos os grupos E06.2', 'all-e062')])
        if choice is None:
            return
    is_e062 = choice in E062_GROUPS or choice == 'all-e062'
    is_e06 = choice in E06_GROUPS or choice == 'all-e06'
    method = 'E06.2' if is_e062 else ('E06.1' if is_e06 else 'B00.10')
    if directional_plan is not None:
        method, groups, fixed = 'E13', {}, None
    elif resegmentation_plan is not None:
        method, groups, fixed = 'E12', {}, None
    elif aggressive_plan is not None:
        method, groups, fixed = 'E11', {}, None
    elif local_plan is not None:
        method, groups, fixed = 'E10.3', {}, None
    elif branch_plan is not None:
        method, groups, fixed = 'E10.2', {}, None
    elif growth_plan is not None:
        method, groups, fixed = 'E10.1', {}, None
    elif candidate_plan is not None:
        method, groups, fixed = 'E08.2', {}, None
    elif fusion_plan is not None:
        method, groups, fixed = 'E08.1', {}, None
    elif connection_plan is not None:
        method, groups, fixed = 'E07.2', {}, None
    elif structural_plan is not None:
        method, groups, fixed = 'E07.1', {}, None
    elif refinement_plan is not None:
        method, groups, fixed = 'E05.2', {}, None
    elif edge_plan is not None:
        method, groups, fixed = 'E06.4', {}, None
    elif reconstruction_plan is not None:
        method, groups, fixed = 'E04.2', {}, None
    elif choice=='custom':
        method=r._method_menu()
        if method is None: return
        fixed=r._parameters(method)
        if fixed is None: return
        while True:
            try:
                axes=json.loads(input('ParÃ¢metros investigados em JSON (0 volta): ').strip())
                if axes==0: return
                if not isinstance(axes,dict) or not axes: raise ValueError('Informe objeto JSON nÃ£o vazio.')
                if set(axes)-set(DEFAULTS[method]): raise ValueError('ParÃ¢metro inexistente para o mÃ©todo selecionado.')
                axes={k:(v if isinstance(v,list) else [v]) for k,v in axes.items()}
                if any(not values or any(isinstance(v,(dict,list)) for v in values) for values in axes.values()): raise ValueError('Use valores escalares ou listas nÃ£o vazias.')
                break
            except (ValueError,TypeError) as exc: print('Entrada invÃ¡lida:',exc)
        groups={'CUSTOM':('__cartesian__',axes)}
    else:
        fixed=None
        if choice=='all': groups={k:v for k,v in GROUPS.items() if k in {'E02.1','E02.2','E02.3','E02.4'}}
        elif choice=='all-e03': groups={inner:value for key,group in GROUPS.items() if key.startswith('E03.1-') for inner,value in group.items()}
        elif is_e062: groups=E062_GROUPS if choice=='all-e062' else {choice:E062_GROUPS[choice]}
        elif is_e06: groups=E06_GROUPS if choice=='all-e06' else {choice:E06_GROUPS[choice]}
        else: groups=GROUPS[choice]
    partition=r._select_partition()
    if partition is None: return
    if method in ('E07.2', 'E08.1', 'E08.2', 'E10.1', 'E10.2', 'E10.3', 'E11', 'E12', 'E13') and partition != 'train':
        print(f'{method} permite exclusivamente treinamento.')
        return
    if structural_plan is not None and partition != 'train':
        print('E07.1 permite exclusivamente treinamento.')
        return
    if refinement_plan is not None and partition != 'train':
        print('E05.2 permite exclusivamente treinamento.')
        return
    category=r._select_category()
    if category is None: return
    candidates=r._rows_for(r.load_split(),partition,category)
    scope=r._choose('Escopo:',[('1','PartiÃ§Ã£o completa','all'),('2','Amostra limitada','sample')])
    if scope is None: return
    limit=None
    if scope=='sample':
        while True:
            try:
                limit=int(input(f'NÃºmero de imagens (1â€“{len(candidates)}): '))
                if 1<=limit<=len(candidates): break
            except ValueError: pass
            print('Quantidade invÃ¡lida.')
    while True:
        try: seed=int(input('Seed [42]: ').strip() or '42'); break
        except ValueError: print('Informe um inteiro.')
    processing=r._select_processing()
    if processing is None: return
    mode,workers,cpus=processing
    configs=directional_plan or resegmentation_plan or aggressive_plan or local_plan or branch_plan or growth_plan or candidate_plan or fusion_plan or connection_plan or structural_plan or refinement_plan or edge_plan or reconstruction_plan or configurations(method,groups,fixed)
    selected=r._sample(candidates,limit,seed)
    reusable=[]
    for c in configs:
        if any(_historical(r,method,c['parameters'],selected,partition) is not None
               for _ in [0]): reusable.append(c['id'])
    print(f'MÃ©todo: {method}; parÃ¢metros investigados: {groups}; fixos: {fixed or DEFAULTS[method]}')
    print(f'ConfiguraÃ§Ãµes: {len(configs)}; imagens: {len(selected)}; segmentaÃ§Ãµes: {len(configs)*len(selected)}')
    print('Possivelmente reutilizÃ¡veis do B00-CONSOLIDATED:',reusable)
    # Keep baseline first, so subsequent rows immediately have a reference.
    configs.sort(key=lambda c:c['parameters']!=DEFAULTS[method])
    for c in configs: print(c['id'],c['groups'],c['method'],c['parameters'])
    if not r._confirm(f'Executar {len(configs)} configuraÃ§Ãµes e salvar cada uma ao concluir?'): return
    while True:
        run_id=input('Nome da varredura (0 volta): ').strip()
        if run_id=='0': return
        folder=r.RESULTS/run_id
        if run_id and Path(run_id).name==run_id and run_id not in {'.','..'} and not folder.exists(): break
        print('Use um nome novo, sem diretÃ³rios; resultados existentes serÃ£o preservados.')
    folder.mkdir(parents=True)
    items={}; provenance={}; elapsed={}; started=time.perf_counter(); pool=None
    try:
        for index,c in enumerate(configs,1):
            key=c['id']; print(f'\nGrupo(s) {c["groups"]} | ConfiguraÃ§Ã£o {index}/{len(configs)}: {key} | {c["parameters"]}')
            historical=_historical(r,method,c['parameters'],selected,partition) if c['parameters']==DEFAULTS[method] else None
            if historical is not None:
                rows=historical; duration=None; source='B00-CONSOLIDATED/'+method
                print('Resultado histÃ³rico compatÃ­vel reutilizado; tempo decorrido da avaliaÃ§Ã£o histÃ³rica indisponÃ­vel.')
            else:
                if mode=='parallel' and pool is None: pool=r.ProcessPoolExecutor(max_workers=workers,initializer=r._worker_init)
                rows,duration=r.evaluate(method,selected,c['parameters'],None,seed,mode=mode,workers=workers,executor=pool)
                source='evaluated'
            items[key]=rows; elapsed[key]=duration; provenance[key]=source
            while True:
                try:
                    _checkpoint(folder,configs,items,provenance,partition,seed,{'mode':mode,'workers':workers,'logical_cpus':cpus},elapsed)
                    break
                except Exception as exc:
                    print(f'Salvamento incompleto ({type(exc).__name__}): {exc}; resultados permanecem em memÃ³ria.')
                    if not r._confirm('Tentar persistir novamente?'): return
            total=time.perf_counter()-started; rate=index/total if total else 0
            print(f'Geral: {index}/{len(configs)} | {total:.1f}s | ETA {(len(configs)-index)/rate if rate else 0:.1f}s | {rate:.3f} configuraÃ§Ãµes/s')
    except (Exception,KeyboardInterrupt) as exc:
        print(f'Varredura interrompida ({type(exc).__name__}): {exc}. ConfiguraÃ§Ãµes concluÃ­das preservadas em {folder}.')
        if not isinstance(exc,KeyboardInterrupt): r.traceback.print_exc()
    finally:
        if pool is not None: pool.shutdown(wait=True,cancel_futures=True)
    print('Resultados da varredura:',folder)

