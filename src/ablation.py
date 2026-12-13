"""Ablação fixa do E10.1-B-02 na validação."""
import csv
import json
from math import isclose

import numpy as np

from .dataset.partitions import SEED, read_sample, rows_for
from .evaluation import calculate_evaluation_counts, calculate_metrics, summarize_evaluation
from .results import COUNT_FIELDS, RESULTS, save_checkpoint
from .segmentation import BASELINE, PROPOSED, method_parameters, segment

RUN = 'FINAL_ABLATION'
SOURCE_A0 = 'FINAL_BASELINE_VALIDATION'
SOURCE_A6 = 'FINAL_VALIDATION'
DESCRIPTIONS = {
    'A0':'Baseline B00.10, E02.6-11',
    'A1':'Histerese conservadora M5',
    'A2':'Histerese permissiva M15',
    'A3':'Após expansão espacial controlada',
    'A4':'A3 com seleção apenas pelo esqueleto',
    'A5':'A3 com seleção apenas pelo suporte mediano',
    'A6':'Método proposto com os dois critérios unidos por OU',
}


def variants():
    rules = ('baseline','m5','m15','expansão','esqueleto','suporte','ou')
    return {key:{'description':description,
                 'origin':'recuperado' if key in ('A0','A6') else 'reconstruído' if key in ('A1','A2','A3') else 'nova execução',
                 'source_run':SOURCE_A0 if key=='A0' else SOURCE_A6 if key in ('A1','A2','A3','A6') else None,
                 'parameters':{'pipeline':method_parameters(BASELINE if key=='A0' else PROPOSED),'output':rule}}
            for (key,description),rule in zip(DESCRIPTIONS.items(),rules)}


def read_source(root, folder, method, expected):
    path = root/folder
    config = json.loads((path/'configuration.json').read_text(encoding='utf-8-sig'))
    status = (config.get('evaluation_status') or config.get('validation_status') or {}).get(method,{})
    ids = config.get('image_ids',{}).get(method,[])
    if (config.get('partition') != 'val' or config.get('seed') != SEED or not status.get('complete')
            or status.get('failures') or config.get('parameters',{}).get(method) != method_parameters(method)
            or len(ids) != len(expected) or set(ids) != set(expected)):
        raise ValueError(f'Configuração histórica incompatível: {path} / {method}')
    with (path/'per_image.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['method']==method]
    categories = {row['id']:row['category'] for row in rows}
    if len(rows) != len(expected) or categories != expected:
        raise ValueError(f'IDs, categorias ou duplicatas incompatíveis em {path / "per_image.csv"}.')
    saved = json.loads((path/'metrics.json').read_text(encoding='utf-8-sig'))[method]
    results = [result_row(row, {key:int(row[key]) for key in COUNT_FIELDS},
                          float(row['processing_seconds']) if row.get('processing_seconds') else None)
               for row in rows]
    calculated = summarize_evaluation(results)
    if calculated['counts'] != saved['counts'] or any(
            not isclose(value,saved['global'][key],rel_tol=1e-12,abs_tol=1e-12)
            for key,value in calculated['global'].items()):
        raise ValueError(f'Contagens ou métricas históricas inconsistentes: {path} / {method}')
    elapsed = status.get('elapsed_seconds')
    if elapsed is None:
        elapsed = (config.get('elapsed_seconds') or {}).get(method)
    return rows, results, elapsed


def result_row(row, counts, seconds=None):
    if any(value < 0 for value in counts.values()):
        raise ValueError(f"Contagem negativa para {row['id']}")
    return {'id':row['id'],'category':row['category'],'counts':counts,
            'metrics':calculate_metrics(counts),'processing_seconds':seconds}


def reconstruct_stages(row):
    def n(key):
        return int(row[key])

    positive, negative = n('TP')+n('FN'), n('FP')+n('TN')
    m5_tp = n('TP')-n('added_tp')+n('removed_tp')
    m5_fp = n('FP')-n('added_fp')+n('removed_fp')
    m15_tp, m15_fp = m5_tp+n('available_tp'), m5_fp+n('available_fp')
    middle_tp = n('TP')-n('selection_added_tp')+n('selection_removed_tp')
    middle_fp = n('FP')-n('selection_added_fp')+n('selection_removed_fp')
    if ((m5_tp+m5_fp,m15_tp+m15_fp,middle_tp+middle_fp) !=
            (n('m5_pixels'),n('m15_pixels'),n('before_selection'))
            or (middle_tp,middle_fp) != (m5_tp+n('recovered_tp'),m5_fp+n('recovered_fp'))
            or not (0 <= m5_tp <= middle_tp <= m15_tp <= positive
                    and 0 <= m5_fp <= middle_fp <= m15_fp <= negative)
            or n('selection_added_tp') or n('selection_added_fp')):
        raise ValueError(f"Contagens intermediárias inconsistentes: {row['id']}")
    return {key:result_row(row,dict(TP=tp,TN=negative-fp,FP=fp,FN=positive-tp))
            for key,(tp,fp) in zip(('A1','A2','A3'),((m5_tp,m5_fp),(m15_tp,m15_fp),(middle_tp,middle_fp)))}


def historical_results(rows, root=RESULTS):
    expected = {row['id']:row['category'] for row in rows}
    if len(rows) != len(expected) or len(rows) != 1352 or any(
            sum(row['category']==category for row in rows) != 676 for category in ('positive','negative')):
        raise ValueError('Esperadas 676 imagens positivas e 676 negativas com IDs únicos.')
    _, a0, elapsed_a0 = read_source(root,SOURCE_A0,BASELINE,expected)
    original, a6, elapsed_a6 = read_source(root,SOURCE_A6,PROPOSED,expected)
    totals = {row['id']:(row['counts']['TP']+row['counts']['FN'],row['counts']['TN']+row['counts']['FP']) for row in a0}
    results = {'A0':a0,'A1':[],'A2':[],'A3':[],'A6':a6}
    for row in original:
        if totals[row['id']] != (int(row['TP'])+int(row['FN']),int(row['TN'])+int(row['FP'])):
            raise ValueError(f"Totais de ground truth incompatíveis: {row['id']}")
        for key,value in reconstruct_stages(row).items():
            results[key].append(value)
    return results, {'A0':elapsed_a0,'A6':elapsed_a6}


def process_pair(row):
    image, truth = read_sample(row)
    final, stages = segment(image,PROPOSED,return_intermediates=True)
    *_, structural, supported, _ = stages['components']
    labels = stages['component_labels']
    a4, a5 = structural[labels], supported[labels]
    if not np.array_equal(a4 | a5, final != 0):
        raise ValueError('A4 ∪ A5 diverge da máscara A6.')
    intermediate = {key:mask for key,_,mask in stages['panels']}
    masks = {'A1':intermediate['m5_mask'],'A2':intermediate['m15_mask'],'A3':intermediate['middle_mask'],
             'A4':a4,'A5':a5,'A6':final}
    return {'id':row['id'],'counts':{key:calculate_evaluation_counts(truth,mask) for key,mask in masks.items()}}


def add_pair_results(results, pairs, failures, rows):
    expected = {key:{row['id']:row['counts'] for row in results[key]} for key in ('A1','A2','A3','A6')}
    by_id = {row['id']:row for row in rows}
    results.update(A4=[],A5=[])
    for pair in pairs:
        ident = pair['id']
        different = [key for key in expected if pair['counts'][key] != expected[key][ident]]
        if different:
            failures.append({'id':ident, 'error':'Divergência das contagens históricas em '+', '.join(different)})
            continue
        for key in ('A4','A5'):
            results[key].append(result_row(by_id[ident],pair['counts'][key]))


def run():
    from concurrent.futures import ProcessPoolExecutor
    from .experiment_runner import WORKERS, evaluate_rows, worker_init

    folder = RESULTS/RUN
    if folder.exists():
        raise FileExistsError(f'{folder} já existe.')
    rows = rows_for('val')
    results, elapsed = historical_results(rows)
    print(f'{RUN} | {len(rows)} imagens de validação | {WORKERS} workers | uma thread OpenCV por worker')
    print('A0 e A6 recuperados, A1–A3 reconstruídos e A4/A5 calculados no mesmo processamento por imagem.')
    if input('Iniciar ablação? [s/N] ').strip().lower() != 's':
        return
    folder.mkdir(exist_ok=False)
    plan = variants()
    processing = {'mode':'parallel','workers':WORKERS,'opencv_threads_per_worker':1}

    def checkpoint(failures):
        status = {key:{'expected_images':len(rows),'processed_images':len(items),
                       'failures':failures if key in ('A4','A5') else [],
                       'complete':len(items)==len(rows), 'elapsed_seconds':elapsed.get(key)}
                  for key,items in results.items()}
        save_checkpoint(folder,'val',list(plan),len(rows),results,status,processing,variants=plan)

    checkpoint([])
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=worker_init) as pool:
        pairs, failures, shared_time = evaluate_rows(process_pair,rows,pool,label='A4 e A5')
    add_pair_results(results,pairs,failures,rows)
    processing['shared_elapsed_seconds_A4_A5'] = shared_time
    checkpoint(failures)
    print(f'{len(results["A4"])}/{len(rows)} imagens comparáveis em A4/A5 | {len(failures)} falhas. Resultados em {folder}')
