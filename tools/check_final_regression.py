"""Compara a versão final à revisão experimental sem trocar de branch."""
import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
from skimage.morphology import skeletonize

from src.dataset.partitions import DATASET, ROOT, SEED, read_sample, rows_for
from src.evaluation import calculate_evaluation_counts, calculate_metrics
from src.experiment_runner import WORKERS, evaluate, run_menu, worker_init
from src.results import RESULTS, compatible_runs, save_checkpoint
from src.segmentation import BASELINE, PROPOSED, method_parameters, segment

REVISION = 'ae24345'
SOURCES = {BASELINE:('E02.6','E02.6-11','B00.10'), PROPOSED:('E10.1','E10.1-B-02','E10.1')}
REFERENCE_SCRIPT = """
import json, sys
from pathlib import Path
import cv2
import numpy as np
from src.dataset.loader import load_sample
from src.evaluation import calculate_evaluation_counts, calculate_metrics
from src.segmentation import segment

root, manifest, destination = map(Path, sys.argv[1:])
cv2.setNumThreads(1)
info = json.loads(manifest.read_text(encoding='utf-8'))
arrays, reports = {}, {}
for i,row in enumerate(info['rows']):
    image,truth = load_sample(root/row['image_path'],
                              root/row['mask_path'] if row['mask_path'] else None,row['category'])
    for method, source in info['methods'].items():
        prediction, stages, _ = segment(image,source['method'],source['parameters'],True)
        key = f'{i}/{method}'
        arrays[key] = prediction
        if method == 'B00.10':
            arrays[key+'/candidate_mask'] = stages['pre_postprocessing_mask']
            arrays[key+'/gaussian'] = stages['preprocessed']
        else:
            for name, _, pixels in stages['differential_stages']:
                arrays[key+'/'+name] = pixels
        counts = calculate_evaluation_counts(truth,prediction)
        reports[key] = {'counts':counts,'metrics':calculate_metrics(counts)}
np.savez_compressed(destination/'masks.npz',**arrays)
(destination/'counts.json').write_text(json.dumps(reports),encoding='utf-8')
"""


def historical_rows(run, ident):
    with (RESULTS/run/'per_image.csv').open(encoding='utf-8-sig',newline='') as stream:
        return {row['id']:row for row in csv.DictReader(stream) if row['method'] == ident}


def select_cases(validation):
    by_id = {row['id']:row for row in rows_for('val')}
    pos = [row for key,row in validation.items() if key in by_id and row['category']=='positive']
    neg = [row for key,row in validation.items() if key in by_id and row['category']=='negative']
    rng = random.Random(SEED)
    # A small seeded pool of annotated shapes, not a segmentation of the partition.
    shapes = []
    for row in rng.sample(pos, min(36,len(pos))):
        _, truth = read_sample(by_id[row['id']])
        centerline = skeletonize(truth != 0,method='zhang')
        if not centerline.any():
            continue
        radius = cv2.distanceTransform(truth,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        neighbors = cv2.filter2D(centerline.astype(np.uint8),-1,np.ones((3,3),np.float32),
                                 borderType=cv2.BORDER_CONSTANT)
        shapes.append((row['id'],float(np.median(radius[centerline])),int((centerline & (neighbors>=4)).sum())))
    narrow, wide, branches = min(shapes,key=lambda r:r[1]), max(shapes,key=lambda r:r[1]), max(shapes,key=lambda r:r[2])
    cases = [('fissura fina',narrow[0]),('fissura larga',wide[0]),('fissura ramificada',branches[0]),
             ('FP em positiva',max(pos,key=lambda row:int(row['FP']))['id']),
             ('falha em positiva',max(pos,key=lambda row:(int(row['TP'])+int(row['FP'])==0,int(row['FN'])))['id']),
             ('boa segmentação',max(pos,key=lambda row:float(row['IoU'] or 0))['id']),
             ('FP em negativa',max(neg,key=lambda row:int(row['FP']))['id'])]
    cases.extend(('negativa',row['id']) for row in rng.sample(neg,3))
    selected = {}
    for label, ident in cases:
        selected.setdefault(ident,[]).append(label)
    return [(by_id[ident],', '.join(labels)) for ident,labels in selected.items()]


def check_interfaces(row):
    from streamlit.testing.v1 import AppTest

    choices = ['1','2','2','2',row['id'],'0']
    with patch('builtins.input',side_effect=choices), patch('src.visualize_sample.show_sample') as view:
        run_menu()
    assert view.call_count == 1
    assert any(key=='m15_mask' for key,_,_ in view.call_args.args[4]['panels'])

    app = AppTest.from_file(str(ROOT/'src'/'inspector_app.py'),default_timeout=60).run()
    assert not app.exception and not app.error
    app.sidebar.selectbox[0].select('val')
    app.sidebar.selectbox[1].select(PROPOSED)
    app.run()
    assert not app.exception and not app.error
    app.sidebar.selectbox(key='image_id').select(row['id']).run()
    assert not app.exception and not app.error
    app.checkbox[0].check().run()
    assert not app.exception and not app.error
    assert [tab.label for tab in app.tabs] == ['Visão geral','Etapas intermediárias','Comparação']
    print('Menu (consulta/segmentação) e inspetor Streamlit (partição, etapas e comparação) verificados.')


def main():
    cv2.setNumThreads(1)
    validation = historical_rows('FINAL_VALIDATION',PROPOSED)
    cases = select_cases(validation)
    manifests = {}
    for method,(folder,configuration,source_method) in SOURCES.items():
        config = json.loads((RESULTS/folder/'configuration.json').read_text(encoding='utf-8-sig'))
        params = config['parameters'][configuration]
        assert params == method_parameters(method), f'Parâmetros divergentes: {method}'
        manifests[method] = {'method':source_method,'parameters':params}
    baseline_train = historical_rows('E02.6','E02.6-11')
    for category in ('positive','negative'):
        row = next(row for row in rows_for('train') if row['category']==category and row['id'] in baseline_train)
        cases.append((row,f'{category} no treinamento'))
    rows = [row for row,_ in cases]
    with tempfile.TemporaryDirectory(prefix='cracks4k-regression-') as tmp:
        folder = Path(tmp)
        archive = folder/'reference.zip'
        with archive.open('wb') as stream:
            subprocess.run(['git','archive','--format=zip',REVISION,'src'],cwd=ROOT,stdout=stream,check=True)
        with zipfile.ZipFile(archive) as package:
            package.extractall(folder)
        manifest = folder/'manifest.json'
        manifest.write_text(json.dumps({'rows':rows,'methods':manifests}),encoding='utf-8')
        script = folder/'reference.py'
        script.write_text(REFERENCE_SCRIPT,encoding='utf-8')
        subprocess.run([sys.executable,'-B',str(script),str(DATASET),str(manifest),str(folder)],
                       cwd=folder,check=True)
        expected = json.loads((folder/'counts.json').read_text(encoding='utf-8'))
        with np.load(folder/'masks.npz') as original:
            for i,(row,label) in enumerate(cases):
                image,truth = read_sample(row)
                for method in SOURCES:
                    key = f'{i}/{method}'
                    prediction, stages = segment(image,method,True)
                    assert np.array_equal(prediction,original[key]), (row['id'],method,'máscara final')
                    panel_map = {name:pixels for name,_,pixels in stages['panels']}
                    common = {name.rsplit('/',1)[-1] for name in original.files if name.startswith(key+'/')}
                    for name in common & panel_map.keys():
                        assert np.array_equal(panel_map[name],original[key+'/'+name]), (row['id'],method,name)
                    counts = calculate_evaluation_counts(truth,prediction)
                    assert counts == expected[key]['counts']
                    assert calculate_metrics(counts) == expected[key]['metrics']
                    historical = validation if method == PROPOSED and row['new_partition']=='val' else (
                        baseline_train if method==BASELINE and row['new_partition']=='train' else {})
                    if row['id'] in historical:
                        saved = {name:int(historical[row['id']][name]) for name in counts}
                        assert counts == saved, (row['id'],method,'contagem do artefato',counts,saved)
                print(f"{row['new_partition']} | {label} | {row['id']}")
        with ProcessPoolExecutor(max_workers=WORKERS,initializer=worker_init) as pool:
            exported, status = {}, {}
            for method in SOURCES:
                items,failures,elapsed = evaluate(method,rows,pool,progress=False)
                index = {item['id']:item for item in items}
                assert not failures, failures
                for i,row in enumerate(rows):
                    assert index[row['id']]['counts'] == expected[f'{i}/{method}']['counts']
                    assert index[row['id']]['metrics'] == expected[f'{i}/{method}']['metrics']
                exported[method] = items
                status[method] = {'failures':failures,'complete':True,'elapsed_seconds':elapsed}
            assert pool.submit(cv2.getNumThreads).result() == 1
        checkpoint = folder/'synthetic_checkpoint'
        checkpoint.mkdir()
        # Use only validation rows for the temporary checkpoint.
        for method in exported:
            ids = {row['id'] for row in rows if row['new_partition']=='val'}
            exported[method] = [item for item in exported[method] if item['id'] in ids]
        save_checkpoint(checkpoint,'val',list(SOURCES),len(ids),exported,status,
                        {'workers':WORKERS,'opencv_threads_per_worker':1})
        assert len(compatible_runs('val',folder)) == 2
        with (checkpoint/'per_image.csv').open(encoding='utf-8',newline='') as stream:
            assert len(list(csv.DictReader(stream))) == len(ids)*len(SOURCES)
    check_interfaces(rows[0])
    print(f'{len(rows)} imagens únicas, {len(rows)*len(SOURCES)} comparações pixel a pixel, sem divergências.')
    print(f'Métricas, matrizes de confusão, etapas comuns e execução com {WORKERS} workers verificadas.')


if __name__ == '__main__':
    main()
