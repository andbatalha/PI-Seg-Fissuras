"""Compara a versão final à revisão experimental sem trocar de branch."""
import csv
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
from src.experiment_runner import WORKERS, process_partition, run_menu
from src.results import read_mask
from src.segmentation import PROPOSED, method_parameters, segment

REVISION = 'ae24345'
RESULTS = ROOT/'results'/'cracks4k'/'experiments'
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


def check_interfaces(row, operational_root):
    from streamlit.testing.v1 import AppTest

    choices = ['1','2','2','0']
    with patch('builtins.input',side_effect=choices), patch(
            'src.experiment_runner.process_partition',return_value=(operational_root,[],[],{},0)) as process:
        run_menu()
    assert process.call_args.args[0] == 'val'
    app_file = str(ROOT/'src'/'inspector_app.py')
    with patch('src.results.RESULTS',operational_root):
        app = AppTest.from_file(app_file,default_timeout=60).run()
        assert not app.exception and not app.error and app.info
        app.sidebar.selectbox[0].select('val').run()
        app.sidebar.text_input[0].set_value(row['id']).run()
        assert not app.exception and not app.error
        app.checkbox[0].check().run()
        assert not app.exception and not app.error
        assert app.sidebar.selectbox(key='image_id').value == row['id']
        assert any('diferencial mediano' in item.value for item in app.caption)


def main():
    cv2.setNumThreads(1)
    historical = historical_rows('FINAL_VALIDATION',PROPOSED)
    cases = select_cases(historical)
    rows = [row for row,_ in cases]
    configuration = json.loads((RESULTS/'E10.1'/'configuration.json').read_text(encoding='utf-8-sig'))
    params = configuration['parameters'][PROPOSED]
    assert params == method_parameters()
    with tempfile.TemporaryDirectory(prefix='cracks4k-regression-') as tmp:
        folder = Path(tmp)
        archive = folder/'reference.zip'
        with archive.open('wb') as stream:
            subprocess.run(['git','archive','--format=zip',REVISION,'src'],cwd=ROOT,stdout=stream,check=True)
        with zipfile.ZipFile(archive) as package:
            package.extractall(folder)
        manifest = folder/'manifest.json'
        manifest.write_text(json.dumps({'rows':rows,'methods':{PROPOSED:{'method':'E10.1','parameters':params}}}),
                            encoding='utf-8')
        script = folder/'reference.py'
        script.write_text(REFERENCE_SCRIPT,encoding='utf-8')
        subprocess.run([sys.executable,'-B',str(script),str(DATASET),str(manifest),str(folder)],
                       cwd=folder,check=True)
        expected = json.loads((folder/'counts.json').read_text(encoding='utf-8'))
        operational = folder/'operational'
        target,items,failures,metrics,_ = process_partition('val',rows,root=operational,progress=False)
        assert not failures and len(items)==len(rows)
        with (target/'per_image.csv').open(encoding='utf-8',newline='') as stream:
            records = {row['id']:row for row in csv.DictReader(stream)}
        assert set(records)=={row['id'] for row in rows}
        with np.load(folder/'masks.npz') as original:
            for i,(row,label) in enumerate(cases):
                key = f'{i}/{PROPOSED}'
                image,truth = read_sample(row)
                prediction,stages = segment(image,True)
                record = records[row['id']]
                assert record['image_path']==row['image_path'] and record['mask_path']==row['mask_path']
                assert np.array_equal(prediction,original[key]) and np.array_equal(read_mask(target,record),original[key])
                for name,_,pixels in stages['panels']:
                    if key+'/'+name in original:
                        assert np.array_equal(pixels,original[key+'/'+name]),(row['id'],name)
                counts = expected[key]['counts']
                assert calculate_evaluation_counts(truth,prediction)==counts
                assert calculate_metrics(counts)==expected[key]['metrics']
                assert {k:int(record[k]) for k in counts}==counts
                assert {k:int(historical[row['id']][k]) for k in counts}==counts
        assert metrics['counts']=={k:sum(item['counts'][k] for item in items) for k in ('TP','TN','FP','FN')}
        check_interfaces(rows[0],operational)
    print(f'{len(rows)} imagens e mascaras PNG identicas a {REVISION}.')
    print(f'Metricas, etapas, {WORKERS} workers, menu e inspetor verificados.')


if __name__ == '__main__':
    main()
