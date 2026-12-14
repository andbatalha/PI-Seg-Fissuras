"""Artefatos operacionais por partição, separados do histórico científico."""
import csv
from hashlib import sha256
import json

import cv2
import numpy as np
import skimage

from .dataset.partitions import ROOT, SEED
from .evaluation import summarize_evaluation
from .segmentation import PROPOSED, method_parameters

RESULTS = ROOT / 'results' / 'segmentation'
METRICS = ('IoU','Precision','Recall','F1','Accuracy','Specificity','FPR')


def mask_path(image_id):
    return 'masks/' + sha256(image_id.encode('utf-8')).hexdigest() + '.png'


def write_mask(folder, image_id, mask):
    relative = mask_path(image_id)
    ok, encoded = cv2.imencode('.png',mask.astype(np.uint8)*255)
    if not ok:
        raise OSError(f'Não foi possível codificar a máscara de {image_id}.')
    (folder/relative).write_bytes(encoded.tobytes())
    return relative


def read_mask(folder, row):
    if row['prediction_path'] != mask_path(row['id']):
        raise ValueError('Caminho da predição incompatível com o ID.')
    data = np.frombuffer((folder/row['prediction_path']).read_bytes(),dtype=np.uint8)
    mask = cv2.imdecode(data,cv2.IMREAD_GRAYSCALE)
    if mask is None or not np.isin(mask,(0,255)).all():
        raise ValueError('PNG de predição inválido.')
    return (mask != 0).astype(np.uint8)


def save_checkpoint(folder, partition, expected, items, failures, elapsed, workers):
    metrics = summarize_evaluation(items) if items else {}
    config = {'partition':partition,'seed':SEED,'method':PROPOSED,'parameters':method_parameters(),
              'expected_images':expected,'processed_images':len(items),'failures':failures,
              'complete':len(items)==expected and not failures,'elapsed_seconds':elapsed,
              'workers':workers,'opencv_threads_per_worker':1,
              'libraries':{'opencv':cv2.__version__,'scikit_image':skimage.__version__}}
    fields = ('id','category','image_path','mask_path','prediction_path','TP','TN','FP','FN',*METRICS,
              'processing_seconds')
    with (folder/'per_image.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in items:
            writer.writerow({**{key:row[key] for key in fields if key in row}, **row['counts'], **row['metrics']})
    for name,data in [('metrics',metrics),('configuration',config)]:
        (folder/f'{name}.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    return metrics
