"""Relatórios da avaliação e leitura dos resultados compatíveis."""
import csv
from datetime import datetime, timezone
import io
import json

import cv2
import skimage

from .dataset.partitions import PARTITIONS, ROOT, SEED
from .evaluation import ISOLATED_FIELDS, summarize_evaluation
from .segmentation import BASELINE, METHODS, PROPOSED, method_parameters

RESULTS = ROOT / 'results' / 'cracks4k' / 'experiments'
METRIC_FIELDS = ('IoU','Precision','Recall','F1','Accuracy','Specificity','FPR')
COUNT_FIELDS = ('TP','TN','FP','FN')


def atomic_write(path, text):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(text,encoding='utf-8',newline='')
    temporary.replace(path)


def csv_text(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def save_checkpoint(folder, partition, methods, expected, results, status, processing, *, variants=None):
    metrics = {method:summarize_evaluation(rows) for method,rows in results.items() if rows}
    per_image, comparison = [], []
    for method in methods:
        if method not in results:
            continue
        rows = results[method]
        per_image.extend({'method':method,'id':row['id'],'category':row['category'],
                          **row['counts'],**row['metrics'],
                          'processing_seconds':row['processing_seconds'],
                          **{field:row.get(field) for field in ISOLATED_FIELDS}} for row in rows)
        summary = metrics.get(method,{})
        comparison.append({'method':method, 'images':len(rows), 'expected_images':expected,
                           'failures':len(status[method]['failures']), 'complete':status[method]['complete'],
                           'processing_seconds':status[method]['elapsed_seconds'],
                           **summary.get('counts',{}), **summary.get('global',{})})
    config = {
        'run_id':folder.name, 'created_at':datetime.now(timezone.utc).isoformat(),
        'partition':partition, 'seed':SEED, 'scope':'full', 'categories':['positive','negative'],
        'methods':list(results), 'requested_methods':methods, 'expected_images_per_method':expected,
        'parameters':{method:(method_parameters(method) if variants is None else variants[method]['parameters'])
                      for method in methods},
        'references':{BASELINE:'E02.6-11', PROPOSED:PROPOSED},
        'image_ids':{method:[row['id'] for row in rows] for method,rows in results.items()},
        'category_counts':{method:{category:sum(row['category']==category for row in rows)
                                   for category in ('positive','negative')} for method,rows in results.items()},
        'processing':processing, 'evaluation_status':status,
        'libraries':{'opencv':cv2.__version__, 'scikit_image':skimage.__version__},
    }
    comparison_fields = ()
    if variants is not None:
        config['variants'] = variants
        iou = {key:summary['global']['IoU'] for key,summary in metrics.items()
               if status[key]['complete'] and summary['global']['IoU'] is not None}
        config['iou_differences_pp'] = {key:{other:100*(value-reference) for other,reference in iou.items()}
                                        for key,value in iou.items()}
        for row in comparison:
            key = row['method']
            row.update(description=variants[key]['description'], origin=variants[key]['origin'],
                       IoU_positive=((metrics.get(key,{}).get('positive') or {}).get('metrics') or {}).get('IoU'),
                       IoU_delta_A0_pp=config['iou_differences_pp'].get(key,{}).get('A0'),
                       IoU_delta_A6_pp=config['iou_differences_pp'].get(key,{}).get('A6'))
        comparison_fields = ('description','origin','IoU_positive','IoU_delta_A0_pp','IoU_delta_A6_pp')
    atomic_write(folder/'per_image.csv', csv_text(per_image, (
        'method','id','category',*COUNT_FIELDS,*METRIC_FIELDS,'processing_seconds',*ISOLATED_FIELDS)))
    atomic_write(folder/'comparison.csv', csv_text(comparison, (
        'method','images','expected_images','failures','complete','processing_seconds',
        *COUNT_FIELDS,*METRIC_FIELDS,*comparison_fields)))
    atomic_write(folder/'metrics.json', json.dumps(metrics,ensure_ascii=False,indent=2))
    atomic_write(folder/'configuration.json', json.dumps(config,ensure_ascii=False,indent=2))


def compatible_runs(partition=None, root=RESULTS):
    """Identifica resultados históricos pelo ID e pelos parâmetros completos."""
    if not root.is_dir():
        return []
    entries = []
    for folder in sorted(root.iterdir()):
        path = folder/'configuration.json'
        if not path.is_file() or not (folder/'metrics.json').is_file():
            continue
        try:
            config = json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            continue
        split = config.get('partition')
        if split not in PARTITIONS or (partition and partition != split):
            continue
        params = config.get('parameters') or {}
        for saved_id in config.get('methods') or []:
            method = BASELINE if saved_id == 'E02.6-11' else saved_id
            if method in METHODS and params.get(saved_id) == method_parameters(method):
                statuses = config.get('evaluation_status') or config.get('validation_status') or {}
                status = statuses.get(saved_id)
                if status is not None:
                    complete = status['complete']
                else:
                    complete = saved_id in config.get('sweep',{}).get('completed',config.get('methods',[]))
                entries.append({'folder':folder, 'saved_id':saved_id, 'method':method, 'partition':split,
                                'complete':complete, 'images':len((config.get('image_ids') or {}).get(saved_id,[]))})
    return entries


def saved_metrics(entry):
    path = entry['folder']/'metrics.json'
    return json.loads(path.read_text(encoding='utf-8-sig')).get(entry['saved_id'])


def saved_rows(entry):
    path = entry['folder']/'per_image.csv'
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return [row for row in csv.DictReader(stream) if row['method'] == entry['saved_id']]
