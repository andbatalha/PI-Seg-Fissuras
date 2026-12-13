"""Read-only catalog and user-owned reference list for experiment artifacts."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/cracks4k/experiments'
FAVORITES = ROOT / 'results/cracks4k/experiment_favorites.json'


def family(run_id, config):
    if 'E13' in (config.get('methods') or []) or 'E13' in (config.get('method_mapping') or {}).values():
        return 'E13'
    if 'E12' in (config.get('methods') or []) or 'E12' in (config.get('method_mapping') or {}).values():
        return 'E12'
    if 'E11' in (config.get('methods') or []) or 'E11' in (config.get('method_mapping') or {}).values():
        return 'E11'
    if {'E10.1', 'E10.2', 'E10.3'}.intersection([*(config.get('methods') or []), *(config.get('method_mapping') or {}).values()]):
        return 'E10'
    if {'E08.1', 'E08.2'}.intersection([*(config.get('methods') or []), *(config.get('method_mapping') or {}).values()]):
        return 'E08'
    if {'E07.1', 'E07.2'}.intersection([*(config.get('methods') or []), *(config.get('method_mapping') or {}).values()]):
        return 'E07'
    if 'E05.2' in (config.get('methods') or []) or 'E05.2' in (config.get('method_mapping') or {}).values():
        return 'E05'
    if 'E04.2' in (config.get('methods') or []) or 'E04.2' in (config.get('method_mapping') or {}).values():
        return 'E04'
    if {'E06.1', 'E06.2', 'E06.4'}.intersection([*(config.get('methods') or []), *(config.get('method_mapping') or {}).values()]):
        return 'E06'
    if config.get('sweep'):
        return str(config['sweep'].get('family') or run_id.split('-')[0])
    for prefix in ('B00', 'E01', 'E02', 'E03'):
        if run_id.startswith(prefix): return prefix
    return 'Outros'


def catalog(root=RESULTS):
    result=[]
    for folder in sorted(Path(root).iterdir()) if Path(root).is_dir() else []:
        cp, mp, rp = folder/'configuration.json', folder/'metrics.json', folder/'per_image.csv'
        if not cp.is_file(): continue
        try:
            cfg=json.loads(cp.read_text(encoding='utf-8'))
            metrics=json.loads(mp.read_text(encoding='utf-8')) if mp.is_file() else {}
        except (OSError,json.JSONDecodeError): continue
        ids=cfg.get('methods') or []
        parammap=cfg.get('parameters') or (cfg.get('consolidation') or {}).get('parameters') or {}
        mapping=cfg.get('method_mapping') or {}
        for ident in ids:
            summary=metrics.get(ident) or {}
            global_metrics=summary.get('global') or summary.get('crack') or {}
            neg=(summary.get('negative') or {}).get('metrics') or {}
            result.append({'family':family(folder.name,cfg),'run_id':folder.name,'config_id':ident,
              'method':mapping.get(ident,ident),'parameters':parammap.get(ident,{}),
              'metrics':global_metrics,'negative_metrics':neg,
              'isolated_false_detections':summary.get('isolated_false_detections'),
              'images':len((cfg.get('image_ids') or {}).get(ident,[])),
              'partition':cfg.get('partition') or (cfg.get('consolidation') or {}).get('partition'),
              'category_counts':(cfg.get('category_counts') or {}).get(ident,{}),
              'complete':(cfg.get('sweep') or {}).get('completed') is None or ident in (cfg.get('sweep') or {}).get('completed'),
              'folder':folder,'config':cfg,'has_rows':rp.is_file()})
    return result


def load_favorites(entries, path=FAVORITES):
    data={'references':{},'favorites':[]}
    if Path(path).is_file():
        try: data=json.loads(Path(path).read_text(encoding='utf-8'))
        except (OSError,json.JSONDecodeError): pass
    refs=data.setdefault('references',{})
    by_run_config={(e['run_id'],e['config_id']):e for e in entries}
    defaults=[('REF-01','B00-CONSOLIDATED','B00.01','Otsu convencional'),
      ('REF-02','B00-CONSOLIDATED','B00.10','Baseline original'),
      ('REF-03','E02.5-B','E02.5-B-28','Melhor IoU encontrado'),
      ('REF-05','B00-CONSOLIDATED','B00.08','Referência geométrica')]
    for key,run,config,name in defaults:
        if key not in refs and (run,config) in by_run_config:
            refs[key]={'run_id':run,'config_id':config,'name':name}
    return data


def save_favorites(data, path=FAVORITES):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')


def read_image_row(entry, image_id):
    with (entry['folder']/'per_image.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row.get('method')==entry['config_id'] and row.get('id')==image_id:
                return row
    return None
