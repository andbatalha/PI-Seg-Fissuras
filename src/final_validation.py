"""Fixed validation protocol for the three candidates selected on training."""
import csv
import json

from .parameter_sweep import _checkpoint

RUN_ID = 'FINAL_VALIDATION'
WORKERS = 12
SEED = 42
PER_CATEGORY = 676
REFERENCES = (('E10.1','E10.1-B-02'), ('E11','E11-A-01'), ('E11','E11-A-04'))


def load_candidates(results):
    configs = []
    for run, ident in REFERENCES:
        path = results/run/'configuration.json'
        config = json.loads(path.read_text(encoding='utf-8-sig'))
        if (config.get('partition') != 'train' or ident not in config.get('sweep',{}).get('completed',[])
                or config.get('method_mapping',{}).get(ident) != run):
            raise ValueError(f'Referência de treinamento incompatível: {path} / {ident}')
        configs.append({'id':ident, 'method':run, 'parameters':config['parameters'][ident],
                        'groups':[RUN_ID], 'training_run':run})
    return configs


def validation_rows(split):
    with split.open(encoding='utf-8-sig',newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['new_partition'] == 'val']
    counts = {key:sum(row['category'] == key for row in rows) for key in ('positive','negative')}
    if (counts != dict.fromkeys(counts,PER_CATEGORY) or len(rows) != 2*PER_CATEGORY
            or len({row['id'] for row in rows}) != len(rows)):
        raise ValueError('A validação precisa ter 676 imagens positivas e 676 negativas, com IDs únicos.')
    return rows


def run(r):
    folder = r.RESULTS/RUN_ID
    if folder.exists():
        raise FileExistsError(f'{folder} já existe. Preserve essa execução antes de iniciar outra.')
    configs, rows = load_candidates(r.RESULTS), validation_rows(r.SPLIT)
    print(f'{RUN_ID} | Validação completa | {len(rows)} imagens por método | ambas as categorias')
    print(f'{len(rows)*len(configs)} avaliações | seed {SEED} | {WORKERS} workers | OpenCV: 1 thread por worker')
    for config in configs:
        print(f"  {config['id']} ({config['training_run']})")
    if not r._confirm('Executar e salvar a avaliação neste protocolo?'):
        return
    folder.mkdir(exist_ok=False)
    items, provenance, elapsed, status = {}, {}, {}, {}
    processing = {'mode':'parallel', 'workers':WORKERS, 'logical_cpus':r._available_cpus(),
                  'opencv_threads_per_worker':1}
    expected_ids = {row['id'] for row in rows}
    with r.ProcessPoolExecutor(max_workers=WORKERS,initializer=r._worker_init) as pool:
        for config in configs:
            key = config['id']
            print(f'\nAvaliando {key}')
            failures = []
            results, elapsed[key] = r.evaluate(config['method'],rows,config['parameters'],seed=SEED,
                                               mode='parallel',workers=WORKERS,executor=pool,failures=failures)
            processed = [row['id'] for row in results]
            attempted = processed + [row['id'] for row in failures]
            if len(attempted) != len(rows) or set(attempted) != expected_ids:
                raise RuntimeError(f'Cobertura inconsistente para {key}.')
            status[key] = {'expected_images':len(rows),'processed_images':len(results),
                           'failure_count':len(failures),'complete':not failures,
                           'failures':sorted(failures,key=lambda row:row['id'])}
            if results:
                items[key] = results
                provenance[key] = 'evaluated'
            _checkpoint(folder,configs,items,provenance,'val',SEED,processing,elapsed,
                        validation_status=status)
            print(f'{key}: {len(results)}/{len(rows)} processadas, {len(failures)} falhas.')
    if any(not value['complete'] for value in status.values()):
        print(f'Validação incompleta. Consulte validation_status em {folder / "configuration.json"}.')
    else:
        print(f'Validação completa. Resultados em {folder}.')
