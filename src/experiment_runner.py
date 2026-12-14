"""Application menu and parallel processing."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from pathlib import Path
import tempfile
import time
import traceback
from uuid import uuid4

import cv2

from .dataset.partitions import PARTITIONS, SEED, SPLIT, read_sample, rows_for
from .evaluation import calculate_evaluation_counts, calculate_metrics
from .results import RESULTS, save_checkpoint, write_mask
from .segmentation import segment

WORKERS = 12


def worker_init():
    cv2.setNumThreads(1)


def process_image(folder, row):
    image, truth = read_sample(row)
    start = time.perf_counter()
    prediction = segment(image)
    duration = time.perf_counter() - start
    counts = calculate_evaluation_counts(truth, prediction)
    return {**{key:row[key] for key in ('id','category','image_path','mask_path')},
            'prediction_path':write_mask(folder,row['id'],prediction),
            'counts':counts,'metrics':calculate_metrics(counts),'processing_seconds':duration}


def evaluate_rows(process, rows, executor=None, *, label, progress=True):
    """Executa uma tarefa por imagem, com o mesmo limite de tarefas pendentes."""
    start = time.perf_counter()
    results, failures = [], []

    def collect(row, result):
        try:
            results.append(result())
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            if isinstance(exc,BrokenProcessPool):
                raise
            failures.append({'id':row['id'], 'error':str(exc)})
        if progress:
            print(f'\r{label}: {len(results)+len(failures)}/{len(rows)} | falhas: {len(failures)}',
                  end='',flush=True)

    if executor is None:
        for row in rows:
            collect(row,lambda:process(row))
    else:
        queue = iter(rows)
        active = {}
        def submit():
            row = next(queue,None)
            if row is not None:
                active[executor.submit(process,row)] = row
        for _ in range(2*WORKERS):
            submit()
        try:
            while active:
                done,_ = wait(active,return_when=FIRST_COMPLETED)
                for future in done:
                    collect(active.pop(future),future.result)
                    submit()
        finally:
            for future in active:
                future.cancel()
    if progress:
        print()
    return (sorted(results,key=lambda row:row['id']), sorted(failures,key=lambda row:row['id']),
            time.perf_counter()-start)


def process_partition(partition, rows, *, replace=False, root=RESULTS, progress=True):
    if partition not in PARTITIONS or any(row['new_partition'] != partition for row in rows):
        raise ValueError('Invalid partition or image list.')
    root = root.resolve()
    target = root/partition
    if target.is_symlink() or target.resolve().parent != root:
        raise ValueError('Invalid results directory.')
    if target.exists() and not replace:
        raise FileExistsError(target)
    root.mkdir(parents=True,exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f'.{partition}-pending-',dir=root))
    (folder/'masks').mkdir()
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=worker_init) as pool:
        items,failures,_ = evaluate_rows(partial(process_image,folder),rows,pool,
                                         label=PARTITIONS[partition],progress=progress)
    elapsed = time.perf_counter()-started
    metrics = save_checkpoint(folder,partition,len(rows),items,failures,elapsed,WORKERS)
    backup = None
    if target.exists():
        if not replace or target.is_symlink():
            raise FileExistsError(target)
        backup = root/f'.{partition}-previous-{uuid4().hex}'
        target.rename(backup)
    try:
        folder.rename(target)
    except OSError:
        if backup and not target.exists():
            backup.rename(target)
        raise
    return target, items, failures, metrics, elapsed


def choose(prompt, options):
    for i, (label, _) in enumerate(options,1):
        print(f'{i}. {label}')
    print('0. Voltar')
    while True:
        answer = input(f'{prompt}: ').strip()
        if answer == '0':
            return None
        for i, (_, value) in enumerate(options,1):
            if answer == str(i):
                return value
        print('Opção inválida.')


def segment_partition_menu():
    partitions = {key:rows_for(key) for key in PARTITIONS}
    selection = choose('Partição',[(f'{label} ({len(partitions[key])} imagens)', key)
                                  for key,label in PARTITIONS.items()])
    if selection is None:
        return
    target = RESULTS/selection
    replace = target.exists()
    if replace and input('Substituir os resultados operacionais desta partição? [s/N] ').strip().lower() != 's':
        return
    target,items,failures,metrics,elapsed = process_partition(selection,partitions[selection],replace=replace)
    positive = sum(row['category']=='positive' for row in items)
    print(f'Processadas: {len(items)} | Positivas: {positive} | Negativas: {len(items)-positive} | Falhas: {len(failures)}')
    for key in ('IoU','Precision','Recall','F1','Accuracy'):
        value = metrics.get('global',{}).get(key)
        print(f'{key}: {value:.4%}' if value is not None else f'{key}: indisponível')
    if metrics:
        c = metrics['counts']
        print(f"Matriz (real nas linhas, predito nas colunas): [[{c['TN']}, {c['FP']}], [{c['FN']}, {c['TP']}]]")
    print(f'Tempo total: {elapsed:.2f}s')
    if items:
        print(f"Tempo médio de segmentação por imagem: {sum(row['processing_seconds'] for row in items)/len(items):.4f}s")
    print(f'Resultados: {target}')


def dataset_info():
    print(f'Divisão persistida: {SPLIT} | Seed: {SEED}')
    for key,label in PARTITIONS.items():
        rows = rows_for(key)
        positive = sum(row['category']=='positive' for row in rows)
        print(f'{label}: {len(rows)} imagens, {positive} positivas e {len(rows)-positive} negativas.')


def run_menu():
    while True:
        print('\nSegmentação clássica de fissuras — Cracks-4K\n\n'
              '1. Informações do dataset\n2. Segmentar uma partição\n0. Sair')
        choice = input('Opção: ').strip()
        if choice == '0':
            return
        try:
            if choice == '1':
                dataset_info()
            elif choice == '2':
                segment_partition_menu()
            else:
                print('Opção inválida.')
        except KeyboardInterrupt:
            print('Operação interrompida.')
        except (ValueError,OSError) as exc:
            print(f'Erro: {exc}')
        except Exception:
            traceback.print_exc()
