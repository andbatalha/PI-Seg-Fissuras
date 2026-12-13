"""Avaliação e menu da versão final do Cracks-4K."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from functools import partial
import time
import traceback

import cv2

from .dataset.partitions import PARTITIONS, SEED, SPLIT, read_sample, rows_for
from .evaluation import calculate_evaluation_counts, calculate_metrics, isolated_false_detections
from .results import RESULTS, compatible_runs, save_checkpoint, saved_metrics
from .segmentation import METHODS, PROPOSED, segment

WORKERS = 12


def worker_init():
    cv2.setNumThreads(1)


def process_image(method, row):
    image, truth = read_sample(row)
    start = time.perf_counter()
    prediction = segment(image, method)
    duration = time.perf_counter() - start
    counts = calculate_evaluation_counts(truth, prediction)
    isolated = isolated_false_detections(prediction, truth, counts['FP']) if method == PROPOSED else {}
    return {'id':row['id'], 'category':row['category'], 'counts':counts, 'metrics':calculate_metrics(counts),
            'processing_seconds':duration, **isolated}


def evaluate(method, rows, executor=None, *, progress=True):
    """Avalia os registros fornecidos e separa falhas de resultados válidos."""
    return evaluate_rows(partial(process_image,method),rows,executor, label=METHODS[method],progress=progress)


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


def run_evaluation(partition, methods, run_id):
    if not run_id or run_id in ('.','..') or any(not (ch.isalnum() or ch in '_-.') for ch in run_id):
        raise ValueError('Informe um nome de execução sem caminhos ou espaços.')
    if not methods or len(set(methods)) != len(methods) or any(method not in METHODS for method in methods):
        raise ValueError('Seleção de métodos inválida.')
    rows = rows_for(partition)
    folder = RESULTS/run_id
    folder.mkdir(parents=True,exist_ok=False)
    results, status = {}, {}
    processing = {'mode':'parallel', 'workers':WORKERS, 'opencv_threads_per_worker':1}
    with ProcessPoolExecutor(max_workers=WORKERS,initializer=worker_init) as executor:
        for method in methods:
            items, failures, elapsed = evaluate(method,rows,executor)
            results[method] = items
            status[method] = {'expected_images':len(rows),'processed_images':len(items),
                              'failures':failures,'failure_count':len(failures),
                              'complete':len(items) == len(rows) and not failures,'elapsed_seconds':elapsed}
            save_checkpoint(folder,partition,methods,len(rows),results,status,processing)
            print(f'{METHODS[method]}: {len(items)} processadas, {len(failures)} falhas, {elapsed:.1f}s.')
    return folder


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


def select_partition():
    return choose('Partição',[(label, key) for key,label in PARTITIONS.items()])


def select_method():
    return choose('Método',[(label, key) for key,label in METHODS.items()])


def segment_one():
    partition = select_partition()
    if partition is None:
        return
    method = select_method()
    if method is None:
        return
    rows = rows_for(partition)
    ident = input('ID da imagem (Enter usa a primeira da partição, 0 volta): ').strip()
    if ident == '0':
        return
    row = next((row for row in rows if row['id']==ident),None) if ident else rows[0]
    if row is None:
        raise ValueError('ID não encontrado na partição selecionada.')
    image, truth = read_sample(row)
    prediction, stages = segment(image,method,return_intermediates=True)
    counts = calculate_evaluation_counts(truth,prediction)
    metrics = calculate_metrics(counts)
    print(METHODS[method], row['id'], counts, metrics)
    from .visualize_sample import show_sample
    show_sample(image,truth,prediction,row['id'],stages,metrics)


def evaluate_menu(compare):
    partition = select_partition()
    if partition is None:
        return
    methods = list(METHODS) if compare else [select_method()]
    if None in methods:
        return
    total = len(rows_for(partition))
    default = 'FINAL_TEST' if compare and partition == 'test' else datetime.now().strftime('%Y%m%d_%H%M%S')
    run_id = input(f'Nome da execução [{default}] (0 volta): ').strip() or default
    if run_id == '0':
        return
    print(f'{PARTITIONS[partition]} | Partição completa | {total:,} imagens por método | '
          f'{total*len(methods):,} avaliações | Ambas as categorias | Seed {SEED} | '
          f'{WORKERS} workers | OpenCV: 1 thread por worker'.replace(',', '.'))
    if input('Iniciar avaliação? [s/N] ').strip().lower() != 's':
        return
    print('Resultados em',run_evaluation(partition,methods,run_id))


def show_results():
    entries = compatible_runs()
    if not entries:
        print('Nenhum resultado compatível.')
        return
    entry = choose('Resultado',[(f"{e['folder'].name} | {METHODS[e['method']]} | "
                                  f"{PARTITIONS[e['partition']]} | {e['images']} imagens"
                                  + ('' if e['complete'] else ' (incompleto)'),e) for e in entries])
    if entry is not None:
        print(saved_metrics(entry))


def dataset_info():
    print(f'Divisão persistida: {SPLIT} | Seed: {SEED}')
    for key,label in PARTITIONS.items():
        rows = rows_for(key)
        positives = sum(row['category']=='positive' for row in rows)
        print(f'{label}: {len(rows)} imagens, {positives} positivas e {len(rows)-positives} negativas.')


def ablation_menu():
    from .ablation import run
    run()


def run_menu():
    options = [('Informações do dataset',dataset_info), ('Segmentar uma imagem',segment_one),
               ('Avaliar um conjunto de imagens',lambda:evaluate_menu(False)),
               ('Comparar baseline e método proposto',lambda:evaluate_menu(True)),
               ('Consultar resultados',show_results), ('Estudo de ablação na validação',ablation_menu)]
    while True:
        print('\nCracks-4K\n'+'\n'.join(f'{i}. {label}' for i,(label,_) in enumerate(options,1))+'\n0. Sair')
        choice = input('Opção: ').strip()
        if choice == '0':
            return
        action = next((action for i,(_,action) in enumerate(options,1) if choice==str(i)),None)
        if action is None:
            print('Opção inválida.')
            continue
        try:
            action()
        except KeyboardInterrupt:
            print('\nOperação interrompida. Os checkpoints concluídos foram preservados.')
        except (ValueError,OSError) as exc:
            print(f'Erro: {exc}')
        except Exception:
            traceback.print_exc()
