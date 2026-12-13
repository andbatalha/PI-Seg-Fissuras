"""Interactive execution and reproducible experiment reports."""
import csv
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import io
import json
import math
import os
import platform
from pathlib import Path
import random
import time
import traceback
from datetime import datetime, timezone

import numpy as np

from .dataset.loader import load_sample
from .evaluation import calculate_evaluation_counts, calculate_metrics, summarize_evaluation
from .evaluation import ISOLATED_FIELDS, ISOLATED_METHODS, isolated_false_detections
from .evaluation import RECOVERY_FIELDS, recovery_metrics
from .consolidation import (comparison_rows, consolidate_e01_runs, consolidate_runs,
                            list_source_runs, parse_run_selection, save_consolidation)
from .segmentation import (METHODS, DEFAULTS, E01_EQUIVALENTS, E01_METHODS,
                           E01_NEW_METHODS, PILOT_UNAVAILABLE, segment)
from .visualize_sample import show_sample

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data/Cracks-4K'
SPLIT = ROOT / 'data/splits/cracks4k_split.csv'
RESULTS = ROOT / 'results/cracks4k/experiments'
MAX_PENDING_PER_WORKER = 2
WINDOWS_PROCESS_LIMIT = 61


def _worker_init():
    """Avoid OpenCV starting its own thread pool inside every process."""
    import cv2
    cv2.setNumThreads(1)


def _process_one(task):
    method_id, params, record, dataset_root = task
    image_id = record['id']
    try:
        image, truth = load_sample(
            Path(dataset_root) / record['image_path'],
            Path(dataset_root) / record['mask_path'] if record['mask_path'] else None,
            record['category'])
        started = time.perf_counter()
        reconstructing = method_id == 'E04.2' and (params or {}).get('strategy') != 'control'
        if method_id == 'E13':
            from .directional_segmentation import segment_directional
            prediction, stages, _ = segment_directional(image, params, True, winner_map=False)
        elif method_id == 'E12':
            from .adaptive_resegmentation import segment_resegmentation
            prediction, stages, _ = segment_resegmentation(image, params, True, capture_evolution=False)
        elif reconstructing or method_id in ('E05.2', 'E07.1', 'E07.2', 'E08.1', 'E08.2', 'E10.1', 'E10.2', 'E10.3', 'E11'):
            prediction, stages, _ = segment(image, method_id, params, return_intermediates=True)
        else:
            prediction = segment(image, method_id, params)
        processing_seconds = time.perf_counter() - started
        counts = calculate_evaluation_counts(truth, prediction)
        isolated = isolated_false_detections(prediction, truth, counts['FP']) if method_id in ISOLATED_METHODS else {}
        refinement = {}
        if method_id == 'E05.2':
            from .adaptive_refinement import refinement_metrics
            refinement = refinement_metrics(stages, truth, prediction)
        structural = {}
        if method_id == 'E07.1':
            from .structural_filter import structural_metrics
            structural = structural_metrics(stages, truth, prediction)
        connections = {}
        if method_id == 'E07.2':
            from .skeleton_connections import connection_metrics
            connections = connection_metrics(stages, truth, prediction)
        fusion = {}
        if method_id == 'E08.1':
            from .consensus_fusion import fusion_metrics
            fusion = fusion_metrics(stages, truth, prediction)
        if method_id == 'E08.2':
            from .candidate_recovery import recovery_metrics as candidate_metrics
            fusion = candidate_metrics(stages, truth, prediction)
        if method_id == 'E10.1':
            from .growth_control import growth_metrics
            fusion = {**growth_metrics(stages, truth, prediction), 'growth_evaluation': True}
        if method_id == 'E10.2':
            from .branch_refinement import branch_metrics
            fusion = branch_metrics(stages, truth, prediction)
        if method_id == 'E10.3':
            from .local_contrast_recovery import local_metrics
            fusion = {**local_metrics(stages, truth, prediction), 'local_evaluation': True}
        if method_id == 'E11':
            from .aggressive_segmentation import aggressive_metrics
            fusion = {**aggressive_metrics(stages, truth, prediction), 'aggressive_evaluation': True}
        if method_id == 'E12':
            from .adaptive_resegmentation import resegmentation_metrics
            fusion = {**resegmentation_metrics(stages, truth, prediction), 'resegmentation_evaluation': True}
        if method_id == 'E13':
            from .directional_segmentation import directional_metrics
            fusion = directional_metrics(stages, truth)
        recovery = recovery_metrics(stages, truth) if reconstructing else {}
        return {'id': image_id, 'category': record['category'], 'counts': counts,
                'metrics': calculate_metrics(counts), **isolated, **recovery, **refinement, **structural, **connections, **fusion,
                'predicted_crack_fraction': float(prediction.mean()),
                'processing_seconds': processing_seconds}
    except Exception as exc:
        raise RuntimeError(f'{method_id} falhou na imagem {image_id}: {exc}') from exc


def _available_cpus():
    return max(1, os.cpu_count() or 1)


def _platform_worker_limit():
    return WINDOWS_PROCESS_LIMIT if platform.system() == 'Windows' else _available_cpus()


def _worker_count(mode, custom=None):
    cpus = _available_cpus()
    platform_limit = _platform_worker_limit()
    if mode == 'sequential':
        return 1
    if mode == 'auto':
        return min(platform_limit, max(1, math.ceil(cpus * 0.75)))
    if mode != 'parallel':
        raise ValueError(f'Modo de processamento inválido: {mode}')
    if custom is None or custom < 1:
        raise ValueError('A quantidade de workers deve ser maior que zero')
    if custom > cpus:
        print(f'[AVISO] Workers ({custom}) excedem as CPUs lógicas disponíveis ({cpus}).')
    if custom > platform_limit:
        raise ValueError(f'A plataforma permite no máximo {platform_limit} workers.')
    return custom


def load_split():
    if not SPLIT.is_file(): raise FileNotFoundError(f'Divisão persistida não encontrada: {SPLIT}')
    with SPLIT.open(encoding='utf-8-sig', newline='') as stream: rows=list(csv.DictReader(stream))
    rows=[r for r in rows if r['new_partition'] in {'train','val'}]
    if not rows: raise ValueError('A divisão não contém treinamento/validação')
    return rows


def _sample(rows, limit, seed):
    ordered=sorted(rows,key=lambda r:r['id'])
    if limit is None or limit>=len(ordered): return ordered
    return sorted(random.Random(seed).sample(ordered,limit),key=lambda r:r['id'])


def evaluate(method_id, rows, params=None, limit=None, seed=42, progress=True,
             mode='sequential', workers=1, executor=None, failures=None):
    selected=_sample(rows,limit,seed)
    started=time.perf_counter()
    results=[]
    own_executor=None
    if mode=='sequential':
        for index,row in enumerate(selected,1):
            try:
                item=_process_one((method_id,params,row,str(DATASET)))
            except Exception as exc:
                if failures is None:
                    raise RuntimeError(str(exc)) from exc
                failures.append({'id':row['id'], 'error':str(exc)})
            else:
                results.append(item)
            if progress: _show_progress(index,len(selected),started,mode)
    else:
        if executor is None:
            own_executor=ProcessPoolExecutor(max_workers=workers,initializer=_worker_init)
            executor=own_executor
        iterator=iter(selected)
        pending={}
        limit_pending=max(1,workers*MAX_PENDING_PER_WORKER)
        completed=0
        try:
            while len(pending)<limit_pending:
                row=next(iterator,None)
                if row is None: break
                future=executor.submit(_process_one,(method_id,params,row,str(DATASET)))
                pending[future]=row
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    row=pending.pop(future)
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        if failures is None or type(exc) is not RuntimeError:
                            for remaining in pending: remaining.cancel()
                            raise RuntimeError(f'{method_id} falhou na imagem {row["id"]}: {exc}') from exc
                        failures.append({'id':row['id'], 'error':str(exc)})
                    completed+=1
                    if progress: _show_progress(completed,len(selected),started,mode)
                    next_row=next(iterator,None)
                    if next_row is not None:
                        new_future=executor.submit(_process_one,(method_id,params,next_row,str(DATASET)))
                        pending[new_future]=next_row
        except KeyboardInterrupt:
            for future in pending: future.cancel()
            raise
        finally:
            if own_executor is not None:
                own_executor.shutdown(wait=True,cancel_futures=True)
    results.sort(key=lambda item:item['id'])
    if progress: print()
    return results,time.perf_counter()-started


def _show_progress(completed,total,started,mode):
    if not total: return
    elapsed=time.perf_counter()-started
    rate=completed/elapsed if elapsed else 0.0
    remaining=(total-completed)/rate if rate else 0.0
    print(f'\rProcessadas: {completed}/{total} ({completed/total:.2%}) | '
          f'{elapsed:.1f}s | {rate:.2f} imagens/s | ETA {remaining:.1f}s',
          end='',flush=True)

def _save(method_ids, params_by_method, partition, seed, limit, per_method, elapsed_by_method,
          processing_info=None, run_id=None, persisted_artifacts=None, overwrite_confirmed=False):
    if run_id is None:
        run_id=input('Identificador desta execução (vazio = timestamp): ').strip()
        if not run_id: run_id=datetime.now().strftime('%Y%m%d_%H%M%S')
    folder=RESULTS/run_id
    if folder.exists() and not persisted_artifacts and not overwrite_confirmed:
        if not _confirm(f'A execução {run_id} já existe. Sobrescrever?'): return
    folder.mkdir(parents=True,exist_ok=True)
    config={'run_id':run_id,'created_at':datetime.now(timezone.utc).isoformat(),'methods':method_ids,
            'parameters':params_by_method,'partition':partition,'seed':seed,'limit':limit,
            'image_ids':{method:[item['id'] for item in items] for method,items in per_method.items()},
            'category_counts':{method:{cat:sum(item['category']==cat for item in items) for cat in ('positive','negative')} for method,items in per_method.items()},
            'elapsed_seconds':elapsed_by_method,
            'pilot_parameters_unavailable':sorted(PILOT_UNAVAILABLE)}
    if processing_info is not None: config['processing']=processing_info
    metrics={method:summarize_evaluation(items) for method,items in per_method.items()}
    artifacts={
        'configuration.json':json.dumps(config,indent=2,ensure_ascii=False),
        'metrics.json':json.dumps(metrics,indent=2,ensure_ascii=False),
    }
    fields=['method','id','category','TP','TN','FP','FN','IoU','Precision','Recall','F1','FPR','predicted_crack_fraction','processing_seconds']
    extra_fields = ISOLATED_FIELDS if ISOLATED_METHODS.intersection(method_ids) else ()
    if 'E04.2' in method_ids:
        extra_fields += RECOVERY_FIELDS
    if 'E05.2' in method_ids:
        from .adaptive_refinement import REFINEMENT_COUNTS, REFINEMENT_RATIOS
        extra_fields += REFINEMENT_COUNTS + tuple(REFINEMENT_RATIOS) + ('refinement_diagnostics',)
    if 'E07.1' in method_ids:
        from .structural_filter import STRUCTURAL_COUNTS, STRUCTURAL_RATIOS
        extra_fields += STRUCTURAL_COUNTS + tuple(STRUCTURAL_RATIOS)
    if 'E07.2' in method_ids:
        from .skeleton_connections import COUNTS, DERIVED
        extra_fields += COUNTS + DERIVED
    if 'E08.1' in method_ids:
        from .consensus_fusion import FIELDS
        extra_fields += FIELDS + ('fusion_diagnostics',)
    if 'E08.2' in method_ids:
        from .candidate_recovery import FIELDS
        extra_fields += FIELDS + ('fusion_diagnostics',)
    if 'E10.1' in method_ids:
        from .growth_control import FIELDS
        extra_fields += FIELDS + ('fusion_diagnostics',)
    if 'E10.2' in method_ids:
        from .branch_refinement import FIELDS
        extra_fields += FIELDS + ('branch_diagnostics',)
    if 'E10.3' in method_ids:
        from .local_contrast_recovery import FIELDS
        extra_fields += FIELDS
    if 'E11' in method_ids:
        from .aggressive_segmentation import FIELDS
        extra_fields += FIELDS
    if 'E12' in method_ids:
        from .adaptive_resegmentation import FIELDS
        extra_fields += FIELDS
    if 'E13' in method_ids:
        from .directional_segmentation import FIELDS
        extra_fields += FIELDS
    extra_fields = tuple(dict.fromkeys(extra_fields))
    fields.extend(extra_fields)
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
    for method,items in per_method.items():
        for item in items:
            counts=item['counts']
            item_metrics=item.get('metrics') or calculate_metrics(counts)
            writer.writerow({'method':method,'id':item['id'],'category':item['category'],**counts,
                             'IoU':item_metrics.get('IoU'),'Precision':item_metrics.get('Precision'),
                             'Recall':item_metrics.get('Recall'),'F1':item_metrics.get('F1'),
                             'FPR':item_metrics.get('FPR'),'predicted_crack_fraction':item.get('predicted_crack_fraction'),
                             'processing_seconds':item.get('processing_seconds'),
                             **{key:json.dumps(item.get(key), ensure_ascii=False) if key in ('refinement_diagnostics', 'fusion_diagnostics', 'branch_diagnostics', 'local_histograms', 'directional_diagnostics') and key in item else item.get(key) for key in extra_fields}})
    artifacts['per_image.csv']=stream.getvalue()
    if len(method_ids)>1:
        fields=['method','IoU_Crack','F1','Precision','Recall','negative_FPR','negative_empty_prediction_fraction','mean_seconds_per_image']
        stream=io.StringIO(newline='')
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for method,items in per_method.items():
            summary=metrics[method]
            crack_metrics=summary.get('crack') or {}
            negative_metrics=(summary.get('negative') or {}).get('metrics') or {}
            durations=[item.get('processing_seconds') for item in items]
            mean_duration=float(np.mean(durations)) if durations and all(value is not None for value in durations) else None
            writer.writerow({'method':method,'IoU_Crack':crack_metrics.get('IoU'),'F1':crack_metrics.get('F1'),
                             'Precision':crack_metrics.get('Precision'),'Recall':crack_metrics.get('Recall'),
                             'negative_FPR':negative_metrics.get('FPR'),
                             'negative_empty_prediction_fraction':negative_metrics.get('empty_prediction_fraction'),
                             'mean_seconds_per_image':mean_duration})
        artifacts['comparison.csv']=stream.getvalue()

    if persisted_artifacts is None: persisted_artifacts=set()
    for name,contents in artifacts.items():
        if name in persisted_artifacts: continue
        if name.endswith('.csv'):
            with (folder/name).open('w',encoding='utf-8',newline='') as output:
                output.write(contents)
        else:
            (folder/name).write_text(contents,encoding='utf-8')
        persisted_artifacts.add(name)
    return folder


def _print_summary(summary):
    for section in ('crack','background','positive','negative'):
        data=summary[section]
        metrics=data if section in ('crack','background') else data['metrics']
        print(f'\n{section}:')
        if metrics is None: print('  indisponível');continue
        for key in ('IoU','F1','Precision','Recall','Accuracy','Specificity','FPR',
                    'false_positive_pixels','false_positive_fraction','mean_false_positive_fraction_per_image',
                    'empty_prediction_images','empty_prediction_fraction','mean_image_iou','median_image_iou'):
            if key in metrics:
                value=metrics[key]
                print(f'  {key}: {value:.4f}' if value is not None else f'  {key}: indisponível')



def _choose(title, options, allow_back=True):
    """Numeric submenu. Return selected value, or None for back."""
    while True:
        print(f'\n{title}')
        for key, label, value in options:
            print(f'  {key} — {label}')
        if allow_back:
            print('  0 — Voltar')
        answer=input('Opção: ').strip()
        if allow_back and answer == '0': return None
        match=next((value for key, _, value in options if answer==key),None)
        if match is not None: return match
        print('Opção inválida. Informe um dos números exibidos.')


def _method_menu(multiple=False):
    print('\nMétodos de segmentação:')
    prior_group = None
    for index, (method_id, name) in enumerate(METHODS.items(),1):
        group = method_id.split('.')[0]
        if group != prior_group:
            print(f'\n  Grupo {group}:')
            prior_group = group
        print(f'  {index:02d}. {method_id} — {name}')
    if multiple:
        print('\n  B — Todos os métodos B00\n  E — Todos os métodos E01 (8)')
        print('  N — Somente os cinco métodos novos E01\n  T — Todos os métodos')
        print('  00 — Voltar')
    else:
        print('  00. Voltar')
    while True:
        answer=input('Método(s): ').strip().upper()
        if answer in {'00','0'}: return None
        if multiple and answer=='T': return list(METHODS)
        if multiple and answer=='B': return [method for method in METHODS if method.startswith('B00.')]
        if multiple and answer=='E': return list(E01_METHODS)
        if multiple and answer=='N': return list(E01_NEW_METHODS)
        try:
            selected=[]
            for token in answer.split(','):
                token=token.strip()
                if not token: raise ValueError
                if '-' in token:
                    if not multiple: raise ValueError
                    parts=token.split('-')
                    if len(parts)!=2: raise ValueError
                    first,last=(int(part) for part in parts)
                    if first<1 or last>len(METHODS) or first>last: raise ValueError
                    selected.extend(range(first,last+1))
                else:
                    number=int(token)
                    if number<1 or number>len(METHODS): raise ValueError
                    selected.append(number)
            ids=list(METHODS)
            unique=[]
            for number in selected:
                method_id=ids[number-1]
                if method_id not in unique: unique.append(method_id)
            if not multiple and len(unique)!=1: raise ValueError
            print('Selecionado(s):')
            for method_id in unique: print(f'  {method_id}: {METHODS[method_id]}')
            return unique if multiple else unique[0]
        except ValueError:
            format_hint='Use números, intervalos e vírgulas, B, E, N ou T.' if multiple else f'Informe um número de 01 a {len(METHODS):02d}.'
            print(f'Entrada inválida. {format_hint}')


def _rows_for(rows, partition, category):
    part={'train':'train','val':'val'}[partition]
    category_value={'positive':'positive','negative':'negative','both':None}[category]
    return [r for r in rows if r['new_partition']==part and (category_value is None or r['category']==category_value)]


def _select_partition():
    return _choose('Selecione a partição:', [('1','Treinamento','train'),('2','Validação','val')])


def _select_category():
    return _choose('Selecione a categoria:', [('1','Positivas','positive'),('2','Negativas','negative'),('3','Ambas','both')])


def _select_record(rows):
    mode=_choose('Seleção da imagem:', [('1','Aleatória','random'),('2','Informar ID','id')])
    if mode is None: return None
    if mode=='random': return random.choice(rows)
    while True:
        image_id=input('ID da imagem (0 para voltar): ').strip()
        if image_id=='0': return None
        record=next((row for row in rows if row['id']==image_id),None)
        if record is not None: return record
        print('ID não encontrado nesta seleção. Tente novamente.')


def _parameters(method):
    defaults=dict(DEFAULTS[method])
    print(f'Parâmetros atuais {method}: {defaults}')
    raw=input('Sobrescritas em JSON (Enter mantém; 0 volta): ').strip()
    if raw=='0': return None
    if raw:
        overrides=json.loads(raw)
        if not isinstance(overrides,dict): raise ValueError('Parâmetros devem ser um objeto JSON')
        defaults.update(overrides)
    return defaults


def _confirm(prompt):
    return _choose(prompt,[('1','Sim',True),('2','Não',False)],allow_back=False)


def _select_processing():
    mode=_choose('Modo de processamento:',[('1','Sequencial','sequential'),
        ('2','Paralelo automático','auto'),('3','Paralelo personalizado','custom')])
    if mode is None: return None
    cpus=_available_cpus()
    if mode=='sequential': workers=1
    elif mode=='auto': workers=_worker_count('auto')
    else:
        while True:
            raw=input(f'Quantidade de workers (CPUs lógicas: {cpus}; 0 volta): ').strip()
            if raw=='0': return None
            try:
                workers=_worker_count('parallel',int(raw))
                break
            except ValueError as exc:
                print(f'Quantidade inválida: {exc}')
    selected_mode='sequential' if mode=='sequential' else 'parallel'
    print(f'Modo: {"sequencial" if selected_mode=="sequential" else "paralelo"}')
    print(f'CPUs lógicas disponíveis: {cpus}')
    print(f'Workers utilizados: {workers}')
    print('Threads OpenCV por worker: 1' if selected_mode=='parallel' else 'Threads internas: configuração padrão do processo principal')
    return selected_mode,workers,cpus


def _display_source_runs(entries):
    print('\nExecuções disponíveis para consolidação:')
    for index, entry in enumerate(entries, 1):
        if entry['config'] is None:
            print(f'  {index}. {entry["run_id"]} | configuração indisponível: {entry["error"]}')
            continue
        counts=entry['category_counts']
        categories=[]
        if counts['positive']: categories.append(f'positivas {counts["positive"]}')
        if counts['negative']: categories.append(f'negativas {counts["negative"]}')
        artifact_note=(f' | faltam: {", ".join(entry["missing_artifacts"])}'
                       if entry['missing_artifacts'] else '')
        print(f'  {index}. {entry["run_id"]} | partição {entry["partition"]} | '
              f'{", ".join(categories) or "categoria indisponível"} | {entry["images"]} imagens | '
              f'{len(entry["methods"])} métodos ({", ".join(entry["methods"])}) | '
              f'{entry["created_at"]}{artifact_note}')


def _show_consolidation_report(result):
    for error in result['global_errors']:
        print('Verificação:',error)
    rows=comparison_rows(result)
    print('\nResultados consolidados (métricas globais calculadas sobre contagens somadas):')
    print(f'{"Método":<9} {"Status":<13} {"Imagens":>7} {"IoU global":>11} '
          f'{"IoU positivas":>14} {"F1":>9} {"Precision":>10} {"Recall":>9} '
          f'{"FPR negativas":>14} {"Negativas vazias %":>18}')
    fmt=lambda value: 'indisponível' if value is None else f'{value:.4f}'
    fmt_percent=lambda value: 'indisponível' if value is None else f'{value*100:.2f}%'
    for row in rows:
        empty=fmt_percent(row['negative_empty_prediction_fraction'])
        print(f'{row["method"]:<9} {row["status"]:<13} {row["images"]:>7} '
              f'{fmt(row["IoU_global"]):>11} {fmt(row["IoU_positive"]):>14} '
              f'{fmt(row["F1_global"]):>9} {fmt(row["Precision_global"]):>10} '
              f'{fmt(row["Recall_global"]):>9} {fmt(row["FPR_negative"]):>14} {empty:>18}')

    missing_groups={}
    for method, item in result['methods'].items():
        print(f'\n{method} — {item["status"]}: {len(item["items"])}/{len(result["expected_images"])} imagens; '
              f'positivas {item["category_counts"]["positive"]}, negativas {item["category_counts"]["negative"]}')
        if item['errors']:
            for error in item['errors']:
                print('  Incompatibilidade:',error)
        if item['duplicate_ids']:
            print('  IDs duplicados:',', '.join(item['duplicate_ids']))
        if item['missing_ids']:
            print(f'  Imagens faltantes: {len(item["missing_ids"])}')
            missing_groups.setdefault(tuple(item['missing_ids']),[]).append(method)
        if item['extra_ids']:
            print('  IDs fora da partição esperada:',', '.join(item['extra_ids']))
        summary=item['summary']
        if summary is None:
            continue
        global_counts=summary['counts']; global_metrics=summary['global']
        print('  Global: contagens',global_counts,'| IoU Crack',fmt(global_metrics['IoU']),
              '| IoU Background',fmt(summary['background']['IoU']), '| F1',fmt(global_metrics['F1']),
              '| Precision',fmt(global_metrics['Precision']),'| Recall',fmt(global_metrics['Recall']),
              '| Accuracy',fmt(global_metrics['Accuracy']),'| Specificity',fmt(global_metrics['Specificity']),
              '| FPR',fmt(global_metrics['FPR']))
        positive=(summary['positive'] or {}).get('metrics')
        if positive is None:
            print('  Positivas: indisponível')
        else:
            print('  Positivas: IoU',fmt(positive['IoU']),'| IoU médio/imagem',fmt(positive['mean_image_iou']),
                  '| IoU mediano/imagem',fmt(positive['median_image_iou']),'| Precision',fmt(positive['Precision']),
                  '| Recall',fmt(positive['Recall']),'| F1',fmt(positive['F1']),'| FPR',fmt(positive['FPR']))
        negative=(summary['negative'] or {}).get('metrics')
        if negative is None:
            print('  Negativas: indisponível')
        else:
            false_detections=sum(row['category']=='negative' and row['counts']['FP']>0 for row in item['items'])
            negative_count=item['category_counts']['negative']
            false_detection_fraction=false_detections/negative_count if negative_count else None
            print('  Negativas: pixels FP',negative['false_positive_pixels'],'| FPR',fmt(negative['FPR']),
                  '| máscaras vazias',f'{negative["empty_prediction_images"]}/{negative_count} ({fmt_percent(negative["empty_prediction_fraction"])})',
                  '| imagens com falso positivo',f'{false_detections}/{negative_count} ({fmt_percent(false_detection_fraction)})')
    for missing_ids, methods in missing_groups.items():
        print(f'\nIDs faltantes para {", ".join(methods)} ({len(missing_ids)}):')
        print(', '.join(missing_ids))


def _consolidate_menu():
    entries=list_source_runs(RESULTS)
    if not entries:
        print('Nenhuma execução disponível para consolidação.')
        return
    _display_source_runs(entries)
    while True:
        answer=input('\nSelecione as execuções por número, separadas por vírgulas (0 volta): ').strip()
        if answer=='0': return
        try:
            indices=parse_run_selection(answer,len(entries))
            break
        except ValueError as exc:
            print('Seleção inválida:',exc)
    selected=[entries[index-1]['run_id'] for index in indices]
    result=consolidate_runs(RESULTS,SPLIT,selected)
    if not result['can_consolidate']:
        _show_consolidation_report(result)
        return
    _show_consolidation_report(result)
    if not any(item['items'] for item in result['methods'].values()):
        print('\nNenhum resultado íntegro disponível para persistir.')
        return
    if not _confirm('\nSalvar a consolidação com os estados completos/parciais apresentados?'):
        return
    run_id=input('Identificador da consolidação [B00-CONSOLIDATED]: ').strip() or 'B00-CONSOLIDATED'
    folder=RESULTS/run_id
    overwrite=False
    if folder.exists():
        try:
            existing=json.loads((folder/'configuration.json').read_text(encoding='utf-8'))
        except Exception:
            print('O diretório existe e não é uma consolidação identificável; será preservado.')
            return
        if not existing.get('consolidation'):
            print('O diretório pertence a uma execução original; será preservado.')
            return
        overwrite=_confirm(f'A consolidação {run_id} já existe. Sobrescrever?')
        if not overwrite: return
    saved=save_consolidation(RESULTS,run_id,result,overwrite=overwrite)
    print('Consolidação salva em:',saved)


def _consolidate_e01_menu():
    baseline=RESULTS/'B00-CONSOLIDATED'
    if not (baseline/'configuration.json').is_file():
        print('A execução histórica B00-CONSOLIDATED não foi encontrada; E01 não pode usar a baseline histórica.')
        return
    candidates=[entry for entry in list_source_runs(RESULTS,include_consolidations=True)
                if not entry.get('is_consolidation') and
                any(method in E01_NEW_METHODS for method in entry.get('methods',[]))]
    if not candidates:
        print('Nenhuma execução com os cinco métodos novos E01 foi encontrada.')
        return
    print('A execução histórica B00-CONSOLIDATED será incluída automaticamente para '
          'E01.01, E01.06 e E01.08. Os resultados E01 equivalentes encontrados em novas '
          'execuções serão ignorados nesta consolidação.')
    _display_source_runs(candidates)
    while True:
        answer=input('\nSelecione as execuções dos métodos novos E01 por número (0 volta): ').strip()
        if answer=='0': return
        try:
            indices=parse_run_selection(answer,len(candidates))
            break
        except ValueError as exc:
            print('Seleção inválida:',exc)
    selected=[candidates[index-1]['run_id'] for index in indices]
    result=consolidate_e01_runs(RESULTS,SPLIT,selected)
    if not result['can_consolidate']:
        _show_consolidation_report(result)
        return
    _show_consolidation_report(result)
    print('\nEquivalências históricas usadas:')
    for method, provenance in result['method_mapping'].items():
        if provenance['equivalent_historical_result']:
            print(f'  {method} ← {provenance["source_method"]} em {provenance["source_run"]}')
    if not any(item['items'] for item in result['methods'].values()):
        print('\nNenhum resultado íntegro disponível para persistir.')
        return
    if not _confirm('\nSalvar a consolidação E01 com os estados completos/parciais apresentados?'):
        return
    run_id=input('Identificador da consolidação [E01-CONSOLIDATED]: ').strip() or 'E01-CONSOLIDATED'
    folder=RESULTS/run_id
    overwrite=False
    if run_id in result['source_runs']:
        print('O identificador pertence a uma execução de origem e será preservado.')
        return
    if folder.exists():
        try:
            existing=json.loads((folder/'configuration.json').read_text(encoding='utf-8'))
        except Exception:
            print('O diretório existe e não é uma consolidação identificável; será preservado.')
            return
        if not existing.get('consolidation'):
            print('O diretório pertence a uma execução original; será preservado.')
            return
        overwrite=_confirm(f'A consolidação {run_id} já existe. Sobrescrever?')
        if not overwrite: return
    saved=save_consolidation(RESULTS,run_id,result,overwrite=overwrite)
    print('Consolidação E01 salva em:',saved)


def run_menu():
    while True:
        print('\n========================================\n     CRACKS-4K | SEGMENTAÇÃO DE FISSURAS\n========================================')
        print('Dataset\n1. Consultar informações\n2. Visualizar imagem e ground truth\n\nExperimentos\n3. Segmentar uma imagem\n4. Avaliar configuração\n5. Comparar configurações\n9. Varredura de parâmetros\n10. Diagnóstico cromático E05.1\n\nResultados\n6. Consultar resultados\n7. Consolidar resultados\n8. Consolidar ablação E01\n\n0. Sair')
        print('11. Avaliacao final de validacao (FINAL_VALIDATION)')
        option=input('Opção: ').strip()
        if option=='0': return
        if option not in {'1','2','3','4','5','6','7','8','9','10','11'}:
            print('Opção inválida. Informe um número de 0 a 11.')
            continue
        if option=='11':
            try:
                import sys
                from .final_validation import run
                run(sys.modules[__name__])
            except (OSError, ValueError) as exc:
                print(exc)
            except KeyboardInterrupt:
                print('Validacao interrompida. Os checkpoints concluidos foram preservados.')
            except Exception:
                traceback.print_exc()
            continue
        if option=='10':
            try:
                import sys
                from .chromatic_diagnostics import run_menu as run_chromatic_menu
                run_chromatic_menu(sys.modules[__name__])
            except (ValueError, OSError) as exc:
                print(f'Erro: {exc}')
            except KeyboardInterrupt:
                print('Diagnostico interrompido.')
            except Exception:
                traceback.print_exc()
            continue
        if option=='9':
            try:
                import sys
                from .parameter_sweep import run_sweep_menu
                run_sweep_menu(sys.modules[__name__])
            except (ValueError, FileNotFoundError) as exc:
                print(f'Erro na varredura: {exc}')
            except Exception as exc:
                print(f'Erro inesperado ({type(exc).__name__}): {exc}')
                traceback.print_exc()
            continue
        if option=='8':
            try:
                _consolidate_e01_menu()
            except (ValueError,FileNotFoundError) as exc:
                print(f'Erro na consolidação E01: {exc}')
            except Exception as exc:
                print(f'Erro inesperado na consolidação E01 ({type(exc).__name__}): {exc}')
                traceback.print_exc()
            continue
        if option=='7':
            try:
                _consolidate_menu()
            except (ValueError,FileNotFoundError) as exc:
                print(f'Erro na consolidação: {exc}')
            except Exception as exc:
                print(f'Erro inesperado na consolidação ({type(exc).__name__}): {exc}')
                traceback.print_exc()
            continue
        if option=='6':
            if not RESULTS.exists(): print('Nenhum resultado salvo.'); continue
            from .experiment_catalog import catalog, load_favorites
            catalog_entries=catalog(RESULTS); favorite_data=load_favorites(catalog_entries)
            if not (RESULTS/'experiment_favorites.json').exists():
                from .experiment_catalog import save_favorites
                save_favorites(favorite_data)
            print('\nReferências e favoritos:')
            for ref_id,ref in favorite_data.get('references',{}).items():
                print(f"  {ref_id}: {ref.get('name',ref['config_id'])} — {ref['run_id']} / {ref['config_id']}")
            for favorite in favorite_data.get('favorites',[]):
                print(f"  Favorito: {favorite.get('name')} — {favorite['run_id']} / {favorite['config_id']}")
            print('\nCatálogo: execução | família | partição | configuração | método | imagens | IoU | situação')
            for entry in catalog_entries:
                iou=entry['metrics'].get('IoU')
                print(f"  {entry['run_id']} | {entry['family']} | {entry['partition']} | {entry['config_id']} | "
                      f"{entry['method']} | {entry['images']} | {iou if iou is not None else 'indisponível'} | "
                      f"{'completa' if entry['complete'] else 'incompleta'}")
            selected=input('ID da execução para exibir (Enter volta ao menu): ').strip()
            file=RESULTS/selected/'metrics.json'
            if selected and file.exists(): print(file.read_text(encoding='utf-8'))
            elif selected: print('Execução não encontrada.')
            continue
        try:
            rows=load_split()
            if option=='1':
                print(f'CSV da divisão: {SPLIT}')
                with SPLIT.open(encoding='utf-8-sig',newline='') as stream: all_rows=list(csv.DictReader(stream))
                for part,label in (('train','Treinamento'),('val','Validação'),('test','Teste')):
                    items=[r for r in all_rows if r['new_partition']==part]
                    print(f'{label}: {len(items)} imagens; positivas {sum(r["category"]=="positive" for r in items)}, negativas {sum(r["category"]=="negative" for r in items)}')
                continue
            partition=_select_partition()
            if partition is None: continue
            category=_select_category()
            if category is None: continue
            candidates=_rows_for(rows,partition,category)
            if not candidates: print('Nenhuma imagem corresponde a essa seleção.'); continue
            if option in {'2','3'}:
                record=_select_record(candidates)
                if record is None: continue
                image,truth=load_sample(DATASET/record['image_path'],DATASET/record['mask_path'] if record['mask_path'] else None,record['category'])
                if option=='2': show_sample(image,truth,image_id=record['id']); continue
                method=_method_menu()
                if method is None: continue
                params=_parameters(method)
                if params is None: continue
                intermediates=_choose('Exibir etapas intermediárias?', [('1','Sim',True),('2','Não',False)],allow_back=False)
                pred,stages,params=segment(image,method,params,return_intermediates=True)
                counts=calculate_evaluation_counts(truth,pred);metrics=calculate_metrics(counts)
                print('Método:',method,'| Parâmetros:',params,'| Métricas:',metrics)
                show_sample(image,truth,pred,record['id'],stages if intermediates else None,metrics)
                continue

            methods=_method_menu(multiple=option=='5')
            if methods is None: continue
            # A single-method evaluation returns one ID string, while comparison
            # returns a list. Normalize both cases before iterating over methods.
            if isinstance(methods,str): methods=[methods]
            for method in methods: print(f'  {method}: {METHODS[method]}')
            scope=_choose('Escopo da avaliação:', [('1','Partição completa','all'),('2','Amostra limitada','sample')])
            if scope is None: continue
            processing=_select_processing()
            if processing is None: continue
            mode,workers,cpus=processing
            limit=None
            if scope=='sample':
                while True:
                    amount=input(f'Quantidade de imagens (máximo {len(candidates)}): ').strip()
                    try:
                        limit=int(amount)
                        if 1<=limit<=len(candidates): break
                    except ValueError: pass
                    print('Informe uma quantidade válida dentro do intervalo apresentado.')
            seed_text=input('Seed da amostragem [42]: ').strip()
            while seed_text and not seed_text.lstrip('-').isdigit():
                print('A seed deve ser um número inteiro.')
                seed_text=input('Seed da amostragem [42]: ').strip()
            seed=int(seed_text) if seed_text else 42
            params={}
            for method in methods:
                try:
                    value=_parameters(method)
                    if value is None: params={};break
                    params[method]=value
                except (ValueError,json.JSONDecodeError) as exc:
                    print(f'Parâmetros inválidos: {exc}. Retornando ao menu principal.')
                    params={};break
            if not params: continue
            by_method={};elapsed={};evaluation_started=time.perf_counter()
            pool=None
            try:
                if mode=='parallel':
                    pool=ProcessPoolExecutor(max_workers=workers,initializer=_worker_init)
                print(f'Modo: {"paralelo" if mode=="parallel" else "sequencial"} | '
                      f'CPUs lógicas: {cpus} | Workers: {workers} | Imagens por método: {limit or len(candidates)}')
                for method in methods:
                    print(f'\nAvaliando {method} — {METHODS[method]}')
                    by_method[method],elapsed[method]=evaluate(
                        method,candidates,params[method],limit,seed,mode=mode,
                        workers=workers,executor=pool)
                    _print_summary(summarize_evaluation(by_method[method]))
                    print(f'Tempo decorrido: {elapsed[method]:.2f}s; '
                          f'tempo médio individual: {np.mean([i["processing_seconds"] for i in by_method[method]]):.4f}s; '
                          f'tempo decorrido/imagem: {elapsed[method]/len(by_method[method]):.4f}s; '
                          f'throughput: {len(by_method[method])/elapsed[method]:.2f} imagens/s')
            except KeyboardInterrupt:
                print('\nExecução interrompida. Os resultados incompletos não serão salvos.')
                continue
            except Exception as exc:
                print(f'\nAvaliação interrompida sem salvar ({type(exc).__name__}): {exc}')
                traceback.print_exc()
                continue
            finally:
                if pool is not None: pool.shutdown(wait=True,cancel_futures=True)
            total_elapsed=time.perf_counter()-evaluation_started
            total_images=sum(len(items) for items in by_method.values())
            processing_info={'mode':mode,'logical_cpus':cpus,'workers':workers,
                'opencv_threads_per_worker':1 if mode=='parallel' else None,
                'elapsed_seconds_total':total_elapsed,
                'throughput_images_per_second':total_images/total_elapsed if total_elapsed else None,
                'elapsed_seconds_by_method':elapsed}
            if _confirm('Salvar os resultados?'):
                run_id=input('Identificador desta execução (vazio = timestamp): ').strip()
                if not run_id: run_id=datetime.now().strftime('%Y%m%d_%H%M%S')
                folder=RESULTS/run_id
                overwrite_confirmed=not folder.exists()
                if not overwrite_confirmed:
                    overwrite_confirmed=_confirm(f'A execução {run_id} já existe. Sobrescrever?')
                if not overwrite_confirmed: continue
                persisted_artifacts=set()
                while True:
                    try:
                        saved_folder=_save(methods,params,partition,seed,limit,by_method,elapsed,
                            processing_info,run_id,persisted_artifacts,overwrite_confirmed=True)
                        print('Resultados salvos em:',saved_folder)
                        break
                    except Exception as exc:
                        names=', '.join(sorted(persisted_artifacts)) or 'nenhum'
                        print(f'Salvamento incompleto ({type(exc).__name__}): {exc}')
                        print(f'Artefatos persistidos: {names}. Execução em memória preservada.')
                        traceback.print_exc()
                        if not _confirm('Tentar salvar novamente sem repetir a avaliação?'):
                            break
        except (ValueError,FileNotFoundError) as exc:
            print(f'Erro: {exc}')
        except Exception as exc:
            print(f'Erro inesperado ({type(exc).__name__}): {exc}')
            traceback.print_exc()



