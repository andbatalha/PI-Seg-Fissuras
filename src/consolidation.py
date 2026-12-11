"""Validation and consolidation of previously persisted experiment results."""
import csv
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from .evaluation import calculate_metrics, summarize_evaluation
from .segmentation import (METHODS, DEFAULTS, B00_METHODS, E01_EQUIVALENTS,
                           E01_METHODS, E01_NEW_METHODS)

COUNTS = ('TP', 'TN', 'FP', 'FN')
PER_IMAGE_FIELDS = ('method', 'id', 'category', *COUNTS, 'IoU', 'Precision',
                    'Recall', 'F1', 'FPR', 'predicted_crack_fraction', 'processing_seconds')
COMPARISON_FIELDS = ('method', 'images', 'status', 'IoU_global', 'IoU_positive',
                     'F1_global', 'Precision_global', 'Recall_global', 'FPR_negative',
                     'negative_empty_prediction_fraction')


def list_source_runs(results_root, include_consolidations=False):
    """Return run folders and concise metadata for the interactive selector."""
    entries = []
    root = Path(results_root)
    if not root.is_dir():
        return entries
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        config_path = folder / 'configuration.json'
        entry = {'run_id': folder.name, 'folder': folder, 'config': None, 'error': None}
        if not config_path.is_file():
            entry['error'] = 'configuration.json ausente'
            entries.append(entry)
            continue
        try:
            config = json.loads(config_path.read_text(encoding='utf-8'))
            is_consolidation = bool(config.get('consolidation'))
            if is_consolidation and not include_consolidations:
                continue
            entry['config'] = config
            metadata = config.get('consolidation') or {}
            counts = config.get('category_counts') or {}
            first_counts = next(iter(counts.values()), {})
            image_ids = config.get('image_ids') or {}
            first_ids = next(iter(image_ids.values()), [])
            positives = first_counts.get('positive', 0)
            negatives = first_counts.get('negative', 0)
            entry.update({
                'partition': config.get('partition') or metadata.get('partition', 'indisponível'),
                'category_counts': {'positive': positives, 'negative': negatives},
                'images': len(first_ids) or positives + negatives,
                'methods': config.get('methods') or [],
                'created_at': config.get('created_at', 'indisponível'),
                'is_consolidation': is_consolidation,
                'missing_artifacts': [name for name in ('metrics.json', 'per_image.csv')
                                      if not (folder / name).is_file()],
            })
        except Exception as exc:
            entry['error'] = f'{type(exc).__name__}: {exc}'
        entries.append(entry)
    return entries


def parse_run_selection(answer, count):
    """Parse comma-separated 1-based run numbers, removing duplicate choices."""
    selected = []
    for token in answer.split(','):
        token = token.strip()
        if not token or not token.isdigit():
            raise ValueError('Use números separados por vírgulas.')
        number = int(token)
        if number < 1 or number > count:
            raise ValueError(f'Informe números entre 1 e {count}.')
        if number not in selected:
            selected.append(number)
    if not selected:
        raise ValueError('Selecione ao menos uma execução.')
    return selected


def _numeric_equal(left, right, tolerance=1e-9):
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, (int, float)) and not isinstance(right, bool):
        return math.isfinite(float(left)) and math.isfinite(float(right)) and abs(left - right) <= tolerance
    return left == right


def _same_structure(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_structure(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_structure(a, b) for a, b in zip(left, right))
    return _numeric_equal(left, right)


def _read_saved_metrics(path):
    if not path.is_file():
        raise ValueError('metrics.json ausente')
    result = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(result, dict):
        raise ValueError('metrics.json não contém um objeto')
    return result


def _read_per_image(path):
    if not path.is_file():
        raise ValueError('per_image.csv ausente')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = set(PER_IMAGE_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'colunas ausentes em per_image.csv: {sorted(missing)}')
        return list(reader)


def _parse_item(row, split_by_id):
    image_id = row['id']
    category = row['category']
    split_record = split_by_id.get(image_id)
    if split_record is None:
        raise ValueError(f'ID não existe na divisão experimental: {image_id}')
    if category != split_record['category']:
        raise ValueError(f'categoria divergente para {image_id}: {category} != {split_record["category"]}')
    counts = {key: int(row[key]) for key in COUNTS}
    if any(value < 0 for value in counts.values()):
        raise ValueError(f'contagens negativas para {image_id}')
    total_pixels = sum(counts.values())
    if total_pixels <= 0:
        raise ValueError(f'contagem total de pixels inválida para {image_id}')
    if category == 'negative' and counts['TP'] + counts['FN'] != 0:
        raise ValueError(f'ground truth negativa contém pixels de fissura: {image_id}')

    metrics = calculate_metrics(counts)
    for key in ('IoU', 'Precision', 'Recall', 'F1', 'FPR'):
        stored = row.get(key)
        stored_value = float(stored) if stored not in (None, '') else None
        if not _numeric_equal(stored_value, metrics[key]):
            raise ValueError(f'métrica {key} inconsistente para {image_id}')
    predicted_fraction = row.get('predicted_crack_fraction')
    predicted_fraction = float(predicted_fraction) if predicted_fraction not in (None, '') else None
    expected_fraction = (counts['TP'] + counts['FP']) / total_pixels
    if not _numeric_equal(predicted_fraction, expected_fraction):
        raise ValueError(f'fração de fissura prevista inconsistente para {image_id}')
    processing_seconds = row.get('processing_seconds')
    processing_seconds = float(processing_seconds) if processing_seconds not in (None, '') else None
    return {'id': image_id, 'category': category, 'counts': counts, 'metrics': metrics,
            'predicted_crack_fraction': predicted_fraction,
            'processing_seconds': processing_seconds}


def _validate_method_in_run(method, config, saved_metrics, rows, split_by_id, partition):
    errors = []
    declared_methods = config.get('methods')
    if not isinstance(declared_methods, list):
        errors.append('lista methods ausente ou inválida em configuration.json')
        declared_methods = []
    if declared_methods.count(method) != 1:
        errors.append(f'{method}: identificador ausente ou duplicado em configuration.json')
    params = config.get('parameters') or {}
    if not isinstance(params, dict):
        errors.append(f'{method}: objeto parameters inválido em configuration.json')
        params = {}
    if method not in params:
        errors.append(f'{method}: parâmetros ausentes em configuration.json')
    if method not in saved_metrics:
        errors.append(f'{method}: métricas ausentes em metrics.json')

    image_map = config.get('image_ids') or {}
    if not isinstance(image_map, dict):
        errors.append(f'{method}: objeto image_ids inválido em configuration.json')
        image_map = {}
    image_ids = image_map.get(method)
    if not isinstance(image_ids, list) or not all(isinstance(image_id, str) for image_id in image_ids):
        errors.append(f'{method}: lista de image_ids ausente em configuration.json')
        image_ids = []
    else:
        if len(image_ids) != len(set(image_ids)):
            errors.append(f'{method}: IDs duplicados em configuration.json')

    method_rows = [row for row in rows if row.get('method') == method]
    seen = set()
    items = []
    row_categories = {'positive': 0, 'negative': 0}
    for row in method_rows:
        image_id = row.get('id', '')
        if image_id in seen:
            errors.append(f'{method}: imagem duplicada em per_image.csv: {image_id}')
            continue
        seen.add(image_id)
        try:
            item = _parse_item(row, split_by_id)
            if split_by_id[item['id']]['new_partition'] != partition:
                raise ValueError(f'partição divergente para {item["id"]}')
            item['method'] = method
            items.append(item)
            row_categories[item['category']] += 1
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            errors.append(f'{method}: {exc}')

    if set(seen) != set(image_ids):
        missing_from_csv = sorted(set(image_ids) - seen)
        extra_in_csv = sorted(seen - set(image_ids))
        if missing_from_csv:
            errors.append(f'{method}: IDs configurados ausentes em per_image.csv: {missing_from_csv}')
        if extra_in_csv:
            errors.append(f'{method}: IDs de per_image.csv ausentes da configuração: {extra_in_csv}')

    category_map = config.get('category_counts') or {}
    if not isinstance(category_map, dict):
        errors.append(f'{method}: objeto category_counts inválido em configuration.json')
        category_map = {}
    configured_categories = category_map.get(method)
    if not isinstance(configured_categories, dict):
        errors.append(f'{method}: category_counts ausente em configuration.json')
    else:
        for category in ('positive', 'negative'):
            if row_categories[category] != configured_categories.get(category, 0):
                errors.append(f'{method}: contagem de {category} diverge da configuração')

    stored_summary = saved_metrics.get(method)
    if stored_summary is not None and items:
        computed_summary = summarize_evaluation(items)
        if not _same_structure(computed_summary, stored_summary):
            errors.append(f'{method}: metrics.json diverge das contagens de per_image.csv')
    elif stored_summary is None:
        errors.append(f'{method}: resumo ausente em metrics.json')
    if errors:
        return None, params.get(method), errors
    return items, params[method], []


def consolidate_runs(results_root, split_path, run_ids, method_ids=None, method_aliases=None,
                    source_method_filters=None, allow_consolidations=False, method_mapping=None):
    """Validate source artifacts and combine per-image counts without rerunning algorithms."""
    results_root = Path(results_root)
    target_methods = tuple(method_ids or B00_METHODS)
    method_aliases = method_aliases or {}
    source_method_filters = source_method_filters or {}
    global_errors = []
    source_runs = []
    partitions = set()
    for run_id in run_ids:
        folder = results_root / run_id
        config_path = folder / 'configuration.json'
        try:
            config = json.loads(config_path.read_text(encoding='utf-8'))
            is_consolidation = bool(config.get('consolidation'))
            if is_consolidation and not allow_consolidations:
                raise ValueError('uma consolidação não pode ser usada como execução de origem')
            partition = config.get('partition') or (config.get('consolidation') or {}).get('partition')
            if partition not in {'train', 'val'}:
                raise ValueError(f'partição ausente ou não permitida: {partition}')
            partitions.add(partition)
            source_runs.append({'run_id': run_id, 'folder': folder, 'config': config,
                                'partition': partition, 'is_consolidation': is_consolidation,
                                'valid_methods': {}})
        except Exception as exc:
            global_errors.append(f'{run_id}: configuration.json inválido: {type(exc).__name__}: {exc}')
            source_runs.append({'run_id': run_id, 'folder': folder, 'config': None,
                                'partition': None, 'valid_methods': {}})

    if len(partitions) != 1:
        global_errors.append(f'As execuções selecionadas não compartilham uma partição: {sorted(partitions)}')
        return {'can_consolidate': False, 'partition': None, 'source_runs': run_ids,
                'global_errors': global_errors, 'methods': {}, 'expected_category_counts': {},
                'expected_images': [], 'integrity': {}}
    partition = next(iter(partitions))
    try:
        with Path(split_path).open(encoding='utf-8-sig', newline='') as stream:
            split_rows = list(csv.DictReader(stream))
        split_by_id = {row['id']: row for row in split_rows}
        expected_rows = [row for row in split_rows if row.get('new_partition') == partition]
        if len(split_by_id) != len(split_rows):
            raise ValueError('IDs duplicados na divisão experimental persistida')
        if not expected_rows:
            raise ValueError(f'a divisão experimental não contém imagens em {partition}')
    except Exception as exc:
        return {'can_consolidate': False, 'partition': partition, 'source_runs': run_ids,
                'global_errors': global_errors + [f'Divisão experimental inválida: {exc}'],
                'methods': {}, 'expected_category_counts': {}, 'expected_images': [], 'integrity': {}}

    expected_ids = {row['id'] for row in expected_rows}
    expected_category_counts = {category: sum(row['category'] == category for row in expected_rows)
                                for category in ('positive', 'negative')}
    baseline_error = None
    if partition == 'train' and (len(expected_ids) != 5404 or expected_category_counts != {'positive': 2702, 'negative': 2702}):
        baseline_error = 'A divisão persistida não corresponde à baseline de treinamento esperada (5.404; 2.702 por categoria).'
        global_errors.append(baseline_error)

    for source in source_runs:
        config = source['config']
        if config is None:
            continue
        try:
            saved_metrics = _read_saved_metrics(source['folder'] / 'metrics.json')
            rows = _read_per_image(source['folder'] / 'per_image.csv')
        except Exception as exc:
            source['error'] = f'{type(exc).__name__}: {exc}'
            global_errors.append(f'{source["run_id"]}: artefatos individuais inválidos: {source["error"]}')
            continue
        declared_methods = config.get('methods') or []
        if not isinstance(declared_methods, list) or not all(isinstance(method, str) for method in declared_methods):
            global_errors.append(f'{source["run_id"]}: lista methods inválida em configuration.json')
            declared_methods = []
        known_methods = set(declared_methods)
        unknown = known_methods - set(METHODS)
        if unknown:
            global_errors.append(f'{source["run_id"]}: métodos desconhecidos: {sorted(unknown)}')
        metrics_extra = set(saved_metrics) - known_methods
        if metrics_extra:
            global_errors.append(f'{source["run_id"]}: métodos sem correspondência em configuration.json dentro de metrics.json: {sorted(metrics_extra)}')
        row_methods = {row.get('method') for row in rows}
        row_orphans = row_methods - known_methods
        if row_orphans:
            global_errors.append(f'{source["run_id"]}: métodos sem correspondência em configuration.json dentro de per_image.csv: {sorted(row_orphans)}')

        source_filter = source_method_filters.get(source['run_id'])
        raw_to_method = {}
        for raw_method in declared_methods:
            if source_filter is not None and raw_method not in source_filter:
                continue
            target_method = method_aliases.get(raw_method, raw_method)
            if target_method is None or target_method not in target_methods:
                continue
            if target_method in raw_to_method.values():
                global_errors.append(f'{source["run_id"]}: mais de um método de origem foi mapeado para {target_method}')
                continue
            raw_to_method[raw_method] = target_method

        metadata = config.get('consolidation') or {}
        raw_parameters = config.get('parameters')
        if raw_parameters is None: raw_parameters = metadata.get('parameters')
        raw_image_ids = config.get('image_ids') or {}
        raw_category_counts = config.get('category_counts') or {}
        normalized_config = {
            'methods': list(raw_to_method.values()),
            'parameters': {target: raw_parameters.get(raw) for raw, target in raw_to_method.items()}
                          if isinstance(raw_parameters, dict) else {},
            'image_ids': {target: raw_image_ids.get(raw) for raw, target in raw_to_method.items()}
                          if isinstance(raw_image_ids, dict) else {},
            'category_counts': {target: raw_category_counts.get(raw) for raw, target in raw_to_method.items()}
                               if isinstance(raw_category_counts, dict) else {},
        }
        normalized_metrics = {raw_to_method[raw]: saved_metrics[raw]
                              for raw in raw_to_method if raw in saved_metrics}
        normalized_rows = [{**row, 'method': raw_to_method[row['method']]}
                           for row in rows if row.get('method') in raw_to_method]
        for method in target_methods:
            if method not in raw_to_method.values():
                continue
            items, params, errors = _validate_method_in_run(
                method, normalized_config, normalized_metrics, normalized_rows,
                split_by_id, source['partition'])
            if errors:
                source.setdefault('method_errors', {})[method] = errors
                global_errors.extend(f'{source["run_id"]}: {error}' for error in errors)
            else:
                source['valid_methods'][method] = {'items': items, 'parameters': params}
        pixels_by_id = {}
        for method, data in source['valid_methods'].items():
            for item in data['items']:
                pixels_by_id.setdefault(item['id'], {}).setdefault(sum(item['counts'].values()), set()).add(method)
        for image_id, pixel_sizes in pixels_by_id.items():
            if len(pixel_sizes) > 1:
                methods_for_image=set().union(*pixel_sizes.values())
                message=f'contagem total de pixels divergente entre métodos para {image_id}: {sorted(pixel_sizes)}'
                for method in methods_for_image:
                    source['valid_methods'].pop(method, None)
                    source.setdefault('method_errors', {}).setdefault(method, []).append(message)
                    global_errors.append(f'{source["run_id"]}: {method}: {message}')

    method_results = {}
    method_integrity = {}
    for method in target_methods:
        available_sources = [source for source in source_runs if method in source['valid_methods']]
        parameter_variants = {}
        for source in available_sources:
            params = source['valid_methods'][method]['parameters']
            signature = json.dumps(params, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
            parameter_variants.setdefault(signature, {'parameters': params, 'runs': []})['runs'].append(source['run_id'])
        errors = []
        if baseline_error:
            errors.append(baseline_error)
        if len(parameter_variants) > 1:
            errors.append('parâmetros incompatíveis entre execuções: ' + json.dumps(
                {variant['runs']: variant['parameters'] for variant in parameter_variants.values()}, ensure_ascii=False))

        candidate_items = []
        id_sources = {}
        duplicate_ids = set()
        for source in available_sources:
            for item in source['valid_methods'][method]['items']:
                if item['id'] in id_sources:
                    duplicate_ids.add(item['id'])
                else:
                    id_sources[item['id']] = source['run_id']
                    candidate_items.append({**item, 'source_run': source['run_id']})
        if duplicate_ids:
            errors.append('imagens repetidas entre execuções: ' + ', '.join(sorted(duplicate_ids)))
        merged = candidate_items
        if errors:
            merged = []

        observed_ids = {item['id'] for item in candidate_items}
        missing_ids = sorted(expected_ids - observed_ids)
        extra_ids = sorted(observed_ids - expected_ids)
        category_counts = {category: sum(item['category'] == category for item in merged)
                           for category in ('positive', 'negative')}
        is_complete = bool(merged) and not errors and observed_ids == expected_ids and not extra_ids
        status = 'Completo' if is_complete else ('Incompatível' if errors else ('Parcial' if merged else 'Ausente'))
        summary = summarize_evaluation(merged) if merged else None
        method_results[method] = {'items': merged, 'summary': summary, 'status': status,
                                  'complete': is_complete,
                                  'parameters': next(iter(parameter_variants.values()))['parameters'] if len(parameter_variants) == 1 else None,
                                  'source_runs': sorted({item['source_run'] for item in merged}),
                                  'category_counts': category_counts,
                                  'missing_ids': missing_ids, 'extra_ids': extra_ids,
                                  'duplicate_ids': sorted(duplicate_ids), 'errors': errors}
        method_integrity[method] = {
            'status': status, 'expected_images': len(expected_ids),
            'observed_images': len(merged), 'expected_category_counts': expected_category_counts,
            'observed_category_counts': category_counts, 'missing_ids': missing_ids,
            'extra_ids': extra_ids, 'duplicate_ids': sorted(duplicate_ids),
            'source_errors': {source['run_id']: source.get('method_errors', {}).get(method, [])
                              for source in source_runs if source.get('method_errors', {}).get(method)},
            'compatibility_errors': errors,
        }

    return {'can_consolidate': True, 'partition': partition, 'source_runs': run_ids,
            'global_errors': global_errors, 'expected_images': sorted(expected_ids),
            'expected_category_counts': expected_category_counts, 'methods': method_results,
            'method_mapping': method_mapping or {},
            'integrity': {'checks': {
                'same_partition': True,
                'split_correspondence_checked': True,
                'training_baseline_5404_2702_each': baseline_error is None if partition == 'train' else None,
                'all_methods_complete': all(item['complete'] for item in method_results.values()),
                'no_duplicate_images': all(not item['duplicate_ids'] for item in method_results.values()),
            }, 'source_runs': [
                {'run_id': source['run_id'], 'partition': source['partition'],
                 'artifact_error': source.get('error'), 'method_errors': source.get('method_errors', {})}
                for source in source_runs], 'methods': method_integrity}}


def consolidate_e01_runs(results_root, split_path, new_run_ids,
                         baseline_run_id='B00-CONSOLIDATED'):
    """Combine the three B00 historical equivalents with persisted new E01 results."""
    run_ids = [baseline_run_id, *dict.fromkeys(new_run_ids)]
    aliases = {source: target for target, source in E01_EQUIVALENTS.items()}
    baseline_config_path = Path(results_root) / baseline_run_id / 'configuration.json'
    try:
        baseline_config = json.loads(baseline_config_path.read_text(encoding='utf-8'))
        baseline_params = baseline_config.get('parameters')
        if baseline_params is None:
            baseline_params = (baseline_config.get('consolidation') or {}).get('parameters')
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'Não foi possível ler a configuração histórica {baseline_run_id}: {exc}') from exc
    if not isinstance(baseline_params, dict):
        raise ValueError(f'A configuração histórica {baseline_run_id} não contém parâmetros válidos.')
    for source_method, target_method in aliases.items():
        if baseline_params.get(source_method) != DEFAULTS[target_method]:
            raise ValueError(
                f'Parâmetros históricos incompatíveis para {target_method} ← {source_method}; '
                'a equivalência E01 só é válida com os parâmetros padrão registrados.'
            )
    source_filters = {baseline_run_id: set(aliases)}
    source_filters.update({run_id: set(E01_NEW_METHODS) for run_id in new_run_ids})
    mapping = {
        target: {'source_run': baseline_run_id, 'source_method': source,
                 'equivalent_historical_result': True}
        for target, source in E01_EQUIVALENTS.items()
    }
    mapping.update({method: {'source_method': method, 'equivalent_historical_result': False}
                    for method in E01_NEW_METHODS})
    result = consolidate_runs(results_root, split_path, run_ids,
                              method_ids=E01_METHODS, method_aliases=aliases,
                              source_method_filters=source_filters,
                              allow_consolidations=True, method_mapping=mapping)
    if result['can_consolidate']:
        for method in E01_NEW_METHODS:
            if result['methods'][method]['source_runs']:
                result['method_mapping'][method]['source_runs'] = result['methods'][method]['source_runs']
    return result


def comparison_rows(result):
    rows = []
    for method, item in result['methods'].items():
        summary = item['summary']
        crack = (summary or {}).get('crack') or {}
        positive = ((summary or {}).get('positive') or {}).get('metrics') or {}
        negative = ((summary or {}).get('negative') or {}).get('metrics') or {}
        rows.append({'method': method, 'images': len(item['items']), 'status': item['status'],
                     'IoU_global': crack.get('IoU'), 'IoU_positive': positive.get('IoU'),
                     'F1_global': crack.get('F1'), 'Precision_global': crack.get('Precision'),
                     'Recall_global': crack.get('Recall'), 'FPR_negative': negative.get('FPR'),
                     'negative_empty_prediction_fraction': negative.get('empty_prediction_fraction')})
    return sorted(rows, key=lambda row: (row['IoU_global'] is None,
                                         -(row['IoU_global'] or 0), row['method']))


def save_consolidation(results_root, run_id, result, overwrite=False):
    """Persist a consolidation separately from its source runs."""
    if not run_id or Path(run_id).name != run_id or run_id in {'.', '..'}:
        raise ValueError('Identificador inválido para a consolidação')
    if run_id in result.get('source_runs', []):
        raise FileExistsError('O identificador selecionado pertence a uma execução de origem e será preservado.')
    folder = Path(results_root) / run_id
    if folder.exists():
        config_path = folder / 'configuration.json'
        try:
            existing_config = json.loads(config_path.read_text(encoding='utf-8'))
        except Exception as exc:
            raise FileExistsError(f'O diretório existente não é uma consolidação identificável: {folder}') from exc
        if not existing_config.get('consolidation'):
            raise FileExistsError(f'O diretório pertence a uma execução original e será preservado: {folder}')
        if not overwrite:
            raise FileExistsError(f'A consolidação já existe; confirme explicitamente a sobrescrita: {folder}')
    folder.mkdir(parents=True, exist_ok=True)
    methods = result['methods']
    config = {'run_id': run_id, 'created_at': datetime.now(timezone.utc).isoformat(),
              'consolidation': {'source_runs': result['source_runs'], 'partition': result['partition'],
                                'parameters': {method: item['parameters'] for method, item in methods.items()
                                               if item['parameters'] is not None},
                                'expected_category_counts': result['expected_category_counts'],
                                'method_status': {method: item['status'] for method, item in methods.items()},
                                'method_mapping': result.get('method_mapping', {}),
                                'note': 'Resultados agregados de artefatos existentes; nenhum algoritmo foi executado.'},
              'methods': list(methods)}
    summaries = {method: item['summary'] for method, item in methods.items()}
    config['category_counts'] = {method: item['category_counts'] for method, item in methods.items()}
    config['image_ids'] = {method: [row['id'] for row in item['items']]
                           for method, item in methods.items()}
    (folder / 'configuration.json').write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')
    (folder / 'metrics.json').write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding='utf-8')
    per_fields = ('source_run', *PER_IMAGE_FIELDS)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=per_fields)
    writer.writeheader()
    for method, item in methods.items():
        for row in item['items']:
            row_metrics={key:row['metrics'].get(key) for key in ('IoU','Precision','Recall','F1','FPR')}
            writer.writerow({'source_run': row['source_run'], 'method': method, 'id': row['id'],
                             'category': row['category'], **row['counts'], **row_metrics,
                             'predicted_crack_fraction': row['predicted_crack_fraction'],
                             'processing_seconds': row['processing_seconds']})
    with (folder / 'per_image.csv').open('w', encoding='utf-8', newline='') as output:
        output.write(stream.getvalue())
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=COMPARISON_FIELDS)
    writer.writeheader()
    writer.writerows(comparison_rows(result))
    with (folder / 'comparison.csv').open('w', encoding='utf-8', newline='') as output:
        output.write(stream.getvalue())
    (folder / 'integrity.json').write_text(
        json.dumps({'global_errors': result['global_errors'], **result['integrity']},
                   indent=2, ensure_ascii=False), encoding='utf-8')
    return folder
