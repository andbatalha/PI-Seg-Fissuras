"""Binary pixel-level metrics and aggregation for crack masks."""
import numpy as np

ISOLATED_METHODS = frozenset({'E06.1', 'E06.2', 'E04.2', 'E06.4', 'E05.2', 'E07.1', 'E07.2', 'E08.1', 'E08.2', 'E10.1', 'E10.2', 'E10.3', 'E11', 'E12', 'E13'})
RECOVERY_FIELDS = ('seed_pixels', 'candidate_pixels', 'recovered_pixels', 'additional_tp',
                   'additional_fp', 'recovery_precision', 'propagation_steps', 'propagation_end')


def recovery_metrics(stages, truth):
    recovered = stages['recovered_mask'] != 0
    pixels = int(recovered.sum())
    tp = int(np.count_nonzero(recovered & (truth != 0)))
    values = stages['diagnostic_values']
    return dict(zip(RECOVERY_FIELDS, (int(stages['strong_mask'].sum()), int(stages['weak_mask'].sum()),
        pixels, tp, pixels - tp, tp / pixels if pixels else None,
        values['propagation_steps'], values['propagation_end'])))


def summarize_recovery(rows):
    totals = {key: sum(row[key] for row in rows) for key in RECOVERY_FIELDS[:5]}
    pixels = totals['recovered_pixels']
    steps = [row['propagation_steps'] for row in rows if row['propagation_steps'] is not None]
    return {**totals, 'recovery_precision': totals['additional_tp'] / pixels if pixels else None,
            'images_without_seeds': sum(row['seed_pixels'] == 0 for row in rows),
            'images_with_recovery': sum(row['recovered_pixels'] > 0 for row in rows),
            'propagation_steps_total': sum(steps) if steps else None,
            'images_with_known_steps': len(steps),
            'termination_counts': {reason: sum(row['propagation_end'] == reason for row in rows)
                                   for reason in ('convergence', 'limit')}}
ISOLATED_FIELDS = ('predicted_components', 'false_components', 'false_component_pixels',
                   'false_component_fp_fraction', 'has_false_components')


def false_component_map(prediction, truth):
    import cv2
    count, labels = cv2.connectedComponents(prediction.astype(np.uint8), connectivity=8)
    false = np.ones(count, dtype=bool)
    false[0] = False
    false[labels[truth != 0]] = False
    return labels, false


def isolated_false_detections(prediction, truth, fp):
    labels, false = false_component_map(prediction, truth)
    pixels = int(np.count_nonzero(false[labels]))
    components = int(false.sum())
    return dict(zip(ISOLATED_FIELDS, (len(false)-1, components, pixels,
                                      pixels/fp if fp else None, bool(components))))


def summarize_isolated(rows):
    if not rows or any('false_components' not in row for row in rows):
        return None
    def aggregate(items):
        if not items:
            return None
        pixels = sum(row['false_component_pixels'] for row in items)
        fp = sum(row['counts']['FP'] for row in items)
        return {'false_components': sum(row['false_components'] for row in items),
                'false_component_pixels': pixels, 'false_component_fp_fraction': pixels/fp if fp else None,
                'images_with_false_components_percent': 100*sum(row['has_false_components'] for row in items)/len(items)}
    return {'global': aggregate(rows), **{
        category: aggregate([row for row in rows if row['category'] == category])
        for category in ('positive', 'negative')}}


def _binary(mask, name):
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f'{name} deve ser uma máscara HxW')
    values = set(map(int, np.unique(array)))
    if not values <= {0, 1}:
        raise ValueError(f'{name} deve conter somente 0 e 1; encontrados {sorted(values)}')
    return array.astype(bool)


def calculate_evaluation_counts(label, predicted_mask):
    real = _binary(label, 'Ground truth')
    pred = _binary(predicted_mask, 'Predição')
    if real.shape != pred.shape:
        raise ValueError(f'Dimensões incompatíveis: {real.shape} e {pred.shape}')
    return {'TP': int(np.count_nonzero(real & pred)), 'TN': int(np.count_nonzero(~real & ~pred)),
            'FP': int(np.count_nonzero(~real & pred)), 'FN': int(np.count_nonzero(real & ~pred))}


def calculate_metrics(counts):
    tp, tn, fp, fn = (counts[key] for key in ('TP','TN','FP','FN'))
    ratio = lambda numerator, denominator: numerator/denominator if denominator else None
    precision, recall = ratio(tp,tp+fp), ratio(tp,tp+fn)
    return {'Precision': precision, 'Recall': recall, 'IoU': ratio(tp,tp+fp+fn),
            'F1': ratio(2*tp,2*tp+fp+fn), 'Accuracy': ratio(tp+tn,tp+tn+fp+fn),
            'Specificity': ratio(tn,tn+fp), 'FPR': ratio(fp,fp+tn)}


def _sum_counts(items):
    return {key: sum(item[key] for item in items) for key in ('TP','TN','FP','FN')}


def summarize_evaluation(per_image):
    if not per_image:
        raise ValueError('Nenhuma imagem foi avaliada')
    global_metrics = calculate_metrics(_sum_counts([item['counts'] for item in per_image]))
    result = {'global': global_metrics, 'counts': _sum_counts([item['counts'] for item in per_image])}
    for category in ('positive','negative'):
        selected = [item for item in per_image if item['category']==category]
        if not selected:
            result[category] = {'images':0, 'metrics':None}
            continue
        counts = _sum_counts([item['counts'] for item in selected])
        metrics = calculate_metrics(counts)
        metrics['false_positive_pixels'] = counts['FP']
        metrics['false_positive_fraction'] = counts['FP']/(counts['TN']+counts['FP']) if counts['TN']+counts['FP'] else None
        metrics['mean_false_positive_fraction_per_image'] = float(np.mean([
            i['counts']['FP']/(i['counts']['TN']+i['counts']['FP'])
            for i in selected if i['counts']['TN']+i['counts']['FP']])) if category=='negative' else None
        metrics['empty_prediction_images'] = sum(i['counts']['TP']+i['counts']['FP']==0 for i in selected)
        metrics['empty_prediction_fraction'] = metrics['empty_prediction_images']/len(selected)
        metrics['mean_image_iou'] = float(np.mean([i['metrics']['IoU'] for i in selected if i['metrics']['IoU'] is not None])) if any(i['metrics']['IoU'] is not None for i in selected) else None
        metrics['median_image_iou'] = float(np.median([i['metrics']['IoU'] for i in selected if i['metrics']['IoU'] is not None])) if any(i['metrics']['IoU'] is not None for i in selected) else None
        result[category] = {'images':len(selected),'counts':counts,'metrics':metrics}
    # One-vs-rest class metrics: Crack is foreground; Background swaps positive and negative counts.
    result['crack'] = global_metrics
    result['background'] = calculate_metrics({'TP':result['counts']['TN'],'TN':result['counts']['TP'],
                                               'FP':result['counts']['FN'],'FN':result['counts']['FP']})
    if all('used_connections' in row for row in per_image):
        from .skeleton_connections import summarize_connections
        result['connections'] = summarize_connections(per_image)
    if all('directional_diagnostics' in row for row in per_image):
        from .directional_segmentation import summarize_directional
        result['directional'] = summarize_directional(per_image)
    if all(row.get('resegmentation_evaluation') for row in per_image):
        from .adaptive_resegmentation import summarize_resegmentation
        result['resegmentation'] = summarize_resegmentation(per_image)
    if all(row.get('aggressive_evaluation') for row in per_image):
        from .aggressive_segmentation import summarize_aggressive
        result['aggressive'] = summarize_aggressive(per_image)
    if all(row.get('local_evaluation') for row in per_image):
        from .local_contrast_recovery import summarize_local
        result['local_contrast'] = summarize_local(per_image)
    if all('branch_diagnostics' in row for row in per_image):
        from .branch_refinement import summarize_branches
        result['branches'] = summarize_branches(per_image)
    if all(row.get('growth_evaluation') for row in per_image):
        from .growth_control import summarize_growth
        result['fusion'] = summarize_growth(per_image)
    elif all('guided_candidates' in row for row in per_image):
        from .candidate_recovery import summarize_recovery as summarize_candidates
        result['fusion'] = summarize_candidates(per_image)
    elif all('fusion_diagnostics' in row for row in per_image):
        from .consensus_fusion import summarize_fusion
        result['fusion'] = summarize_fusion(per_image)
    isolated = summarize_isolated(per_image)
    if all('skeleton_pixels' in row for row in per_image):
        from .structural_filter import summarize_structural
        result['structural'] = summarize_structural(per_image)
    if all('refinement_diagnostics' in row for row in per_image):
        from .adaptive_refinement import summarize_refinement
        result['refinement'] = summarize_refinement(per_image)
    if all(all(field in row for field in RECOVERY_FIELDS) for row in per_image):
        result['recovery'] = summarize_recovery(per_image)
    if isolated is not None:
        result['isolated_false_detections'] = isolated
    return result
