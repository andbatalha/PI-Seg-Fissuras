"""Streamlit inspector for previously saved classical-segmentation results."""
import csv
import importlib
import inspect
import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from skimage.measure import regionprops

from src.dataset.loader import load_sample
from src.evaluation import calculate_evaluation_counts, calculate_metrics
from src.evaluation import false_component_map, recovery_metrics
from src import preprocessing as preprocessing_module
from src import segmentation as segmentation_module
from src.segmentation import DEFAULTS, METHODS, segment
from src.visualize_sample import error_map
from src.experiment_catalog import (FAVORITES, catalog, load_favorites,
                                    save_favorites, read_image_row)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/cracks4k/experiments'
DATASET = ROOT / 'data/Cracks-4K'
SPLIT = ROOT / 'data/splits/cracks4k_split.csv'
COUNT_COLUMNS = ('TP', 'TN', 'FP', 'FN')
METRIC_COLUMNS = ('IoU', 'Precision', 'Recall', 'F1', 'FPR')


def _ensure_segmentation_api():
    """Refresh stale Streamlit imports when the E03.1 API was added at runtime."""
    global DEFAULTS, METHODS, segment, preprocessing_module, segmentation_module
    signature = inspect.signature(preprocessing_module.filter_components)
    if 'geometric_mode' not in signature.parameters:
        preprocessing_module = importlib.reload(preprocessing_module)
        segmentation_module = importlib.reload(segmentation_module)
        DEFAULTS = segmentation_module.DEFAULTS
        METHODS = segmentation_module.METHODS
        segment = segmentation_module.segment
        if '_inspect_one' in globals():
            _inspect_one.clear()
    # Ensure the segmenter and inspector resolve the same module object even if
    # the application was launched through an alternate import path.
    if segmentation_module.prep is not preprocessing_module:
        segmentation_module.prep = preprocessing_module

st.set_page_config(page_title='Inspetor de segmentação Cracks-4K', layout='wide')


def _execution_partition(config):
    return config.get('partition') or (config.get('consolidation') or {}).get('partition')


def _find_executions():
    executions = []
    if not RESULTS.is_dir():
        return executions
    for folder in sorted(path for path in RESULTS.iterdir() if path.is_dir()):
        config_path = folder / 'configuration.json'
        if not config_path.is_file():
            continue
        try:
            config = json.loads(config_path.read_text(encoding='utf-8'))
            partition = _execution_partition(config)
            if partition not in {'train', 'val'}:
                continue
            missing = [name for name in ('metrics.json', 'per_image.csv')
                       if not (folder / name).is_file()]
            executions.append({'run_id': folder.name, 'folder': folder,
                               'config': config, 'partition': partition,
                               'missing': missing})
        except (OSError, json.JSONDecodeError):
            continue
    return executions


@st.cache_data(max_entries=5, show_spinner='Carregando resultados salvos…')
def _load_execution(folder_text, config_mtime, metrics_mtime, csv_mtime):
    folder = Path(folder_text)
    config = json.loads((folder / 'configuration.json').read_text(encoding='utf-8'))
    metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    frame = pd.read_csv(folder / 'per_image.csv')
    for column in (*COUNT_COLUMNS, *METRIC_COLUMNS, 'processing_seconds',
                   'predicted_crack_fraction'):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors='coerce')
    total = frame[list(COUNT_COLUMNS)].sum(axis=1)
    frame['real_crack_fraction'] = np.where(total > 0, (frame['TP'] + frame['FN']) / total, np.nan)
    frame['predicted_crack_fraction_recalculated'] = np.where(
        total > 0, (frame['TP'] + frame['FP']) / total, np.nan)
    frame['prediction_empty'] = (frame['TP'] + frame['FP']) == 0
    return config, metrics, frame


@st.cache_data(max_entries=1, show_spinner=False)
def _load_split_map(split_path, split_mtime):
    with Path(split_path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    return {row['id']: row for row in rows if row.get('new_partition') in {'train', 'val'}}


def _historical_parameters(config, method):
    params_by_method = config.get('parameters')
    if params_by_method is None:
        params_by_method = (config.get('consolidation') or {}).get('parameters')
    if not isinstance(params_by_method, dict) or method not in params_by_method:
        return None, 'A configuração da execução não contém parâmetros para este método.'
    params = params_by_method[method]
    if not isinstance(params, dict):
        return None, 'Os parâmetros históricos estão em formato inválido.'
    original_method = (config.get('method_mapping') or {}).get(method, method)
    missing = set(DEFAULTS[original_method]) - set(params)
    if missing:
        return None, ('Parâmetros históricos incompletos; faltam: ' + ', '.join(sorted(missing)) +
                      '. A inspeção foi bloqueada para não usar defaults atuais.')
    return params, None


@st.cache_data(max_entries=2, show_spinner='Carregando e segmentando uma imagem…')
def _inspect_one(image_id, method, params_json, split_path, split_mtime):
    _ensure_segmentation_api()
    split_map = _load_split_map(split_path, split_mtime)
    record = split_map.get(image_id)
    if record is None:
        raise ValueError(f'{image_id} não pertence às partições de treinamento/validação.')
    image_path = DATASET / record['image_path']
    mask_path = DATASET / record['mask_path'] if record.get('mask_path') else None
    image, truth = load_sample(image_path, mask_path, record['category'])
    params = json.loads(params_json)
    prediction, stages, used_params = segment(image, method, params, return_intermediates=True)
    counts = calculate_evaluation_counts(truth, prediction)
    return {'image': image, 'truth': truth, 'prediction': prediction,
            'stages': stages, 'parameters': used_params, 'counts': counts,
            'metrics': calculate_metrics(counts), 'record': record}


@st.cache_data(max_entries=2, show_spinner=False)
def _component_table(prediction, truth):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(prediction, dtype=np.uint8), connectivity=8)
    props_by_label = {region.label: region for region in regionprops(labels)}
    rows = []
    for component_id in range(1, count):
        x, y, width, height, area = map(int, stats[component_id])
        component = labels == component_id
        true_positive = int(np.count_nonzero(component & (truth == 1)))
        false_positive = int(area - true_positive)
        prop = props_by_label[component_id]
        major = float(prop.major_axis_length)
        minor = float(prop.minor_axis_length)
        rows.append({'ID': component_id, 'Área (px)': area,
                     'Área relativa': area / prediction.size,
                     'Bounding box': f'({x}, {y}, {x + width}, {y + height})',
                     'Largura': width, 'Altura': height,
                     'Eixo maior': major, 'Eixo menor': minor,
                     'Razão dos eixos': major / minor if minor > 0 else None,
                     'Excentricidade': float(prop.eccentricity),
                     'TP (px)': true_positive, 'FP (px)': false_positive,
                     'Sobreposição GT': true_positive > 0,
                     'Correspondência GT': true_positive / area if area else None,
                     '_bbox': (x, y, x + width, y + height)})
    return labels, rows


def _finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _format(value, digits=4):
    return f'{float(value):.{digits}f}' if _finite(value) else 'indisponível'


def _contour_overlay(image, truth, prediction, mode, opacity):
    result=np.asarray(image,dtype=np.uint8).copy()
    colors={'Ground truth':(0,255,255),'Predição':(255,0,255)}
    masks=[]
    if mode in ('Ground truth','Ambos'): masks.append(('Ground truth',truth))
    if mode in ('Predição','Ambos'): masks.append(('Predição',prediction))
    layer=result.copy()
    for label,mask in masks:
        contours,_=cv2.findContours(np.asarray(mask,dtype=np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(layer,contours,-1,colors[label],1)
    return cv2.addWeighted(layer,float(opacity),result,1-float(opacity),0),colors


def _same_number(stored, calculated):
    if not _finite(stored) or not _finite(calculated):
        return not _finite(stored) and not _finite(calculated)
    return math.isclose(float(stored), float(calculated), rel_tol=1e-8, abs_tol=1e-10)


def _step_image(image_ids, step):
    current = st.session_state.get('inspector_image_id', image_ids[0])
    index = image_ids.index(current) if current in image_ids else 0
    st.session_state['inspector_image_id'] = image_ids[(index + step) % len(image_ids)]


def _random_image(image_ids):
    st.session_state['inspector_image_id'] = str(np.random.default_rng().choice(image_ids))


def _diagnostic_stages(stages):
    if 'differential_stages' in stages:
        return stages['differential_stages']
    source = stages.get('diagnostic_stages') or {}
    found = []
    if source.get('grayscale') is not None:
        found.append(('grayscale', 'Grayscale', source['grayscale']))
    processed = stages.get('preprocessed')
    represented = any(processed is value for key, value in source.items()
                      if key in {'gaussian', 'clahe'})
    if processed is not None and not represented:
        found.append(('preprocessed', 'Imagem pré-processada', processed))
    for key, title in (('gaussian', 'Gaussian'), ('clahe', 'CLAHE'),
                       ('otsu_mask', 'Máscara de Otsu'),
                       ('contrast_mask', 'Máscara de contraste'),
                       ('combined_mask', 'Combinação antes da filtragem')):
        if source.get(key) is not None:
            found.append((key, title, source[key]))
    before_filter = stages.get('pre_postprocessing_mask')
    if before_filter is not None and source.get('combined_mask') is None:
        found.append(('pre_postprocessing_mask', 'Máscara antes do pós-processamento', before_filter))
    if source.get('final_mask') is not None:
        found.append(('final_mask', 'Máscara final', source['final_mask']))
    return found


def _show_histograms(stages):
    gray = stages.get('grayscale')
    processed = stages.get('preprocessed')
    if gray is None or processed is None:
        st.info('O método não disponibilizou imagens adequadas para histogramas.')
        return
    threshold = (stages.get('diagnostic_values') or {}).get('otsu_threshold', stages.get('otsu_threshold'))
    contrast_threshold=(stages.get('diagnostic_values') or {}).get('contrast_threshold')
    diagnostic=(stages.get('diagnostic_stages') or {})
    gaussian=diagnostic.get('gaussian')
    include_gaussian=(contrast_threshold is not None and gaussian is not None and
                      not np.shares_memory(np.asarray(gaussian), np.asarray(processed)))
    panel_data=[('Intensidade em grayscale', gray), ('Intensidade pré-processada', processed)]
    if include_gaussian: panel_data.append(('Intensidade Gaussian', gaussian))
    figure, axes = plt.subplots(1, len(panel_data), figsize=(5 * len(panel_data), 3.5))
    axes=np.atleast_1d(axes)
    for axis, (title, values) in zip(axes, panel_data):
        axis.hist(np.asarray(values).ravel(), bins=64,
                  range=(0, 256) if np.asarray(values).dtype == np.uint8 else None,
                  color='#496a81' if 'grayscale' in title else '#628d70')
        axis.set_title(title)
        axis.set_xlabel('Intensidade')
        axis.set_ylabel('Pixels')
    if _finite(threshold):
        axes[1].axvline(float(threshold), color='#bd3d3a', linestyle='--', label=f'Otsu = {threshold:.2f}')
        axes[1].legend()
    if _finite(contrast_threshold):
        contrast_axis=axes[2] if include_gaussian else axes[1]
        contrast_axis.axvline(float(contrast_threshold), color='#8055a3', linestyle=':',
                              label=f'Contraste = {contrast_threshold:.2f}')
        contrast_axis.legend()
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


def _comparison_table(metrics_by_method, sort_by):
    rows = []
    for method, summary in metrics_by_method.items():
        if not isinstance(summary, dict):
            continue
        crack = summary.get('crack') or summary.get('global') or {}
        positive = (summary.get('positive') or {}).get('metrics') or {}
        negative = (summary.get('negative') or {}).get('metrics') or {}
        rows.append({'Método': method, 'IoU global': crack.get('IoU'),
                     'IoU positivas': positive.get('IoU'), 'F1': crack.get('F1'),
                     'Precision': crack.get('Precision'), 'Recall': crack.get('Recall'),
                     'FPR negativas': negative.get('FPR'),
                     'Negativas vazias': negative.get('empty_prediction_fraction')})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(sort_by, ascending=False, na_position='last')
    return frame


def _overview(image_id, method, stored_row, inspected):
    image, truth = inspected['image'], inspected['truth']
    prediction, counts, metrics = inspected['prediction'], inspected['counts'], inspected['metrics']
    params, stages = inspected['parameters'], inspected['stages']
    st.subheader(f'{image_id} · {method} — {METHODS.get(method, method)}')
    st.caption('Parâmetros carregados da configuração histórica da execução selecionada.')
    st.json(params, expanded=False)

    stored_count_values = {key: stored_row.get(key) for key in COUNT_COLUMNS}
    if not all(_finite(value) for value in stored_count_values.values()):
        st.error(f'As contagens armazenadas estão ausentes ou inválidas: {stored_count_values}.')
    else:
        saved_counts = {key: int(value) for key, value in stored_count_values.items()}
        if saved_counts != counts:
            st.error(f'As contagens recalculadas diferem do registro histórico. '
                     f'Armazenadas: {saved_counts}; recalculadas: {counts}.')
    saved_metrics = {key: stored_row.get(key) for key in METRIC_COLUMNS}
    if any(not _same_number(saved_metrics[key], metrics[key]) for key in METRIC_COLUMNS):
        st.warning('Uma ou mais métricas recalculadas diferem das métricas individuais armazenadas.')

    columns = st.columns(5)
    for column, key in zip(columns, ('IoU', 'F1', 'Precision', 'Recall', 'FPR')):
        column.metric(f'{key} recalculado', _format(metrics.get(key)))
    values = st.columns(4)
    for column, key in zip(values, COUNT_COLUMNS):
        column.metric(key, f'{counts[key]:,}')
    st.caption(f'Ocupação real de fissura: {_format(float(truth.mean()) * 100, 3)}% · '
               f'Ocupação predita: {_format(float(prediction.mean()) * 100, 3)}%')

    contour_mode=st.selectbox('Contornos sobre RGB',['Nenhum','Ground truth','Predição','Ambos'],key='contour_mode')
    contour_alpha=st.slider('Opacidade dos contornos',0.0,1.0,0.9,0.05,key='contour_opacity')
    if contour_mode!='Nenhum':
        contour,colors=_contour_overlay(image,truth,prediction,contour_mode,contour_alpha)
        st.image(contour,caption='Ground truth: ciano · Predição: magenta',use_container_width=True)

    alpha = st.slider('Opacidade da sobreposição de erros', 0.0, 1.0, 0.55, 0.05,
                      key='overlay_opacity')
    mapped = error_map(truth, prediction)
    changed = (truth != prediction)
    overlay = image.astype(np.float32).copy()
    overlay[changed] = ((1 - alpha) * overlay[changed] + alpha * mapped[changed]).clip(0, 255)
    first, second = st.columns(2)
    first.image(image, caption='Imagem RGB original', use_container_width=True)
    second.image(truth * 255, caption='Ground truth', clamp=True, use_container_width=True)
    third, fourth = st.columns(2)
    third.image(prediction * 255, caption='Máscara predita', clamp=True, use_container_width=True)
    fourth.image(mapped, caption='Mapa de erros: TP verde, FP vermelho, FN azul, TN preto',
                 use_container_width=True)
    st.image(overlay.astype(np.uint8), caption='Erros sobrepostos à imagem original',
             use_container_width=True)
    st.caption(f'Métricas históricas: ' + ' · '.join(
        f'{key} {_format(saved_metrics[key])}' for key in METRIC_COLUMNS))


def _show_differential_stage(container, key, title, pixels):
    if key.startswith('e13_'):
        options = {
            'e13_contrast': ('coolwarm',-255,255,'Intensidade',None),
            'e13_directional': ('viridis',0,255,'Contraste ponderado',None),
            'e13_threshold': ('gray',-255 if pixels.min() < 0 else 0,255,'Intensidade',None),
            'e13_angle': ('twilight',0,180,'Graus',[0,22.5,45,67.5,90,112.5,135,157.5]),
            'e13_width': ('viridis',2,16,'Largura nominal em pixels',[3,7,15]),
            'e13_votes': ('viridis',-.5,3.5,'Votos',[0,1,2,3]),
            'e13_sato': ('viridis',0,None,'Resposta Sato (escala visual desta imagem)',None),
            'e13_frangi': ('viridis',0,None,'Resposta Frangi (escala visual desta imagem)',None),
        }
        cmap, lo, hi, label, ticks = options[key]
        fig, ax = plt.subplots()
        view = ax.imshow(np.ma.masked_invalid(pixels),cmap=cmap,vmin=lo,vmax=hi)
        fig.colorbar(view,ax=ax,label=label,ticks=ticks)
        ax.set_title(title)
        ax.axis('off')
        container.pyplot(fig)
        plt.close(fig)
        return
    if key.startswith('e12_'):
        signed = key == 'e12_contrast'
        fig, ax = plt.subplots()
        view = ax.imshow(pixels, cmap='coolwarm' if signed else 'gray', vmin=-255 if signed else 0, vmax=255)
        fig.colorbar(view, ax=ax, label='Intensidade na escala original')
        ax.set_title(title)
        ax.axis('off')
        container.pyplot(fig)
        plt.close(fig)
        return
    if key == 'distance':
        finite = np.isfinite(pixels)
        if not finite.any():
            container.info('Distância indisponível: máscara vazia, controle ou sementes insuficientes.')
            return
        fig, ax = plt.subplots()
        view = ax.imshow(np.ma.masked_invalid(pixels), cmap='viridis')
        fig.colorbar(view, ax=ax, label='Distância euclidiana')
        ax.set_title(title)
        container.pyplot(fig)
        plt.close(fig)
        return
    if key in {'difference', 'median_signed', 'shifted', 'positive_difference'}:
        fig, ax = plt.subplots()
        if key in {'difference', 'median_signed'}:
            limit = max(1, int(np.abs(pixels).max()))
            view = ax.imshow(pixels, cmap='coolwarm', vmin=-limit, vmax=limit)
            polarity = ('Negativo: mais claro | 0: fundo | positivo: mais escuro' if key == 'median_signed'
                        else 'Negativo: mais escuro | 0: fundo | positivo: mais claro')
            fig.colorbar(view, ax=ax, label=polarity)
        else:
            view = ax.imshow(pixels, cmap='gray', vmin=0,
                             vmax=255 if key == 'positive_difference' else max(1, int(pixels.max())))
            fig.colorbar(view, ax=ax, label='Intensidade diferencial')
        ax.set_title(title)
        ax.axis('off')
        container.pyplot(fig)
        plt.close(fig)
    else:
        display = pixels * 255 if key.endswith('_mask') or key == 'closing' else pixels
        container.image(display, caption=title, clamp=True, use_container_width=True)


def _structural_diagnostics(inspected):
    from src.structural_filter import component_rows, structural_metrics
    stages = inspected['stages']
    labels = stages['structural_labels']
    accepted = stages['structural_accepted']
    overlay = np.zeros((*labels.shape, 3), np.uint8)
    overlay[(labels != 0) & accepted[labels]] = (0, 255, 0)
    overlay[(labels != 0) & ~accepted[labels]] = (255, 0, 0)
    st.image(overlay, caption='Verde: componentes candidatos aceitos | Vermelho: rejeitados')
    st.json(structural_metrics(stages, inspected['truth'], inspected['prediction']))
    rows = component_rows(stages, inspected['truth'])
    if not rows:
        st.info('Não há componentes após o filtro preliminar.')
        return
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    ident = st.selectbox('Componente candidato para inspeção', [row['ID'] for row in rows], key='structural_component')
    selected = labels == ident
    detail = inspected['image'].copy()
    detail[~selected] = detail[~selected] // 4
    st.image(detail, caption=f'Componente {ident} na imagem original', use_container_width=True)


def _connection_diagnostics(inspected):
    from src.skeleton_connections import connection_metrics, digital_line
    stages = inspected['stages']
    st.json(connection_metrics(stages, inspected['truth'], inspected['prediction']))
    if 'connection_pairs' not in stages:
        return
    skeleton = stages['connection_skeleton']
    overlay = np.zeros((*skeleton.shape, 3), dtype=np.uint8)
    overlay[skeleton] = 255
    pairs = stages['connection_pairs']
    show_rejected = st.checkbox('Mostrar conexões rejeitadas', value=True, key='connection_rejected')
    if show_rejected:
        for pair in pairs:
            if pair['status'] == 'rejected':
                overlay[tuple(digital_line(pair['a'], pair['b']).T)] = (255, 0, 0)
    overlay[stages['connection_paths']] = (0, 255, 0)
    for point in stages['connection_endpoints']:
        overlay[point] = (255, 255, 0)
    st.image(overlay, caption='Branco: esqueleto | Amarelo: extremidades | Verde: caminhos utilizados | Vermelho: rejeitadas')
    vectors = stages['connection_directions']
    if vectors:
        direction_map = overlay.copy()
        for point, vector in vectors.items():
            target = np.clip(np.rint(np.asarray(point) + 8*vector).astype(int), 0, np.asarray(skeleton.shape)-1)
            direction_map[tuple(digital_line(point, target).T)] = (0, 255, 255)
        st.image(direction_map, caption='Ciano: direções locais para fora dos segmentos')
    groups = stages['connection_groups']
    colors = (groups[..., None].astype(np.int64) * np.array([53, 97, 151])) % 251
    st.image(colors.astype(np.uint8), caption='Grupos estruturais dos componentes originais')
    added = (inspected['prediction'] != 0) & (stages['connection_baseline'] == 0)
    truth = inspected['truth'] != 0
    changes = np.zeros_like(overlay)
    changes[added & truth] = (0, 255, 0)
    changes[added & ~truth] = (255, 0, 0)
    st.image(changes, caption='Verde: TP adicionados | Vermelho: FP adicionados')
    if pairs:
        st.dataframe(pd.DataFrame([{key: value for key, value in pair.items() if key != 'path'}
                                   for pair in pairs]), use_container_width=True)
        index = st.selectbox('Par para inspeção', range(len(pairs)),
                             format_func=lambda i: f"{i+1} · {pairs[i]['a']} → {pairs[i]['b']}",
                             key='connection_pair')
        pair = pairs[index]
        detail = inspected['image'].copy()
        trace = pair.get('path')
        if trace is None:
            trace = digital_line(pair['a'], pair['b'])
        detail[tuple(trace.T)] = (0, 255, 0) if pair['status'] == 'used' else (255, 128, 0)
        st.image(detail, caption='Traçado do par selecionado sobre RGB')


def _fusion_diagnostics(inspected):
    from src.consensus_fusion import component_table, fusion_metrics
    stages = inspected['stages']
    main = stages['fusion_masks']['M']
    final = inspected['prediction'] != 0
    truth = inspected['truth'] != 0
    added, removed = final & ~main, main & ~final
    overlay = np.zeros((*main.shape, 3), np.uint8)
    overlay[main & final] = (255, 255, 255)
    overlay[added & truth] = (0, 255, 0)
    overlay[added & ~truth] = (255, 165, 0)
    overlay[removed & truth] = (255, 0, 0)
    overlay[removed & ~truth] = (0, 100, 255)
    st.image(overlay, caption='Branco: mantidos | Verde: TP adicionados | Laranja: FP adicionados | Vermelho: TP removidos | Azul: FP removidos')
    if 'growth' in stages:
        from src.growth_control import growth_metrics
        st.json(growth_metrics(stages, inspected['truth'], inspected['prediction']))
        growth = stages['growth']
        if growth is not None:
            middle = stages['fusion_intermediate']
            recovered = growth['q'] & middle
            rejected = growth['q'] & ~middle
            view = np.zeros_like(overlay)
            view[growth['m5'] & middle] = (255, 255, 255)
            view[recovered & truth] = (0, 255, 0)
            view[recovered & ~truth] = (255, 165, 0)
            view[rejected & truth] = (0, 100, 255)
            view[rejected & ~truth] = (255, 0, 0)
            st.image(view, caption='Antes da seleção estrutural. Branco: M5 | Verde: TP recuperado | Laranja: FP recuperado | Azul: TP rejeitado | Vermelho: FP rejeitado')
            losses = np.zeros_like(overlay)
            permissive = growth['m15']
            losses[truth & ~permissive] = (255, 0, 255)
            losses[truth & permissive & ~middle] = (0, 100, 255)
            losses[truth & middle & ~final] = (255, 165, 0)
            losses[truth & final & ~growth['m5']] = (0, 255, 0)
            losses[truth & final & growth['m5']] = (255, 255, 255)
            st.image(losses, caption='Etapas da perda em pixels anotados. Magenta: ausentes de M15 | Azul: perdidos no controle | Laranja: removidos na seleção | Verde: recuperados | Branco: mantidos desde M5')
            if growth['fallback']:
                st.info('M5 vazia. M15 foi preservada antes da seleção estrutural.')
    elif 'recovery_main' in stages:
        from src.candidate_recovery import recovery_metrics, recovery_table
        st.json(recovery_metrics(stages, inspected['truth'], inspected['prediction']))
        recovery = stages['recovery_components']
        if recovery is not None:
            rows = recovery_table(recovery)
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
                ident = st.selectbox('Componente Guided Filter', [row['ID'] for row in rows], key='guided_component')
                selected = recovery['labels'] == ident
                detail = inspected['image'].copy()
                detail[~selected] //= 4
                st.image(detail, caption=f'Candidato {ident} sobre RGB')
            else:
                st.info('F32 está vazia.')
    else:
        st.json(fusion_metrics(stages, inspected['truth'], inspected['prediction']))
    details = stages['fusion_components']
    if details is not None:
        evidence = [key for key in ('G', 'D') if key in details['shared']]
        st.caption('Evidência do suporte diferencial: ' + ' ∪ '.join(evidence))
        rows = component_table(details)
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info('A máscara candidata está vazia.')


def _branch_diagnostics(inspected):
    from src.branch_refinement import branch_metrics
    stages = inspected['stages']
    truth = inspected['truth'] != 0
    removed = stages['branch_main'] & (inspected['prediction'] == 0)
    overlay = np.zeros((*truth.shape,3), np.uint8)
    overlay[removed & ~truth] = (0,255,0)
    overlay[removed & truth] = (255,0,0)
    st.image(overlay, caption='Verde: FP removidos | Vermelho: TP removidos')
    st.json(branch_metrics(stages,truth,inspected['prediction']))
    records = stages['branches']
    if not records:
        st.info('Nenhum caminho terminal para inspecionar.')
        return
    index = st.selectbox('Caminho terminal',range(len(records)),
                         format_func=lambda i: f"{i+1} · componente {records[i]['component']} · {records[i]['endpoint']}",
                         key='branch_path')
    row = records[index]
    st.json({key:value for key,value in row.items() if not key.startswith('_')})
    if '_region' in row:
        roi, region = row['_region']
        _, sample, reference = row['_samples']
        preview = inspected['image'].copy()
        preview[roi][region] = (255,165,0)
        preview[roi][sample] = (255,255,0)
        preview[roi][reference] = (0,255,255)
        st.image(preview,caption='Laranja: região associada | Amarelo: amostras do ramo | Ciano: amostras locais de referência')


def _aggressive_diagnostics(inspected):
    from src.aggressive_segmentation import aggressive_metrics
    stages = inspected['stages']
    initial = stages['aggressive_stages']['initial']
    final = inspected['prediction'] != 0
    truth = inspected['truth'] != 0
    added, removed = final & ~initial, initial & ~final
    overlay = np.zeros((*initial.shape,3),np.uint8)
    overlay[initial & final] = (255,255,255)
    overlay[added & truth] = (0,255,0)
    overlay[added & ~truth] = (255,165,0)
    overlay[removed & truth] = (255,0,0)
    overlay[removed & ~truth] = (0,100,255)
    reference = 'candidata inicial' if stages['aggressive_group'] == 'B' else 'referência E10.1-B-02'
    st.image(overlay,caption=f'Alterações em relação à {reference}. Branco: mantidos | Verde: TP adicionados | Laranja: FP adicionados | Vermelho: TP removidos | Azul: FP removidos')
    st.json(aggressive_metrics(stages,truth,inspected['prediction']))


def _resegmentation_diagnostics(inspected):
    from src.adaptive_resegmentation import resegmentation_metrics
    stages = inspected['stages']
    data = stages['resegmentation']
    initial, middle = data['initial'], data['intermediate']
    final = inspected['prediction'] != 0
    truth = inspected['truth'] != 0
    for title, before, after in [('Ressegmentação',initial,middle),('Preenchimento',middle,final)]:
        added, removed = after & ~before, before & ~after
        overlay = np.zeros((*truth.shape,3),np.uint8)
        overlay[before & after] = (255,255,255)
        overlay[added & truth] = (0,255,0)
        overlay[added & ~truth] = (255,165,0)
        overlay[removed & truth] = (255,0,0)
        overlay[removed & ~truth] = (0,100,255)
        st.image(overlay, caption=f'{title} | Branco: mantidos | Verde: TP adicionados | Laranja: FP adicionados | Vermelho: TP removidos | Azul: FP removidos')
    if data['fallback']:
        reasons = {'empty_initial':'Máscara inicial vazia.', 'full_initial':'Máscara inicial preenchida.',
                   'insufficient_seeds':'Amostras internas ou externas insuficientes.',
                   'empty_marker':'Marcador de reconstrução vazio.'}
        st.info(reasons[data['fallback']])
    st.json(resegmentation_metrics(stages,truth,inspected['prediction']))


def _directional_diagnostics(inspected):
    from src.directional_segmentation import directional_metrics
    stages = inspected['stages']
    data = stages['directional']
    truth = inspected['truth'] != 0
    st.json(directional_metrics(stages,truth))
    if 'reference' in data:
        reference = data['reference']
        added = data['final'] & ~reference
        overlay = np.zeros((*truth.shape,3),np.uint8)
        overlay[reference] = (255,255,255)
        overlay[added & truth] = (0,255,0)
        overlay[added & ~truth] = (255,165,0)
        st.image(overlay,caption='Branco: E11-A-01 | Verde: TP acrescentados | Laranja: FP acrescentados')


def _stages_tab(inspected):
    stages = inspected['stages']
    values = stages.get('diagnostic_values') or {}
    params = inspected['parameters']
    if 'differential_stages' in stages:
        st.json(params)
        st.json(values)
        if 'directional' in stages:
            _directional_diagnostics(inspected)
        if 'resegmentation' in stages:
            _resegmentation_diagnostics(inspected)
        if 'aggressive_stages' in stages:
            _aggressive_diagnostics(inspected)
        if 'branch_main' in stages:
            _branch_diagnostics(inspected)
        if 'fusion_masks' in stages:
            if stages.get('local_group') == 'B':
                _fusion_diagnostics({**inspected,'prediction':stages['local_reference'].astype(np.uint8)})
            else:
                _fusion_diagnostics(inspected)
        if 'local_group' in stages:
            from src.local_contrast_recovery import local_metrics
            st.json(local_metrics(stages,inspected['truth'],inspected['prediction']))
        if 'connection_values' in stages:
            _connection_diagnostics(inspected)
        if 'structural_labels' in stages:
            _structural_diagnostics(inspected)
        if 'refinement_seeds' in stages:
            from src.adaptive_refinement import refinement_metrics
            st.json(refinement_metrics(stages, inspected['truth'], inspected['prediction']))
            removed = stages['removed_mask'] != 0
            truth = inspected['truth'] != 0
            overlay = np.zeros((*truth.shape, 3), np.uint8)
            overlay[inspected['prediction'] != 0] = (255, 255, 255)
            overlay[removed & ~truth] = (0, 255, 0)
            overlay[removed & truth] = (255, 0, 0)
            st.image(overlay, caption='Branco: mantidos | Verde: FP removidos | Vermelho: TP removidos | Preto: demais')
        if 'recovered_mask' in stages:
            truth = inspected['truth'] != 0
            recovered = stages['recovered_mask'] != 0
            overlay = np.zeros((*truth.shape, 3), np.uint8)
            overlay[stages['strong_mask'] != 0] = (255, 255, 255)
            overlay[recovered & truth] = (0, 255, 0)
            overlay[recovered & ~truth] = (255, 0, 0)
            st.image(overlay, caption='Branco: sementes · Verde: TP recuperados · Vermelho: FP recuperados')
            st.json(recovery_metrics(stages, inspected['truth']))
        panels = _diagnostic_stages(stages)
        for start in range(0, len(panels), 3):
            for column, panel in zip(st.columns(3), panels[start:start+3]):
                _show_differential_stage(column, *panel)
        return
    st.write('Parâmetros históricos e valores calculados disponibilizados pelo método:')
    data = {'Parâmetros utilizados': params}
    if 'otsu_threshold' in values: data['Limiar de Otsu'] = values['otsu_threshold']
    if 'median' in values: data['Mediana da imagem'] = values['median']
    if 'contrast_threshold' in values: data['Limiar de contraste'] = values['contrast_threshold']
    if stages.get('min_area') is not None: data['Área mínima'] = stages['min_area']
    st.json(data, expanded=True)
    panels = _diagnostic_stages(stages)
    if not panels:
        st.info('Este método não disponibilizou etapas intermediárias.')
    for start in range(0, len(panels), 3):
        columns = st.columns(3)
        for column, (_, title, image) in zip(columns, panels[start:start + 3]):
            display_image = np.asarray(image)
            if display_image.ndim == 2 and set(map(int, np.unique(display_image))) <= {0, 1}:
                display_image = display_image * 255
            column.image(display_image, caption=title, use_container_width=True,
                         clamp=display_image.ndim == 2)
    _show_histograms(stages)


def _comparison_tab(image_id, entries, current_entry, inspected):
    choices={(e['run_id'],e['config_id']):e for e in entries if e['has_rows'] and e['complete']}
    selected = st.multiselect('Configurações de qualquer execução (mesma imagem)', list(choices),
        format_func=lambda key: f"{key[0]} · {key[1]} · {choices[key]['parameters']}",
        default=[(current_entry['run_id'],current_entry['config_id'])], key='comparison_configurations')
    if not selected:
        st.info('Selecione um ou mais métodos. Todos usarão a imagem e a ground truth atuais.')
        return
    st.image(inspected['image'], caption=f'Imagem original — {image_id}', use_container_width=True)
    st.image(inspected['truth'] * 255, caption='Ground truth', clamp=True, use_container_width=True)
    rows = []
    columns = st.columns(min(3, len(selected)))
    show_stages=st.checkbox('Comparar etapas intermediárias',key='compare_stages')
    contour_mode=st.selectbox('Contornos sobre RGB',['Nenhum','Ground truth','Predição','Ambos'],key='compare_contour_mode')
    contour_alpha=st.slider('Opacidade dos contornos',0.0,1.0,0.9,0.05,key='compare_contour_opacity')
    for index, key in enumerate(selected):
        entry=choices[key]
        if image_id not in (entry['config'].get('image_ids') or {}).get(entry['config_id'],[]):
            st.warning(f'{key[0]} / {key[1]} não contém {image_id}; essa configuração foi ignorada para manter a comparação na mesma imagem.')
            continue
        method=entry['method']; params=entry['parameters']
        try:
            result = _inspect_one(image_id, method, json.dumps(params, sort_keys=True),
                                  str(SPLIT), SPLIT.stat().st_mtime_ns)
        except Exception as exc:
            st.error(f'Falha ao comparar {key[0]} / {key[1]}: {type(exc).__name__}: {exc}')
            with st.expander('Traceback completo'):
                st.exception(exc)
            continue
        stored=read_image_row(entry,image_id)
        column = columns[index % len(columns)]
        with column:
            st.markdown(f"**{entry['run_id']} / {entry['config_id']} — {method}**")
            st.caption(f"Parâmetros: {params}")
            st.image(result['prediction'] * 255, caption='Máscara', clamp=True,
                     use_container_width=True)
            st.image(error_map(result['truth'], result['prediction']), caption='Mapa de erros',
                     use_container_width=True)
            if contour_mode!='Nenhum':
                overlay,_=_contour_overlay(result['image'],result['truth'],result['prediction'],contour_mode,contour_alpha)
                st.image(overlay,caption='GT ciano · predição magenta',use_container_width=True)
            if show_stages:
                for stage_key, stage_name, stage in _diagnostic_stages(result['stages']):
                    if 'differential_stages' in result['stages']:
                        _show_differential_stage(st, stage_key, stage_name, stage)
                    else:
                        st.image(stage,caption=stage_name,use_container_width=True,clamp=True)
        if stored:
            stored_metrics={k:float(stored[k]) if stored.get(k) not in ('',None) else None for k in METRIC_COLUMNS}
            if any(not _same_number(stored_metrics[k],result['metrics'][k]) for k in METRIC_COLUMNS):
                st.warning(f"Métricas armazenadas divergem para {entry['run_id']} / {entry['config_id']}.")
        rows.append({'Execução':entry['run_id'],'Configuração':entry['config_id'],'Método':method,
                     'Parâmetros':json.dumps(params,ensure_ascii=False),**result['metrics'],**result['counts']})
    frame = pd.DataFrame(rows)
    sort_label = st.selectbox('Ordenar tabela por', ['IoU', 'Precision', 'Recall', 'FPR'],
                              key='comparison_sort')
    frame = frame.sort_values(sort_label, ascending=False, na_position='last')
    st.dataframe(frame, use_container_width=True, hide_index=True)


def _components_tab(inspected):
    prediction, truth, image = inspected['prediction'], inspected['truth'], inspected['image']
    false_view = st.selectbox('Componentes completamente falsos', ['Ocultar', 'Sobre RGB', 'Sobre máscara'])
    if false_view != 'Ocultar':
        false_labels, false = false_component_map(prediction, truth)
        base = image.copy() if false_view == 'Sobre RGB' else np.repeat((prediction*255)[..., None], 3, axis=2)
        base[false[false_labels]] = (255, 0, 255)
        st.image(base, caption='Magenta: componente sem sobreposição com o ground truth', use_container_width=True)
    decisions=(inspected.get('stages',{}).get('diagnostic_values') or {}).get('component_details')
    if decisions:
        st.subheader('Decisão geométrica sobre a máscara anterior à filtragem')
        decision_frame=pd.DataFrame([{'Componente':d['label'],'Área':d['area'],
          'Eixo maior':d['major_axis_length'],'Eixo menor':d['minor_axis_length'],
          'Razão entre eixos':d['axis_ratio'],
          'Situação':'mantido' if d['kept'] else 'removido',
          'Motivo':{'high_area':'preservado por área elevada','geometry':'recuperado pela geometria',
                    'axis_ratio':'razão insuficiente','below_low_area':'abaixo da área mínima absoluta',
                    'below_min_area':'abaixo da área mínima','kept':'mantido'}[d['reason']]}
          for d in decisions])
        st.dataframe(decision_frame,use_container_width=True,hide_index=True)
    labels, records = _component_table(prediction, truth)
    if not records:
        st.info('A máscara predita não contém componentes conectados.')
        return
    sort_options = ['Área (px)', 'FP (px)', 'Razão dos eixos', 'Excentricidade', 'Correspondência GT']
    sorting = st.selectbox('Ordenar componentes por', sort_options, key='component_sort')
    descending = st.checkbox('Ordem decrescente', value=True, key='component_descending')
    table = pd.DataFrame(records).sort_values(sorting, ascending=not descending, na_position='last')
    st.dataframe(table.drop(columns=['_bbox']), use_container_width=True, hide_index=True)
    component_ids = table['ID'].astype(int).tolist()
    selected = st.selectbox('Componente selecionado', component_ids,
                            format_func=lambda value: f'Componente {value}', key='component_id')
    record = next(item for item in records if item['ID'] == selected)
    x0, y0, x1, y1 = record['_bbox']
    component_mask = labels == selected
    contours, _ = cv2.findContours(component_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    outlined = image.copy()
    cv2.drawContours(outlined, contours, -1, (255, 220, 0), 2)
    pad = 8
    crop = image[max(0, y0-pad):min(image.shape[0], y1+pad),
                 max(0, x0-pad):min(image.shape[1], x1+pad)].copy()
    crop_mask = component_mask[max(0, y0-pad):min(image.shape[0], y1+pad),
                               max(0, x0-pad):min(image.shape[1], x1+pad)]
    crop_contours, _ = cv2.findContours(crop_mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop, crop_contours, -1, (255, 220, 0), 1)
    left, right = st.columns(2)
    left.image(outlined, caption='Contorno do componente na imagem', use_container_width=True)
    right.image(crop, caption='Recorte do componente', use_container_width=True)
    details = {key: value for key, value in record.items() if key != '_bbox'}
    st.json(details, expanded=True)
    st.caption('As características dos componentes são apenas diagnósticas; não alteram a segmentação.')


def _statistics_tab(frame, metrics, method, partition):
    recovery = (metrics.get(method) or {}).get('recovery')
    if recovery is not None:
        with st.expander('Indicadores de recuperação'):
            st.json(recovery)
    isolated = (metrics.get(method) or {}).get('isolated_false_detections')
    with st.expander('Componentes completamente falsos'):
        if isolated is None:
            st.info('Indicadores indisponíveis neste artefato.')
        else:
            st.dataframe(pd.DataFrame.from_dict({k:v for k,v in isolated.items() if v is not None}, orient='index'))
    comparison = _comparison_table(metrics, 'IoU global')
    st.subheader('Métricas globais registradas por método')
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    split_map = _load_split_map(str(SPLIT), SPLIT.stat().st_mtime_ns)
    allowed_ids = {image_id for image_id, record in split_map.items()
                   if record['new_partition'] == partition}
    active = frame[(frame['method'] == method) & frame['id'].astype(str).isin(allowed_ids)].copy()
    if active.empty:
        st.info('Não há resultados individuais para este método e partição.')
        return
    positive = active[active['category'] == 'positive'].copy()
    negative = active[active['category'] == 'negative'].copy()
    st.subheader(f'Distribuições individuais — {method}')
    left, right = st.columns(2)
    with left:
        st.markdown('**IoU nas imagens positivas**')
        finite_iou = positive['IoU'].dropna() if 'IoU' in positive else pd.Series(dtype=float)
        if not finite_iou.empty:
            low, high = float(finite_iou.min()), float(finite_iou.max())
            selected_range = st.slider('Faixa de IoU positiva', 0.0, 1.0,
                                       (max(0.0, low), min(1.0, high)), 0.01,
                                       key='stats_iou_range')
            filtered_positive = positive[positive['IoU'].between(*selected_range)]
            st.write(f'{len(filtered_positive)} de {len(positive)} imagens na faixa.')
            st.dataframe(filtered_positive.sort_values('IoU', na_position='first')[
                ['id', 'IoU', 'Precision', 'Recall', 'F1', 'FP', 'FN']],
                use_container_width=True, hide_index=True)
            figure, axis = plt.subplots(figsize=(5, 3))
            axis.hist(finite_iou, bins=30, color='#4e7893')
            axis.set_xlabel('IoU'); axis.set_ylabel('Imagens')
            st.pyplot(figure, clear_figure=True); plt.close(figure)
        else:
            st.info('IoU positiva indisponível nesta execução.')
    with right:
        st.markdown('**FPR nas imagens negativas**')
        finite_fpr = negative['FPR'].dropna() if 'FPR' in negative else pd.Series(dtype=float)
        if not finite_fpr.empty:
            low, high = float(finite_fpr.min()), float(finite_fpr.max())
            selected_range = st.slider('Faixa de FPR negativa', 0.0, 1.0,
                                       (max(0.0, low), min(1.0, high)), 0.001,
                                       key='stats_fpr_range')
            filtered_negative = negative[negative['FPR'].between(*selected_range)]
            st.write(f'{len(filtered_negative)} de {len(negative)} imagens na faixa.')
            st.dataframe(filtered_negative.sort_values('FPR', ascending=False)[
                ['id', 'FPR', 'FP', 'prediction_empty']], use_container_width=True,
                hide_index=True)
            figure, axis = plt.subplots(figsize=(5, 3))
            axis.hist(finite_fpr, bins=30, color='#b66a4a')
            axis.set_xlabel('FPR'); axis.set_ylabel('Imagens')
            st.pyplot(figure, clear_figure=True); plt.close(figure)
        else:
            st.info('FPR negativa indisponível nesta execução.')

    st.markdown('**Distribuições de Precision e Recall**')
    figure, axes = plt.subplots(1, 2, figsize=(9, 3))
    for axis, column in zip(axes, ('Precision', 'Recall')):
        values = active[column].dropna() if column in active else pd.Series(dtype=float)
        if not values.empty: axis.hist(values, bins=30, color='#718b63')
        axis.set_title(column); axis.set_xlabel('Valor'); axis.set_ylabel('Imagens')
    st.pyplot(figure, clear_figure=True); plt.close(figure)

    if not negative.empty:
        empty_count = int(negative['prediction_empty'].sum())
        false_detection_count = int((negative['FP'] > 0).sum())
        total_fp = int(negative['FP'].sum())
        top_count = max(1, math.ceil(len(negative) * 0.10))
        top_fp = int(negative.nlargest(top_count, 'FP')['FP'].sum())
        concentration = top_fp / total_fp if total_fp else None
        st.write(f'Negativas com previsão vazia: {empty_count}/{len(negative)} '
                 f'({empty_count/len(negative):.2%}).')
        st.write(f'Negativas com falsa detecção: {false_detection_count}/{len(negative)} '
                 f'({false_detection_count/len(negative):.2%}). Total de pixels FP: {total_fp}.')
        st.write(f'Os 10% de negativas com mais falsos positivos concentram '
                 f'{top_fp} pixels FP ({_format(concentration * 100, 2) if concentration is not None else "indisponível"}%).')


def main():
    st.title('Inspetor visual de segmentação clássica')
    st.caption('Cracks-4K · resultados experimentais salvos · não executa avaliações em lote')
    executions = _find_executions()
    if not executions:
        st.warning('Nenhuma execução com configuration.json foi encontrada nas partições de treinamento ou validação.')
        return

    records=catalog(RESULTS); favorite_data=load_favorites(records)
    if not FAVORITES.exists(): save_favorites(favorite_data)
    st.sidebar.header('Seleção experimental')
    quick=[(key,ref) for key,ref in favorite_data.get('references',{}).items()]
    quick += [(f"FAV-{i+1:02d}",fav) for i,fav in enumerate(favorite_data.get('favorites',[]))]
    quick_options=['—']+[f"{key} | {item.get('name',item['config_id'])}" for key,item in quick]
    quick_choice=st.sidebar.selectbox('Referências e favoritos',quick_options)
    preferred=None
    if quick_choice!='—':
        preferred=quick[quick_options.index(quick_choice)-1][1]
    fams=sorted({e['family'] for e in records})
    preferred_entry=next((e for e in records if preferred and e['run_id']==preferred['run_id'] and e['config_id']==preferred['config_id']),None)
    selected_family=st.sidebar.selectbox('Família',fams,index=fams.index(preferred_entry['family']) if preferred_entry and preferred_entry['family'] in fams else 0)
    runs=sorted({e['run_id'] for e in records if e['family']==selected_family})
    run_id=st.sidebar.selectbox('Execução',runs,index=runs.index(preferred_entry['run_id']) if preferred_entry and preferred_entry['run_id'] in runs else 0)
    run_configs=[e for e in records if e['run_id']==run_id]
    sort_metric=st.sidebar.selectbox('Ordenar configurações por',['IoU','Precision','Recall','FPR negativas'])
    metric_key={'IoU':'IoU','Precision':'Precision','Recall':'Recall','FPR negativas':'FPR'}[sort_metric]
    run_configs.sort(key=lambda e: (e['metrics'].get(metric_key) is None,
        -(e['metrics'].get(metric_key) or 0) if metric_key!='FPR' else (e['metrics'].get(metric_key) or 0),e['config_id']))
    def config_label(e):
        p=e['parameters']; m=e['metrics'].get('IoU')
        params=' | '.join(f'{k}={v}' for k,v in p.items())
        return f"{e['config_id']} | {params} | IoU={m:.2%}" if m is not None else f"{e['config_id']} | {params} | IoU indisponível"
    preferred_config_index=next((i for i,e in enumerate(run_configs) if preferred and e['run_id']==preferred['run_id'] and e['config_id']==preferred['config_id']),0)
    selected_config=st.sidebar.selectbox('Configuração',run_configs,index=preferred_config_index,format_func=config_label)
    st.sidebar.subheader('Favoritos')
    favorite_name=st.sidebar.text_input('Adicionar configuração selecionada',key='favorite_new_name')
    if st.sidebar.button('Adicionar favorito') and favorite_name.strip():
        favorite_data['favorites']=[f for f in favorite_data.get('favorites',[]) if (f.get('run_id'),f.get('config_id'))!=(selected_config['run_id'],selected_config['config_id'])]
        favorite_data['favorites'].append({'name':favorite_name.strip(),'run_id':selected_config['run_id'],'config_id':selected_config['config_id']})
        save_favorites(favorite_data)
    favs=favorite_data.get('favorites',[])
    if favs:
        chosen_fav=st.sidebar.selectbox('Favorito para renomear/remover',range(len(favs)),format_func=lambda i:favs[i]['name'])
        renamed=st.sidebar.text_input('Novo nome',value=favs[chosen_fav]['name'],key='favorite_rename')
        left,right=st.sidebar.columns(2)
        if left.button('Renomear'):
            favs[chosen_fav]['name']=renamed.strip() or favs[chosen_fav]['name']; save_favorites(favorite_data)
        if right.button('Remover'):
            favs.pop(chosen_fav); save_favorites(favorite_data)
    execution=next((e for e in executions if e['run_id']==run_id),None)
    if execution is None:
        st.warning('A execução não possui artefatos legíveis para o inspetor.'); return
    if execution['missing']:
        st.error('A execução selecionada está incompleta: faltam ' + ', '.join(execution['missing']))
        return
    folder = execution['folder']
    try:
        config, stored_metrics, frame = _load_execution(
            str(folder), (folder/'configuration.json').stat().st_mtime_ns,
            (folder/'metrics.json').stat().st_mtime_ns, (folder/'per_image.csv').stat().st_mtime_ns)
    except Exception as exc:
        st.error(f'Não foi possível carregar a execução: {type(exc).__name__}: {exc}')
        return
    methods = [selected_config['config_id']] if (frame['method']==selected_config['config_id']).any() else []
    if not methods:
        st.warning('A execução não contém métodos com resultados individuais disponíveis.')
        return
    method = methods[0]
    partition = execution['partition']
    st.sidebar.selectbox('Partição experimental', [partition],
                         format_func=lambda value: 'Treinamento' if value == 'train' else 'Validação')
    category_label = st.sidebar.selectbox('Categoria', ['Positivas', 'Negativas', 'Ambas'])
    category = {'Positivas': 'positive', 'Negativas': 'negative', 'Ambas': 'both'}[category_label]
    sort_labels = {'IoU': 'IoU', 'Precision': 'Precision', 'Recall': 'Recall', 'F1-score': 'F1',
                   'Falsos positivos (pixels)': 'FP', 'Falsos negativos (pixels)': 'FN',
                   'FPR': 'FPR', 'Ocupação real de fissura': 'real_crack_fraction',
                   'Ocupação predita de fissura': 'predicted_crack_fraction_recalculated',
                   'Tempo de processamento': 'processing_seconds'}
    default_sort = 'FPR' if category == 'negative' else 'IoU'
    sort_label = st.sidebar.selectbox('Ordenar por', list(sort_labels),
                                      index=list(sort_labels.values()).index(default_sort))
    direction = st.sidebar.radio('Sentido da ordenação', ['Crescente', 'Decrescente'],
                                 index=1 if category == 'negative' else 0, horizontal=True)
    query = st.sidebar.text_input('Buscar identificador')

    filtered = frame[(frame['method'] == method) & (frame['category'].isin(
        ['positive', 'negative'] if category == 'both' else [category]))].copy()
    split_map = _load_split_map(str(SPLIT), SPLIT.stat().st_mtime_ns)
    mismatched = [image_id for image_id, row_category in zip(filtered['id'].astype(str), filtered['category'])
                  if image_id not in split_map or split_map[image_id]['new_partition'] != partition or
                  split_map[image_id]['category'] != row_category]
    if mismatched:
        st.warning(f'{len(mismatched)} registros não correspondem à divisão persistida e foram excluídos da navegação.')
        filtered = filtered[~filtered['id'].astype(str).isin(mismatched)]
    if query:
        filtered = filtered[filtered['id'].astype(str).str.contains(query, case=False, regex=False)]
    if sort_labels[sort_label] not in filtered:
        filtered[sort_labels[sort_label]] = np.nan
    sort_column = sort_labels[sort_label]
    ascending = direction == 'Crescente'
    sort_columns = [sort_column]
    sort_directions = [ascending]
    if category == 'negative' and sort_column == 'FPR':
        sort_columns.append('FP')
        sort_directions.append(False)
    filtered = filtered.sort_values(sort_columns, ascending=sort_directions, na_position='last')

    with st.sidebar.expander('Filtros avan?ados',expanded=False):
        include_undefined = st.sidebar.checkbox('Incluir métricas indefinidas', value=True)
        iou_range = st.sidebar.slider('Intervalo de IoU', 0.0, 1.0, (0.0, 1.0), 0.01)
        occupancy_range = st.sidebar.slider('Ocupação real de fissura', 0.0, 1.0,
                                            (0.0, 1.0), 0.001, format='%.3f')
        empty_filter = st.sidebar.selectbox('Previsão completamente vazia', ['Qualquer', 'Sim', 'Não'])
        fp_filter = st.sidebar.selectbox('Falsos positivos', ['Qualquer', 'Presentes', 'Ausentes'])
        fn_filter = st.sidebar.selectbox('Falsos negativos', ['Qualquer', 'Presentes', 'Ausentes'])
    full_iou_range = iou_range == (0.0, 1.0)
    iou_mask = filtered['IoU'].between(*iou_range) if 'IoU' in filtered else pd.Series(False, index=filtered.index)
    if include_undefined and full_iou_range: iou_mask |= filtered['IoU'].isna()
    filtered = filtered[iou_mask]
    occupancy_mask = filtered['real_crack_fraction'].between(*occupancy_range)
    if include_undefined and occupancy_range == (0.0, 1.0): occupancy_mask |= filtered['real_crack_fraction'].isna()
    filtered = filtered[occupancy_mask]
    if empty_filter != 'Qualquer': filtered = filtered[filtered['prediction_empty'] == (empty_filter == 'Sim')]
    if fp_filter != 'Qualquer': filtered = filtered[(filtered['FP'] > 0) == (fp_filter == 'Presentes')]
    if fn_filter != 'Qualquer': filtered = filtered[(filtered['FN'] > 0) == (fn_filter == 'Presentes')]
    if filtered.empty:
        st.warning('Nenhuma imagem corresponde aos filtros atuais.')
        return
    image_ids = filtered['id'].astype(str).tolist()
    current = st.session_state.get('inspector_image_id')
    if current not in image_ids:
        if current:
            st.info(f'A imagem {current} não está disponível neste contexto; selecionada alternativa {image_ids[0]}.')
        st.session_state['inspector_image_id'] = image_ids[0]
    previous, next_column, random_column = st.sidebar.columns(3)
    if previous.button('←', help='Imagem anterior'): _step_image(image_ids, -1)
    if next_column.button('→', help='Próxima imagem'): _step_image(image_ids, 1)
    if random_column.button('Aleatória', help='Selecionar imagem aleatória'): _random_image(image_ids)
    image_id = st.sidebar.selectbox('Imagem', image_ids, key='inspector_image_id')
    stored_row = filtered[filtered['id'].astype(str) == image_id].iloc[0]
    params, param_error = _historical_parameters(config, method)
    inspected = None
    if param_error:
        st.error(param_error)
    else:
        try:
            inspected = _inspect_one(image_id, (config.get('method_mapping') or {}).get(method, method), json.dumps(params, sort_keys=True),
                                     str(SPLIT), SPLIT.stat().st_mtime_ns)
        except Exception as exc:
            st.error(f'Falha ao inspecionar {image_id}: {type(exc).__name__}: {exc}')
            with st.expander('Traceback completo'):
                st.exception(exc)

    overview_tab, stages_tab, compare_tab, components_tab, stats_tab, chromatic_tab = st.tabs(
        ['Visão geral', 'Etapas do processamento', 'Comparação de métodos',
         'Componentes conectados', 'Estatísticas da execução', 'Diagnóstico cromático'])
    with overview_tab:
        if inspected: _overview(image_id, method, stored_row, inspected)
    with stages_tab:
        if inspected: _stages_tab(inspected)
    with compare_tab:
        if inspected: _comparison_tab(image_id, records, selected_config, inspected)
    with components_tab:
        if inspected: _components_tab(inspected)
    with stats_tab:
        _statistics_tab(frame, stored_metrics, method, partition)
    with chromatic_tab:
        if inspected is None:
            st.warning('Diagnóstico indisponível. A imagem ou a predição ativa não pôde ser carregada.')
        elif st.checkbox('Mostrar canais e assinaturas', value=True, key='show_chromatic'):
            try:
                from src.chromatic_inspector import show_chromatic
                show_chromatic(inspected)
            except Exception as exc:
                st.error(f'Falha no diagnóstico cromático de {image_id}.')
                st.exception(exc)
        else:
            st.info('Marque “Mostrar canais e assinaturas” para consultar o diagnóstico da imagem ativa.')


main()
