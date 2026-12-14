"""Inspetor dos métodos finais em treinamento e validação."""
import csv
import json
from random import choice

import numpy as np
import streamlit as st

from src.dataset.partitions import PARTITIONS, read_sample, rows_for
from src.evaluation import calculate_evaluation_counts, calculate_metrics
from src.results import METRICS, RESULTS, read_mask
from src.segmentation import segment
from src.visualize_sample import error_map


@st.cache_data(max_entries=2, show_spinner='Calculando etapas intermediarias...')
def inspect_stages(row):
    image, _ = read_sample(row)
    return segment(image, return_intermediates=True)


def _image(container, data, title, mask=False):
    container.image(data.astype(np.uint8)*255 if mask else data,caption=title,width='stretch')


def confusion_rows(counts):
    return [{'Real':'Fundo','Predito fundo (0)':counts['TN'],'Predita fissura (1)':counts['FP']},
            {'Real':'Fissura','Predito fundo (0)':counts['FN'],'Predita fissura (1)':counts['TP']}]


def overview(image, truth, pred, counts, metrics):
    columns = st.columns(4)
    _image(columns[0],image,'Imagem RGB')
    _image(columns[1],truth,'Ground truth',True)
    _image(columns[2],pred,'Predição',True)
    _image(columns[3],error_map(truth,pred),'Verde: TP | Vermelho: FP | Azul: FN | Preto: TN')
    st.table(confusion_rows(counts))
    st.table([metrics])


def intermediate(stages, truth, pred):
    panels = stages['panels']
    for start in range(0,len(panels),3):
        for column,(key,title,data) in zip(st.columns(3),panels[start:start+3]):
            if key == 'distance':
                import matplotlib.pyplot as plt
                figure, axis = plt.subplots()
                chart = axis.imshow(data,cmap='viridis')
                figure.colorbar(chart,ax=axis,label='Distância em pixels')
                axis.axis('off')
                column.pyplot(figure)
                plt.close(figure)
            else:
                _image(column,data,title,key.endswith('_mask'))
    if stages.get('fallback'):
        st.info('M5 vazia. M15 foi preservada antes da seleção estrutural.')
    if 'components' in stages:
        areas, lengths, shared, support, structure, evidence, accepted = stages['components']
        st.caption('Evidência da seleção: diferencial mediano D')
        st.dataframe([{'ID':i,'Área':int(areas[i]),'Esqueleto':int(lengths[i]),
                       'Pixels em comum com D':int(shared[i]),'Suporte':float(support[i]),
                       'Estrutura':bool(structure[i]),'Suporte suficiente':bool(evidence[i]),
                       'Aceito':bool(accepted[i])} for i in range(1,len(areas))])
        masks = {key:data != 0 for key,_,data in panels if key.endswith('_mask')}
        m5, m15, middle = (masks[key] for key in ('m5_mask','m15_mask','middle_mask'))
        real, final = truth != 0, pred != 0
        q = m15 & ~m5
        growth = np.zeros((*truth.shape,3),np.uint8)
        growth[m5 & middle] = (255,255,255)
        growth[q & middle & real] = (0,255,0)
        growth[q & middle & ~real] = (255,165,0)
        growth[q & ~middle & real] = (0,100,255)
        growth[q & ~middle & ~real] = (255,0,0)
        _image(st,growth,'Controle espacial | Branco: M5 | Verde: TP recuperado | Laranja: FP recuperado | Azul: TP rejeitado | Vermelho: FP rejeitado')
        losses = np.zeros_like(growth)
        losses[real & ~m15] = (255,0,255)
        losses[real & m15 & ~middle] = (0,100,255)
        losses[real & middle & ~final] = (255,165,0)
        losses[real & final & ~m5] = (0,255,0)
        losses[real & final & m5] = (255,255,255)
        _image(st,losses,'Perdas por etapa | Magenta: ausentes de M15 | Azul: controle espacial | Laranja: seleção | Verde: recuperados | Branco: mantidos')


def main():
    st.set_page_config(page_title='Inspetor Cracks-4K',layout='wide')
    st.title('Inspetor Cracks-4K')
    partition = st.sidebar.selectbox('Partição',list(PARTITIONS),format_func=PARTITIONS.get)
    folder = RESULTS/partition
    if not (folder/'configuration.json').is_file():
        st.info('Esta partição ainda não foi processada.')
        return
    try:
        config = json.loads((folder/'configuration.json').read_text(encoding='utf-8'))
        metrics = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        st.subheader('Métricas globais')
        st.caption(f"{config['processed_images']}/{config['expected_images']} imagens | {len(config['failures'])} falhas")
        if not config['complete']:
            st.warning('Resultados parciais.')
        if metrics:
            st.table([metrics['global']])
            st.table(confusion_rows(metrics['counts']))
        with (folder/'per_image.csv').open(encoding='utf-8',newline='') as stream:
            saved = {row['id']:row for row in csv.DictReader(stream)}
        category = st.sidebar.selectbox('Categoria',('Todas','Positiva','Negativa'))
        query = st.sidebar.text_input('Buscar por ID').strip().casefold()
        metric = st.sidebar.selectbox('Ordenar por',('ID',*METRICS))
        ascending = st.sidebar.selectbox('Ordem',('Crescente','Decrescente')) == 'Crescente'
        by_id = {row['id']:row for row in rows_for(partition) if row['id'] in saved
                 and query in row['id'].casefold()
                 and (category=='Todas' or row['category']==('positive' if category=='Positiva' else 'negative'))}
        if metric == 'ID':
            ids = sorted(by_id,reverse=not ascending)
        else:
            def sort_key(ident):
                value = saved[ident][metric]
                return (not value,float(value)*(1 if ascending else -1) if value else 0,ident)
            ids = sorted(by_id,key=sort_key)
        if ids and st.session_state.get('image_id') not in by_id:
            st.session_state['image_id'] = ids[0]
        position = ids.index(st.session_state['image_id']) if ids else 0
        previous, random_image, following = st.sidebar.columns(3)
        previous.button('Anterior',disabled=position==0,width='stretch',
                        on_click=lambda:st.session_state.update(image_id=ids[position-1]))
        random_image.button('Aleatória',disabled=len(ids)<2,width='stretch',
                            on_click=lambda:st.session_state.update(
                                image_id=choice(ids[:position] + ids[position+1:])))
        following.button('Próxima',disabled=position>=len(ids)-1,width='stretch',
                         on_click=lambda:st.session_state.update(image_id=ids[position+1]))
        if not ids:
            st.info('Nenhuma máscara salva para esta seleção.')
            return
        ident = st.sidebar.selectbox('Imagem',ids,key='image_id')
        row, record = by_id[ident], saved[ident]
        if any(row[key] != record[key] for key in ('category','image_path','mask_path')):
            raise ValueError('O registro salvo não corresponde ao split.')
        image,truth = read_sample(row)
        prediction = read_mask(folder,record)
        counts = calculate_evaluation_counts(truth,prediction)
        if any(counts[key] != int(record[key]) for key in counts):
            raise ValueError('A máscara salva diverge das contagens por imagem.')
        overview(image,truth,prediction,counts,calculate_metrics(counts))
        if st.checkbox('Mostrar etapas intermediárias'):
            calculated,stages = inspect_stages(row)
            if not np.array_equal(calculated,prediction):
                raise ValueError('As etapas recalculadas divergem da máscara salva.')
            intermediate(stages,truth,prediction)
    except Exception as exc:
        st.error(f'Falha na inspeção: {exc}')
        with st.expander('Traceback completo'):
            st.exception(exc)


if __name__ == '__main__':
    main()
