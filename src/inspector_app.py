"""Inspetor dos métodos finais em treinamento e validação."""
import numpy as np
import streamlit as st

from src.dataset.partitions import PARTITIONS, read_sample, rows_for
from src.evaluation import calculate_evaluation_counts, calculate_metrics
from src.results import compatible_runs, saved_rows
from src.segmentation import METHODS, method_parameters, segment
from src.visualize_sample import error_map


@st.cache_data(max_entries=2, show_spinner='Segmentando a imagem…')
def inspect(row, method):
    image, truth = read_sample(row)
    prediction, stages = segment(image,method,return_intermediates=True)
    counts = calculate_evaluation_counts(truth,prediction)
    return image,truth,prediction,stages,counts,calculate_metrics(counts)


def _image(container, data, title, mask=False):
    container.image(data.astype(np.uint8)*255 if mask else data,caption=title,width='stretch')


def confusion_rows(counts):
    return [{'Real':'Fundo','Predito fundo (0)':counts['TN'],'Predita fissura (1)':counts['FP']},
            {'Real':'Fissura','Predito fundo (0)':counts['FN'],'Predita fissura (1)':counts['TP']}]


def overview(image, truth, pred, counts, metrics, method):
    columns = st.columns(4)
    _image(columns[0],image,'Imagem RGB')
    _image(columns[1],truth,'Ground truth',True)
    _image(columns[2],pred,'Predição',True)
    _image(columns[3],error_map(truth,pred),'Verde: TP | Vermelho: FP | Azul: FN | Preto: TN')
    st.table(confusion_rows(counts))
    st.table([metrics])
    st.json(method_parameters(method),expanded=False)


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
    method = st.sidebar.selectbox('Método',list(METHODS),format_func=METHODS.get)
    try:
        rows = rows_for(partition)
        entries = [entry for entry in compatible_runs(partition) if entry['method']==method]
        run = st.sidebar.selectbox('Resultado salvo para ordenar imagens',range(len(entries)+1),
                                   format_func=lambda i:'Nenhum' if not i else (
                                       entries[i-1]['folder'].name+('' if entries[i-1]['complete'] else ' (incompleto)')))
        if run:
            order = st.sidebar.selectbox('Ordenar por IoU',['Menor primeiro','Maior primeiro'])
            scores = {row['id']:float(row['IoU']) for row in saved_rows(entries[run-1])
                      if row['IoU'] not in ('',None)}
            rows.sort(key=lambda row:(row['id'] not in scores,
                                      scores.get(row['id'],0)*(1 if order=='Menor primeiro' else -1)))
        category = st.sidebar.selectbox('Categoria',('Todas','Positiva','Negativa'))
        if category != 'Todas':
            rows = [row for row in rows if row['category']==('positive' if category=='Positiva' else 'negative')]
        if not rows:
            st.info('Nenhuma imagem nesta seleção.')
            return
        by_id = {row['id']:row for row in rows}
        ids = list(by_id)
        if st.session_state.get('image_id') not in by_id:
            st.session_state['image_id'] = ids[0]
        position = ids.index(st.session_state['image_id'])
        previous, following = st.sidebar.columns(2)
        previous.button('Anterior',disabled=position==0,
                        on_click=lambda:st.session_state.update(image_id=ids[position-1]))
        following.button('Próxima',disabled=position==len(ids)-1,
                         on_click=lambda:st.session_state.update(image_id=ids[position+1]))
        ident = st.sidebar.selectbox('Imagem',ids,key='image_id')
        row = by_id[ident]
        image,truth,pred,stages,counts,metrics = inspect(row,method)
        view,steps,compare = st.tabs(['Visão geral','Etapas intermediárias','Comparação'])
        with view:
            overview(image,truth,pred,counts,metrics,method)
        with steps:
            intermediate(stages,truth,pred)
        with compare:
            if st.checkbox('Comparar os dois métodos nesta imagem'):
                other = next(key for key in METHODS if key != method)
                _,_,other_pred,_,other_counts,other_metrics = inspect(row,other)
                for column,(key,value,c,m) in zip(st.columns(2),(
                        (method,pred,counts,metrics),(other,other_pred,other_counts,other_metrics))):
                    column.subheader(METHODS[key])
                    _image(column,value,'Predição',True)
                    _image(column,error_map(truth,value),'Mapa de erros')
                    column.table(confusion_rows(c))
                    column.table([m])
    except Exception as exc:
        st.error(f'Falha na inspeção: {exc}')
        with st.expander('Traceback completo'):
            st.exception(exc)


if __name__ == '__main__':
    main()
