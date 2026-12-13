"""Mapa de erros e visualização individual pelo terminal."""
import numpy as np


def error_map(truth, prediction):
    truth, prediction = truth != 0, prediction != 0
    if truth.shape != prediction.shape:
        raise ValueError('Dimensões de máscara incompatíveis')
    result = np.zeros((*truth.shape,3),dtype=np.uint8)
    result[truth & prediction] = (0,255,0)
    result[~truth & prediction] = (255,0,0)
    result[truth & ~prediction] = (0,0,255)
    return result


def show_sample(image, truth, prediction, image_id, stages, metrics):
    import matplotlib.pyplot as plt

    def draw(panels, heading):
        columns = min(4,len(panels))
        rows = (len(panels)+columns-1)//columns
        figure, axes = plt.subplots(rows,columns,figsize=(4*columns,3.4*rows),squeeze=False)
        for axis in axes.flat:
            axis.axis('off')
        for axis,(key,title,data) in zip(axes.flat,panels):
            axis.imshow(data,cmap='gray' if data.ndim==2 else None,
                        **({'vmin':0,'vmax':1} if key.endswith('_mask') else {}))
            axis.set_title(title)
        figure.suptitle(heading)
        figure.tight_layout()

    draw([('rgb','RGB original',image), ('truth_mask','Ground truth',truth),
          ('prediction_mask','Predição',prediction), ('errors','TP verde, FP vermelho, FN azul, TN preto',
                                                    error_map(truth,prediction))],
         image_id+' | '+' | '.join(f'{key}={value:.3f}' for key,value in metrics.items() if value is not None))
    draw(stages['panels'], 'Etapas intermediárias')
    plt.show()
