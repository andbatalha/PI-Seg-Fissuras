"""Matplotlib views for binary ground truth and predictions."""
import matplotlib.pyplot as plt
import numpy as np


def error_map(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.shape != prediction.shape: raise ValueError('Dimensões de máscara incompatíveis')
    result=np.zeros((*truth.shape,3),dtype=np.uint8)
    result[(truth==1)&(prediction==1)]=(0,255,0)   # TP green
    result[(truth==0)&(prediction==1)]=(255,0,0)   # FP red
    result[(truth==1)&(prediction==0)]=(0,0,255)   # FN blue
    return result


def show_sample(image_rgb, truth, prediction=None, image_id='', intermediates=None, metrics=None):
    columns=4 if prediction is not None else 2
    extra=[]
    if intermediates:
        if any(intermediates.get(key) is not None for key in ('gaussian','clahe','otsu_mask')):
            ordered=(('grayscale','Grayscale'),('gaussian','Gaussian'),('clahe','CLAHE'),
                     ('otsu_mask','Máscara Otsu'),('contrast_mask','Máscara de contraste'),
                     ('pre_postprocessing_mask','Antes da filtragem por área'))
            for key,label in ordered:
                if intermediates.get(key) is not None: extra.append((label,intermediates[key]))
        else:
            for key in ('preprocessed','pre_postprocessing_mask'):
                if intermediates.get(key) is not None: extra.append((key,intermediates[key]))
    fig,axes=plt.subplots(1,columns+len(extra),figsize=(5*(columns+len(extra)),5))
    axes=np.atleast_1d(axes)
    panels=[('Imagem RGB',image_rgb),('Ground truth',truth)]
    if prediction is not None:
        panels.extend([('Predição',prediction),('Mapa de erros (TP verde, FP vermelho, FN azul)',error_map(truth,prediction))])
    panels.extend((name,value) for name,value in extra)
    for axis,(title,data) in zip(axes,panels):
        binary=data.ndim==2 and np.isin(data,(0,1)).all()
        axis.imshow(data,cmap='gray' if data.ndim==2 else None,
                    vmin=0 if binary else None,vmax=1 if binary else None)
        axis.set_title(title);axis.axis('off')
    title=image_id
    if metrics: title+=' | '+' | '.join(f'{k}={v:.3f}' for k,v in metrics.items() if isinstance(v,(int,float)) and v is not None)
    fig.suptitle(title);fig.tight_layout();plt.show()
