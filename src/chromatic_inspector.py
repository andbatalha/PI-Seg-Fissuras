"""Streamlit view of the selected prediction's color characteristics."""
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from .chromatic_diagnostics import SPACES, channels, describe, seed_masks, signature_maps


def show_chromatic(inspected):
    image = inspected['image']
    truth, prediction = inspected['truth'] != 0, inspected['prediction'] != 0
    color = channels(image)
    regions = {'TP': truth & prediction, 'FP': ~truth & prediction,
               'FN': truth & ~prediction, 'TN': ~truth & ~prediction}
    seeds, fallback = seed_masks(truth, prediction)
    feature = st.selectbox('Canal', list(color), key='chroma_channel')
    limits = {'H': (0, 360), 'L*': (0, 100), 'a*': (-128, 127), 'b*': (-128, 127),
              'chroma': (0, 182)}
    lo, hi = limits.get(feature, (0, 1) if feature in ('S', 'V', 'r', 'g', 'b', 'S_HSI') else (0, 255))
    left, right = st.columns(2)
    left.image(image, caption='RGB original')
    fig, ax = plt.subplots()
    view = ax.imshow(color[feature], vmin=lo, vmax=hi, cmap='hsv' if feature == 'H' else 'viridis')
    fig.colorbar(view, ax=ax, label=feature)
    ax.axis('off')
    right.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'} if feature == 'H' else None)
    statistics = []
    for region in regions:
        values = color[feature][regions[region]]
        values = values[np.isfinite(values)]
        statistics.append({'Categoria': region, **describe(values, feature == 'H')})
        if not values.size:
            reason = 'categoria vazia' if not regions[region].any() else 'canal sem valores válidos'
            st.caption(f'{region}: {reason}.')
        if values.size:
            if feature == 'H':
                counts, edges = np.histogram(np.deg2rad(values), bins=36, range=(0, 2*np.pi))
                ax.bar(edges[:-1], counts/counts.sum(), width=edges[1]-edges[0], alpha=0.35, label=region)
            else:
                ax.hist(values, bins=40, range=(lo, hi), weights=np.full(values.size, 1/values.size),
                        histtype='step', label=region)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(statistics)
    space = st.selectbox('Representação da assinatura', list(SPACES), key='chroma_space')
    variant = st.selectbox('Mapa de distância', list(seeds), key='chroma_variant')
    maps = {}
    signatures = []
    for name, mask in seeds.items():
        center, mad, maps[name] = signature_maps(color, mask, space)
        signatures.append({'Assinatura':name, 'Pixels':int(mask.sum()), 'Medianas':center, 'MAD':mad,
                           'Situação':'Disponível' if center is not None else 'Sem sementes'})
    st.dataframe(signatures)
    if fallback:
        st.caption('A erosão eliminou as sementes. A assinatura erodida usa a predição original.')
    distance = maps[variant]
    if distance is None:
        st.info('Assinatura indisponível para a máscara de sementes vazia.')
        return
    threshold = st.number_input('Distância máxima (nas unidades da representação)', min_value=0.0,
                                value=float(np.median(distance)), key='chroma_distance')
    fig, ax = plt.subplots()
    view = ax.imshow(distance, vmin=0, cmap='magma')
    fig.colorbar(view, ax=ax, label=space)
    ax.axis('off')
    left, right = st.columns(2)
    left.pyplot(fig)
    plt.close(fig)
    right.image((distance <= threshold).astype(np.uint8)*255, caption='Pixels dentro da distância escolhida')
