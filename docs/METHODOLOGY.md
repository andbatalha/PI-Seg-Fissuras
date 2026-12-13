# Metodologia de segmentação

O Cracks-4K fornece fotografias RGB de superfícies de concreto. Os dois métodos recebem uma imagem RGB de 8 bits e devolvem uma máscara em que 1 indica fissura e 0 indica fundo. Em imagens negativas, a referência é uma máscara vazia. As anotações entram na avaliação, nunca na inferência. O pipeline é inteiramente clássico, sem aprendizado de máquina.

## 1. Baseline otimizada e sementes

1. **Escala de cinza.** A conversão RGB para cinza do OpenCV produz a imagem de intensidade I, com valores inteiros de 0 a 255.
2. **Suavização gaussiana.** Aplica-se uma Gaussiana isotrópica de desvio padrão σ = 6 pixels, com tamanho de janela determinado pelo OpenCV e seu tratamento padrão de borda. A imagem suavizada G permanece em 8 bits.
3. **Otsu escuro.** Otsu escolhe um limiar t que maximiza a variância entre duas classes de intensidade no histograma. A polaridade é invertida para que G ≤ t identifique os pixels escuros.
4. **Contraste global.** Calcula-se T = mediana(G) − 35. A candidata é a interseção de G ≤ t com G < T. A desigualdade do contraste é estrita e usa valores com sinal, inclusive quando T é negativo.
5. **Filtro de área.** Rotulam-se os componentes em vizinhança 8 e preservam-se integralmente aqueles com pelo menos 4.096 pixels. O resultado S é a saída da baseline otimizada **B00.10/E02.6-11** e a semente do método proposto. A baseline original B00.10 usava σ = 2, offset 25 e área 262.

## 2. Histereses alternativas M5 e M15

Em **E10.1-B-02**, o limiar forte inteiro é L = min(t, ⌈T⌉ − 1). O termo ⌈T⌉ − 1 preserva a comparação estrita original em uma escala discreta. Cada histerese usa o mesmo marcador S e um suporte Wδ = S ∪ {G ≤ L + δ}, com δ igual a 5 ou 15. O cálculo de M15 começa em S, assim como o de M5.

A reconstrução limitada parte de R₀ = S e calcula Rᵢ₊₁ = dilatação₃ₓ₃(Rᵢ) ∩ Wδ. A dilatação usa uma vizinhança quadrada com conectividade 8 e a convenção padrão de borda do OpenCV. O processo para na estabilidade ou após 32 passos. Sementes vazias geram reconstruções vazias. O suporte permissivo contém o conservador, e o pipeline verifica M5 ⊆ M15.

## 3. Expansão espacial controlada

Calcula-se Q = M15 ∖ M5. Para cada pixel de Q, a transformada euclidiana precisa fornece a distância ao pixel de M5 mais próximo. O suporte permitido é M5 unido aos pixels de Q cuja distância é ≤ 4 pixels. Preservam-se os componentes em conectividade 8 desse suporte que interceptam M5. Isso equivale à reconstrução até a estabilidade. Proximidade isolada é insuficiente para incorporar um pixel.

Se Q estiver vazio, a saída intermediária é M5. O código preserva M15 como fallback caso M5 esteja vazia e Q contenha pixels. Na construção usual, ambas usam S e iniciam vazias quando S está vazia.

## 4. Evidência por diferencial mediano

Aplica-se à escala de cinza original I um filtro mediano de janela 255 × 255, com replicação de borda pelo OpenCV. O ramo de detalhe tem sigma 0. Se B representa o fundo mediano estimado, calcula-se Δ = max(B − I, 0), usando subtração com sinal antes de retornar a 8 bits. A resposta é positiva nas regiões mais escuras que o fundo local estimado.

O limiar Otsu é estimado somente com os valores de Δ acima da média de Δ na imagem. O histograma inteiro seleciona o primeiro limiar em caso de empate na pontuação. A máscara candidata aplica Δ > tₘ a toda a imagem, onde tₘ é o limiar estimado nessa amostra. Se a amostra for vazia ou tiver um único nível, a candidata fica vazia. Preservam-se somente componentes em conectividade 8 de área ≥ 4.096 pixels, formando a evidência D.

## 5. Seleção final de componentes

Rotula-se a máscara intermediária em conectividade 8. A esqueletização de Zhang reduz a máscara a traços centrais. Para cada componente C, contam-se os pixels do esqueleto com o mesmo rótulo e calcula-se o suporte mediano |C ∩ D| / |C|. O componente inteiro permanece quando sua contagem de esqueleto é **≥ 256 pixels ou** seu suporte mediano é **≥ 25%**.

A saída mantém a geometria dos componentes aceitos. O esqueleto funciona como critério de seleção e não substitui a máscara. Sua contagem de pixels não é comprimento físico nem comprimento geodésico. O pipeline termina nessa seleção.

## 6. Métricas

As matrizes de confusão são calculadas em nível de pixel. Para a classe fissura, IoU = TP/(TP+FP+FN), Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN), Accuracy = (TP+TN)/(TP+TN+FP+FN), Specificity = TN/(TN+FP) e FPR = FP/(TN+FP). Os indicadores globais dividem contagens acumuladas, e uma fração com denominador zero é indefinida.

As etapas foram conferidas em [segmentação](../src/segmentation.py), [pré-processamento](../src/preprocessing.py) e [avaliação](../src/evaluation.py). Consulte [resultados finais](FINAL_RESULTS.md) e a [análise do dataset](../DATASET_ANALYSIS.md).
