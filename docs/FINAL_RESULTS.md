# Resultados finais do Cracks-4K

As porcentagens das tabelas foram calculadas a partir dos valores numéricos dos artefatos e são exibidas com seis casas decimais. Os deltas em pontos percentuais (p.p.) são calculados antes do arredondamento. IoU é global para a classe fissura, salvo indicação de subconjunto.

## Treinamento, seleção e teste

| Método | IoU treino | IoU validação | IoU teste |
|---|---:|---:|---:|
| Baseline original B00.10 | 56,942612% | — | — |
| Baseline otimizada B00.10/E02.6-11 | 65,256081% | 63,845011% | 66,928576% |
| Método proposto E10.1-B-02 | 67,412144% | 65,650739% | 67,972488% |

O treino vem de `B00-CONSOLIDATED`, `E02.6` (E02.6-11) e `E10.1` (E10.1-B-02). A configuração original e a otimizada têm o mesmo identificador de algoritmo B00.10, mas parâmetros diferentes. O valor apresentado como 56,940% no resumo do projeto corresponde a 56,942612% no artefato original. Os valores da validação vêm de `FINAL_BASELINE_VALIDATION` e `FINAL_VALIDATION`. O teste vem de `FINAL_TEST`.

| Finalista em FINAL_VALIDATION | IoU validação |
|---|---:|
| E10.1-B-02 | 65,650739% |
| E11-A-01 | 65,621542% |
| E11-A-04 | 65,416747% |

E10.1-B-02 foi escolhido na validação pelo maior IoU e pela menor complexidade entre os finalistas. A diferença para o segundo colocado foi de 0,029198 p.p. `FINAL_VALIDATION_REGRESSION` confirma as mesmas contagens de validação dos dois métodos finais. Seu campo interno run_id ainda é FINAL_TEST, mas a partição registrada é val e os 1.352 IDs de cada método pertencem à validação. Esse diretório não é o teste independente.

## Teste independente

| Métrica | Baseline otimizada | Método proposto | Proposto − baseline (p.p.) |
|---|---:|---:|---:|
| IoU Crack | 66,928576% | 67,972488% | +1,043912 |
| F1 | 80,188279% | 80,932882% | +0,744603 |
| Precision | 85,632800% | 79,700390% | −5,932410 |
| Recall | 75,394695% | 82,204091% | +6,809396 |
| Accuracy | 96,946503% | 96,825327% | −0,121175 |
| Specificity | 98,870652% | 98,130714% | −0,739938 |
| FPR | 1,129348% | 1,869286% | +0,739938 |

### Matrizes de confusão

| Método | Classe real | Predito fundo | Predita fissura |
|---|---|---:|---:|
| Baseline otimizada | Fundo | 402.118.841 TN | 4.593.195 FP |
| Baseline otimizada | Fissura | 8.934.512 FN | 27.376.812 TP |
| Método proposto | Fundo | 399.109.425 TN | 7.602.611 FP |
| Método proposto | Fissura | 6.461.930 FN | 29.849.394 TP |

O proposto recuperou 2.472.582 pixels de fissura e acrescentou 3.009.416 falsos positivos em relação à baseline, em diferenças líquidas de contagem. O ganho de Recall elevou IoU e F1, enquanto Precision, Accuracy e Specificity caíram.

### Positivas e negativas

| Indicador | Baseline otimizada | Método proposto |
|---|---:|---:|
| IoU global nas 845 imagens positivas | 67,774725% | 69,006748% |
| FP nas positivas | 4.082.513 | 6.944.437 |
| Positivas com predição vazia | 0 | 0 |
| FP nas 845 imagens negativas | 510.682 | 658.174 |
| FPR nas negativas | 0,230544% | 0,297128% |
| Negativas com predição vazia | 813 | 815 |

A maior parte do aumento de FP ocorreu em imagens positivas. Nas negativas, o proposto deixou duas imagens a mais completamente vazias, mas registrou mais FP em pixels no total. A frequência de imagens com falsas detecções e a área dessas detecções são medidas distintas. Recall de fissura no subconjunto negativo é indefinido, pois não há pixels reais de fissura.

## Ablação na validação

| ID | Máscara ou critério | Origem | IoU | Precision | Recall |
|---|---|---|---:|---:|---:|
| A0 | Baseline otimizada | Recuperada | 63,845011% | 86,877264% | 70,659195% |
| A1 | Histerese conservadora M5 | Reconstruída | 64,642965% | 84,319396% | 73,475817% |
| A2 | Histerese permissiva M15 | Reconstruída | 64,712615% | 78,350147% | 78,803948% |
| A3 | Expansão espacial controlada | Reconstruída | 65,237784% | 80,572439% | 77,415269% |
| A4 | A3 com seleção só pelo esqueleto | Nova execução | 65,493606% | 81,480942% | 76,947596% |
| A5 | A3 com seleção só pelo suporte mediano | Nova execução | 62,856518% | 82,278400% | 72,698769% |
| A6 | A3 com seleção pelo operador OU | Recuperada | 65,650739% | 81,314433% | 77,314519% |

A0 e A6 foram recuperadas de `FINAL_BASELINE_VALIDATION` e `FINAL_VALIDATION`. A1–A3 foram reconstruídas matematicamente das contagens intermediárias por imagem. A4 e A5 foram obtidas em uma passagem compartilhada pelas 1.352 imagens. A ablação não atribui tempos de execução individuais às máscaras reconstruídas.

- A1 ganha 0,797954 p.p. de IoU sobre A0. A2 ganha 0,069651 p.p. sobre A1, com aumento de Recall e queda de Precision. M5 e M15 são reconstruções alternativas das mesmas sementes.
- A3 combina as duas máscaras com a restrição espacial. Frente a A2, o IoU sobe 0,525169 p.p., com Precision maior e Recall menor.
- A4 e A5 são seleções alternativas da mesma máscara A3. A4 eleva o IoU em 0,255822 p.p. A5 reduz o IoU em 2,381266 p.p., com uma perda mais forte de Recall.
- A6 une os componentes aceitos pelos dois critérios. Ganha 0,412955 p.p. sobre A3 e 0,157133 p.p. sobre A4. O suporte mediano foi mais útil como critério complementar do que isolado neste protocolo.

## Protocolo, integridade e limites

Os cinco diretórios finais foram conferidos pelos arquivos configuration.json, metrics.json e per_image.csv. Os IDs e categorias dos CSVs correspondem ao split registrado nos manifestos. As somas individuais reproduzem as matrizes de confusão agregadas. FINAL_TEST está na partição test e registra 1.690 imagens por método, 845 positivas e 845 negativas, sem falhas de processamento. A avaliação usou seed 42, 12 workers e uma thread OpenCV por worker. O agrupamento por prefixo temporal até os segundos foi verificado nos manifestos. Não houve interseção entre treino, validação e teste por ID, caminho de imagem ou grupo.

As conclusões são específicas do Cracks-4K e das anotações disponíveis. O agrupamento temporal é uma aproximação de aquisição compartilhada. Fissuras finas podem faltar nas sementes, enquanto manchas e texturas escuras podem ser incorporadas durante a expansão. A diferença entre finalistas na validação é pequena e o protocolo não estima significância estatística nem transferência para outros datasets.

Os artefatos originais ficam em `results/cracks4k/experiments/` e precisam ser preservados separadamente do Git, assim como `data/Cracks-4K/` ou seu ZIP. O CSV `data/splits/cracks4k_split.csv` é versionado. Consulte o [README](../readme.md) e a [metodologia](METHODOLOGY.md) para dependências, parâmetros e execução.
