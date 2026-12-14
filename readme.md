# Segmentação clássica de fissuras em concreto

O projeto segmenta fissuras do Cracks-4K em nível de pixel com processamento digital de imagens, sem aprendizado de máquina. A saída é uma máscara binária com fundo (0) e fissura (1). O desenvolvimento, a seleção dos parâmetros, a ablação e a avaliação independente foram concluídos.

## Dataset e protocolo

Coloque o Cracks-4K em `data/Cracks-4K/` com sua estrutura original de imagens e máscaras. A partição usada pelo projeto vem de `data/splits/cracks4k_split.csv`, que preserva os caminhos originais, agrupa exemplos relacionados e registra a nova partição. A seed é 42. O diagnóstico do dataset e a justificativa do agrupamento estão em [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md).

| Partição experimental | Imagens |
|---|---:|
| Treinamento | 5.404 |
| Validação | 1.352 |
| Teste independente | 1.690 |
| **Total** | **8.446** |

O menu e o inspetor operam em treinamento, validação e teste. A avaliação completa usa imagens positivas e negativas, 12 processos e uma thread OpenCV por processo. O IoU global de fissura é calculado a partir dos totais TP, FP e FN da partição. As métricas incluem Precision, Recall, F1, Accuracy, Specificity e FPR. Cada método avaliado gera um checkpoint com configurações, métricas, contagens por imagem, tempos e falhas.

O split agrupa fotografias pelo prefixo temporal até os segundos. Os manifestos confirmam ausência de sobreposição de IDs, caminhos de imagem e grupos entre as três partições. A avaliação independente concluída está em `FINAL_TEST`, com 1.690 imagens por método e 3.380 avaliações. A opção **6 — Estudo de ablação** usa exclusivamente a validação.

## Método da aplicação e referência científica

**Baseline — B00.10, configuração E02.6-11.** Converte para grayscale, suaviza com Gaussian de sigma 6, aplica Otsu para regiões escuras e intersecta o resultado com o contraste estrito abaixo da mediana suavizada menos 35. Mantém componentes de área mínima 4096, com conectividade 8.

**Método proposto — E10.1-B-02.** Usa as mesmas sementes. A histerese aplica os deltas 5 e 15 ao limiar forte, com até 32 passos em conectividade 8. O controle espacial conserva M5 e permite acrescentar pixels de M15 alcançáveis em reconstrução conectada e a até 4 pixels de M5. Se M5 estiver vazia e M15 contiver pixels, M15 segue para a seleção. A seleção aceita componentes inteiros com ao menos 256 pixels de esqueleto Zhang ou suporte do diferencial mediano ≥25%. A evidência mediana usa grayscale sem suavização adicional, janela 255, Otsu nos valores diferenciais acima da média, área mínima 4096 e conectividade 8.

## Resultados finais

| Método | IoU treinamento | IoU validação | IoU teste |
|---|---:|---:|---:|
| Baseline original, B00.10 | 56,942612% | — | — |
| Baseline otimizada, E02.6-11 | 65,256081% | 63,845011% | 66,928576% |
| Método proposto, E10.1-B-02 | 67,412144% | 65,650739% | 67,972488% |

O artefato `B00-CONSOLIDATED` registra 56,942612% para a baseline original, com sigma 2, contraste 25 e área 262. No teste, o método proposto ganhou **1,043912 p.p. de IoU** e **6,809396 p.p. de Recall**, com queda de **5,932410 p.p. de Precision** frente à baseline otimizada.

Na validação, E10.1-B-02 foi escolhido pelo maior IoU entre os finalistas e pela menor complexidade. O histórico experimental está na branch `cracks-4k-aggressive`, revisão `ae24345`. Consulte a [metodologia](docs/METHODOLOGY.md) e os [resultados detalhados](docs/FINAL_RESULTS.md), incluindo matrizes de confusão e ablação.

## Instalação e execução

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
python run_inspector.py
```

O menu oferece **1 — Informações do dataset**, **2 — Segmentar uma partição** e **0 — Sair**. Na opção 2, escolha treinamento, validação ou teste. A aplicação usa E10.1-B-02 e grava `configuration.json`, `metrics.json`, `per_image.csv` e os PNGs em `results/segmentation/{train,val,test}/`. O CSV relaciona o ID à imagem, à anotação e ao PNG por caminhos explícitos. Uma execução com falhas fica marcada como incompleta. A substituição pede confirmação e conserva a saída anterior em um diretório oculto. Os relatórios finais são publicados após o processamento da partição.

O inspetor carrega as predições salvas, permite buscar por ID, filtrar por categoria e ordenar pelas métricas. A opção de etapas intermediárias recalcula apenas a imagem selecionada com o mesmo pipeline.

| Componente | Responsabilidade |
|---|---|
| `src/dataset/` | Leitura da divisão persistida, imagens e máscaras |
| `src/preprocessing.py`, `src/segmentation.py` | Geração das sementes e segmentação E10.1-B-02 |
| `src/experiment_runner.py`, `src/evaluation.py`, `src/results.py` | Avaliação paralela, métricas e exportação |
| `src/inspector_app.py`, `src/visualize_sample.py` | Inspeção e visualização individual |
| `tools/check_final_regression.py` | Comparação com o código experimental extraído em diretório temporário |

A ablação concluída está em `FINAL_ABLATION`. A0 e A6 vêm de avaliações anteriores, A1–A3 foram reconstruídos a partir das contagens individuais e A4/A5 foram processados em conjunto. A versão científica consolidada, com a execução da ablação, a avaliação da baseline e a documentação final, está preservada no commit `335256d`. O inspetor operacional consulta somente `results/segmentation/`.

Preserve separadamente `data/Cracks-4K/` ou o ZIP e os artefatos de `results/cracks4k/`, que são ignorados pelo Git. Isso inclui os manifestos, métricas e CSVs individuais das execuções finais, além dos diagnósticos e registros históricos. O split está versionado. As versões exatas dos pacotes estão em [requirements.txt](requirements.txt). O manifesto de FINAL_TEST registra OpenCV 5.0.0 e scikit-image 0.26.0.

Para repetir a regressão com o dataset e os artefatos históricos locais, execute `python -B -m tools.check_final_regression`. O teste operacional compara 10 imagens de validação com as máscaras de E10.1-B-02 em `ae24345`, verifica os PNGs, as contagens, as etapas comuns, o pool de 12 workers, o menu e o inspetor.

Fissuras finas podem desaparecer na geração das sementes. O contraste e a evidência mediana podem incorporar manchas e texturas. O raio de expansão e os critérios por componente foram congelados com base no desenvolvimento do Cracks-4K. O desempenho em outros conjuntos ainda precisa de avaliação.
