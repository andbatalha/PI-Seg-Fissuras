# Segmentação de fissuras em concreto

Projeto acadêmico de processamento digital de imagens para estudar a identificação de fissuras em fotografias de superfícies de concreto. O escopo atual concentra-se em segmentação binária no nível de pixel: Background (0) e Crack (1).

## Objetivo

Preparar uma base reprodutível para desenvolver e avaliar métodos de segmentação de fissuras. A prioridade inicial é o processamento digital de imagens clássico. Métodos tradicionais de aprendizado de máquina poderão ser considerados posteriormente. Deep Learning e superpixels não fazem parte do escopo inicial.

O Cracks-4K fornece fotografias e anotações para diagnóstico e avaliação. A divisão experimental agrupada já está persistida; o pipeline de segmentação ainda está em desenvolvimento. O código legado de treinamento e predição continua no repositório, mas permanece associado ao BFDD e não foi adaptado ao novo escopo.

## Dataset e divisão

O Cracks-4K contém 8.446 fotografias RGB de 512 × 512: 4.223 positivas e 4.223 negativas, além de 4.223 máscaras binárias. As imagens negativas recebem ground truth vazio em memória. A máscara branca corresponde à fissura.

A divisão experimental agrupa imagens pelo prefixo do nome até os segundos, com seed 42 e proporções desejadas de 64%/16%/20%. Cada grupo fica em uma única partição; os 11 grupos reservados de experimentos exploratórios ficam no treinamento.

| Partição | Positivas | Negativas | Total | Percentual |
|---|---:|---:|---:|---:|
| Treinamento | 2.702 | 2.702 | 5.404 | 63,98% |
| Validação | 676 | 676 | 1.352 | 16,01% |
| Teste | 845 | 845 | 1.690 | 20,01% |

O arquivo `data/splits/cracks4k_split.csv` registra o protocolo experimental e deve ser preservado para manter comparáveis futuras execuções. A caracterização, limitações e estatísticas detalhadas estão em [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md).

## Tecnologias

O projeto usa Python, OpenCV, NumPy, Pillow e Matplotlib. O arquivo `requirements.txt` também contém dependências mantidas pelo trabalho legado.

## Estrutura do repositório

```text
PI-Seg-Fissuras/
├── data/
│   ├── Cracks-4K/                    # dataset local, fora do Git
│   └── splits/cracks4k_split.csv     # protocolo experimental versionável
├── results/cracks4k/dataset_analysis/ # inventário, estatísticas e painéis locais
├── src/
│   ├── dataset/                      # classes, índice, leitura, máscaras e divisão
│   ├── inspect_dataset.py             # diagnóstico do Cracks-4K
│   ├── preprocessing.py               # código legado de pré-processamento
│   ├── features.py                    # características por pixel do fluxo legado
│   ├── training.py                    # treinamento legado com Random Forest
│   ├── prediction.py                  # inferência legada
│   ├── evaluation.py                  # métricas do fluxo legado
│   ├── visualize_sample.py            # visualização legada BFDD
│   └── tests/                          # scripts legados de verificação/experimentos
├── main.py                             # menu legado BFDD
├── requirements.txt
├── DATASET_ANALYSIS.md
└── readme.md
```

O dataset e resultados locais são excluídos do Git. A divisão CSV é mantida sob controle de versão como protocolo do experimento.

## Configuração do ambiente

No PowerShell, a partir da raiz do projeto:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Comandos disponíveis

Diagnóstico completo do dataset (gera inventário, estatísticas e painéis):

```powershell
python src/inspect_dataset.py
```

Preparação e revisão da divisão agrupada (solicita confirmação antes de persistir):

```powershell
python -m src.dataset.split
```

O menu `python main.py` e os scripts de `src/tests/` pertencem ao fluxo BFDD legado. Eles não representam um pipeline Cracks-4K pronto para segmentação.

## Estado e próximas etapas

O dataset foi diagnosticado, as máscaras e seus pareamentos foram verificados e o protocolo de divisão agrupada foi persistido. A divisão evita que prefixos de grupo conhecidos atravessem partições, mas esses prefixos são apenas uma aproximação de possíveis grupos de aquisição; não comprovam independência entre cenas.

O próximo trabalho é implementar e comparar métodos clássicos de segmentação usando a divisão persistida, visualizar previsões junto às referências e registrar os resultados sem usar o conjunto de teste para escolher métodos ou parâmetros. Os módulos BFDD de Machine Learning precisam de adaptação própria antes de serem usados com Cracks-4K.
