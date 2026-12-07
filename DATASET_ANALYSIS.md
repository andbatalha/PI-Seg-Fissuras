# Diagnóstico do dataset Cracks-4K

Este documento registra a caracterização dos dados e o protocolo experimental adotado na branch `cracks-4k`. As contagens e estatísticas abaixo vêm de `results/cracks4k/dataset_analysis/statistics.json`, `split_statistics.json` e `data/splits/cracks4k_split.csv`.

## Caracterização do dataset

O Cracks-4K é um conjunto anotado de fissuras em superfícies de concreto. A página que o distribui o descreve como imagens de concreto de 512 × 512 pixels, com fissuras médias e grandes. A página apresenta como referência geral dos conjuntos de segmentação a tese de Preetham Aghalaya Manjunatha, *Vision-Based and Data-Driven Analytical and Experimental Studies into Condition Assessment and Change Detection of Evolving Civil, Mechanical and Aerospace Infrastructures*, University of Southern California, 2021. A página do conjunto e sua citação estão no [repositório de datasets de segmentação de fissuras](https://github.com/preethamam/Cracks-Semantic-Segmentation-Datasets).

A cópia local ocupa 337.277.154 bytes (aproximadamente 321,65 MiB) e contém 12.669 arquivos: 8.446 fotografias JPEG, 4.223 máscaras PNG e nenhum arquivo auxiliar. As fotografias são RGB de 8 bits, resolução 512 × 512. As máscaras são PNG de 1 bit. Ao carregá-las em escala de cinza, os valores observados são 0 e 255; a inspeção visual das amostras de treino confirmou que branco representa fissura.

```text
data/Cracks-4K/
├── Cracks/{train,val,test}/       # imagens positivas
├── Noncracks/{train,val,test}/    # imagens negativas
└── Pixel Labels/{train,val,test}/ # máscaras das imagens positivas
```

O projeto adota Background=0 e Crack=1. O carregador converte os pixels não nulos da máscara em 1, produzindo ground truth `uint8` binária. Imagens da pasta `Noncracks` recebem uma máscara vazia em memória; não é criado ou alterado arquivo original. Imagem positiva sem máscara é considerada erro.

## Distribuição original

| Partição original | Positivas | Negativas | Fotografias | Máscaras |
|---|---:|---:|---:|---:|
| Treino | 2.956 | 2.956 | 5.912 | 2.956 |
| Validação | 422 | 422 | 844 | 422 |
| Teste | 845 | 845 | 1.690 | 845 |
| **Total** | **4.223** | **4.223** | **8.446** | **4.223** |

As partições originais têm equilíbrio de 50% de imagens positivas e 50% negativas. A distribuição por pixel é diferente: pixels de fissura são minoria.

| Partição | Pixels Background | Pixels Crack | Total de pixels | Proporção de fissura | Fissura nas imagens positivas |
|---|---:|---:|---:|---:|---:|
| Treino | 1.417.186.889 | 132.608.439 | 1.549.795.328 | 8,5565% | 17,1130% |
| Validação | 202.251.300 | 18.998.236 | 221.249.536 | 8,5868% | 17,1736% |
| Teste | 404.528.667 | 38.494.693 | 443.023.360 | 8,6891% | 17,3782% |
| **Total** | **2.023.966.856** | **190.101.368** | **2.214.068.224** | **8,5861%** | **17,1721%** |

Nas 2.956 imagens positivas do treino original, a ocupação de fissura (fração de pixels da imagem) tem média de 17,1130%, mediana de 15,2298%, desvio-padrão populacional de 7,5615 pontos percentuais, mínimo de 3,7106% e máximo de 82,1049%.

| Percentil | Ocupação |
|---:|---:|
| 5 | 8,5878% |
| 25 | 11,7404% |
| 75 | 20,8766% |
| 95 | 30,0874% |

## Integridade dos dados

O diagnóstico encontrou uma correspondência única entre cada fotografia positiva e sua máscara, pelo nome-base e pela partição. Negativos não possuem máscaras associadas; essa ausência é consistente com a organização explícita em `Noncracks`.

Todas as 8.446 fotografias e 4.223 máscaras foram decodificadas. As fotografias têm modo RGB, JPEG e resolução 512 × 512; as máscaras são PNG binário de 1 bit com a mesma resolução. Não foram encontrados arquivos inválidos ou avisos de decodificação, dimensões incompatíveis, valores inesperados, máscaras vazias ou preenchidas, positivos sem máscara, negativos com máscara, órfãos ou identificadores ambíguos.

Também não foram identificados nomes-base duplicados, arquivos fotográficos idênticos por SHA-256 nem imagens idênticas após decodificação dos pixels. Essa verificação detecta duplicatas exatas; não mede similaridade visual entre imagens diferentes.

## Investigação dos grupos de aquisição

Os nomes das imagens seguem o padrão `AAAA_MM_DD_HH_MM_SS_sufixo.ext`. Para reduzir o risco de distribuir imagens possivelmente relacionadas entre conjuntos, o projeto define um possível grupo pelo prefixo até os segundos (`AAAA_MM_DD_HH_MM_SS`) e ignora o sufixo para agrupamento.

Esse critério identificou 3.753 possíveis grupos. Há 2.854 grupos de uma imagem e os restantes têm múltiplas imagens, com até 29 integrantes. Na divisão original, **551 grupos aparecem em mais de uma partição**, abrangendo 4.860 imagens. Desses, 192 estão presentes em treino, validação e teste.

O prefixo sugere um horário compartilhado, mas não comprova que as imagens pertençam à mesma sessão, fachada ou fotografia fonte. Ainda assim, a presença de grupos comuns entre as partições originais pode permitir dependência entre amostras e inflar a avaliação. Por isso, foi criada uma divisão experimental que mantém cada prefixo inteiro em uma única partição. O agrupamento é uma aproximação conservadora, não uma afirmação de independência real.

## Nova divisão experimental

A divisão persistida em `data/splits/cracks4k_split.csv` usa seed 42, agrupa pelo prefixo até os segundos e busca proporções de 64%/16%/20%, mantendo equilíbrio entre imagens positivas e negativas. A integridade dos grupos tem prioridade sobre contagens exatas. Os 11 grupos usados em experimentos exploratórios foram reservados no treinamento.

| Partição | Positivas | Negativas | Total | Grupos | Pixels de fissura |
|---|---:|---:|---:|---:|---:|
| Treinamento | 2.702 | 2.702 | 5.404 | 2.750 | 8,7150% |
| Validação | 676 | 676 | 1.352 | 421 | 8,5581% |
| Teste | 845 | 845 | 1.690 | 582 | 8,1963% |
| **Total** | **4.223** | **4.223** | **8.446** | **3.753** | **8,5861%** |

Os 3.753 grupos pertencem integralmente a uma partição; não há interseção entre partições. A verificação de integridade confirma cobertura e unicidade das fotografias, grupos exploratórios no treino, caminhos existentes e compatibilidade de dimensões e máscaras em uma pequena amostra positiva e negativa. O resumo registra as quantidades e a proporção de pixels de fissura por partição.

O treinamento será usado para desenvolver métodos; a validação, para comparar configurações durante o desenvolvimento; o teste fica reservado à avaliação final. Os dados do teste não devem orientar seleção de algoritmos ou parâmetros.

O CSV preserva os caminhos originais e registra ID, caminho da imagem, caminho de máscara quando aplicável, categoria, grupo, partição original e nova partição. Ele é o protocolo versionável usado por etapas futuras e não deve ser regenerado casualmente: alterações mudam a composição experimental e prejudicam comparações reproduzíveis. O JSON de divisão é um resumo derivado. O inventário e as estatísticas completas do diagnóstico permanecem preservados em `results/cracks4k/dataset_analysis/`.

## Reprodutibilidade

Execute a partir da raiz do repositório, em ambiente com as dependências instaladas:

```powershell
python src/inspect_dataset.py
python -m src.dataset.split
```

O diagnóstico gera `inventory.csv`, `statistics.json` e os painéis de amostras em `results/cracks4k/dataset_analysis/`. O script de divisão lê o inventário existente, imprime verificações e estatísticas e solicita confirmação antes de criar ou sobrescrever `data/splits/cracks4k_split.csv` e `results/cracks4k/dataset_analysis/split_statistics.json`. A divisão persistida deve ser mantida junto ao projeto para que os mesmos exemplos continuem em cada partição.
