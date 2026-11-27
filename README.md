# Estudos — *Data Analytics with Spark Using Python* (Jeffrey Aven) · trilha prática

> **A melhor forma de estudar um livro técnico é ler e praticar ao mesmo tempo.**
> Aqui a prática vem primeiro. Cada capítulo é uma **missão** curta: você lê só o essencial e escreve PySpark.

O livro ensina o Spark pelo Python: os fundamentos de big data e MapReduce, a arquitetura e os RDDs, a otimização do Spark Core, o Spark SQL, o streaming e o MLlib. Os tópicos de *Big Data Analytics: A Hands-On Approach* (Bahga e Madisetti), como a arquitetura em camadas e a comparação de ferramentas, entram nas missões 1 e 7. Os dados são 2 milhões de vendas fictícias de uma rede de supermercados, gerados na hora.

## A trilha (37 passos)

| Cap. | Missão | Você constrói |
|---|---|---|
| 1 | Big data e MapReduce | map/filter/reduce em Python puro, MapReduce de contagem, o mesmo no Spark |
| 2 | Arquitetura e RDDs | SparkSession, partições, transformações × ações, DAG, `reduceByKey` × `groupByKey` |
| 3 | Spark Core avançado | broadcast e acumuladores, particionamento, cache e persistência medidos |
| 4 | Spark SQL e DataFrames | leitura de Parquet/CSV, joins, janelas, SQL × DataFrame, `explain()` |
| 5 | Streaming | micro-lotes de sensores de freezers, janelas, atrasos e alertas |
| 6 | MLlib | pipeline com classificação (AUC 0,98), k-means de lojas, recomendação ALS |
| 7 | Projeto em camadas | bronze, prata e ouro, qualidade de dados, Spark × pandas |

## Requisitos (Windows)

- **Python 3.11** (o worker do PySpark 3.5 cai com o 3.12 no Windows).
- **Java 17 de 64 bits**: `winget install Microsoft.OpenJDK.17 --scope user`. O `comum/dados.py` acha o JDK sozinho.
- Sem `winutils.exe`: as gravações passam pelo pandas e o streaming é feito em micro-lotes.

## Como usar

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-estudos.txt
.venv\Scripts\python.exe ferramentas\testar_cadernos.py   # opcional: roda o gabarito (0 erros)
```

Abra `praticar/cap01_*.ipynb` no VS Code e escolha o kernel `.venv`. O [Guia de Estudos (PDF)](Guia_de_Estudos.pdf) mostra o mapa e a rotina.

## Direitos autorais

Os livros **não** estão neste repositório. Use a sua própria cópia.
As missões, os cadernos, os dados fictícios, os scripts e o guia são autorais, sob licença [MIT](LICENSE).
