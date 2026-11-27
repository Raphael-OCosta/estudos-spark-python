TITULO = "Big data, MapReduce e programação funcional"
MISSAO = (
    "Você entrou no time de dados da **rede de supermercados Pampa**, com 12 lojas e 2 milhões de vendas por ano. "
    "Antes do Spark, as ideias que o tornam possível:\n"
    "- **programação funcional** (`map`, `filter`, `reduce`, funções sem efeito colateral);\n"
    "- o modelo **MapReduce** do Hadoop, que você vai escrever à mão;\n"
    "- os primeiros passos com a `SparkSession` e o `SparkContext`.\n\n"
    "No fim, você conta palavras de três jeitos e entende por que o terceiro escala para um cluster."
)
ENTREGA = "o módulo `PKG/mapreduce.py` (map, shuffle e reduce simulados, com contagem de palavras) e a mesma contagem em RDD do Spark."
LEITURA = [("Introduction to Big Data, Distributed Computing, and Hadoop", 20), ("Introduction to Apache Spark", 28),
           ("Functional Programming Using Python", 32)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "**Big data** é quando os dados não cabem numa máquina, ou não são processados a tempo nela. A solução é "
     "**dividir** os dados entre muitas máquinas e **levar o código até eles**. O MapReduce tem três fases:\n"
     "1. **map**: cada pedaço vira pares (chave, valor);\n"
     "2. **shuffle**: os pares com a mesma chave vão para o mesmo lugar;\n"
     "3. **reduce**: cada chave é resumida.\n\n"
     "O Spark faz isso **em memória**, com uma API funcional, e por isso é muito mais rápido que o Hadoop clássico."),

    ("tarefa",
     "**Funcional em Python puro.** Com a lista de preços `[12.5, 3.9, 45.0, 8.75, 120.0]`:\n"
     "- aplique 10% de desconto com `map`;\n"
     "- fique só com os acima de R$ 10 com `filter`;\n"
     "- some com `functools.reduce`.\n\n"
     "Faça o mesmo com uma compreensão de lista e compare.",
     r'''from functools import reduce
precos = [12.5, 3.9, 45.0, 8.75, 120.0]
total = reduce(lambda a, b: a + b, filter(lambda p: p > 10, map(lambda p: p * .9, precos)))
print(round(total, 2), "| compreensão:", round(sum(p * .9 for p in precos if p * .9 > 10), 2))'''),

    ("arquivo",
     "**MapReduce à mão.** Crie `mapreduce.py` com:\n"
     "- `mapear(linhas, f)`: aplica `f` em cada linha e junta todos os pares;\n"
     "- `embaralhar(pares)`: agrupa os valores por chave (dict de listas);\n"
     "- `reduzir(grupos, g)`: aplica `g` à lista de cada chave;\n"
     "- `contar_palavras(linhas)`: usa as três funções.",
     "mapreduce.py",
     r'''"""MapReduce simulado em uma máquina: map, shuffle e reduce."""
from collections import defaultdict


def mapear(linhas, f):
    return [par for linha in linhas for par in f(linha)]


def embaralhar(pares):
    grupos = defaultdict(list)
    for chave, valor in pares:
        grupos[chave].append(valor)
    return dict(grupos)


def reduzir(grupos, g):
    return {chave: g(valores) for chave, valores in grupos.items()}


def contar_palavras(linhas):
    pares = mapear(linhas, lambda linha: [(p, 1) for p in linha.split()])
    return reduzir(embaralhar(pares), sum)'''),

    ("tarefa",
     "**Conte as palavras das ofertas** (`TEXTO_OFERTAS`) com o seu MapReduce e mostre as 5 mais frequentes. "
     "Imprima também o resultado intermediário do `embaralhar` para a palavra \"oferta\".",
     r'''from PKG.mapreduce import mapear, embaralhar, reduzir, contar_palavras
linhas = TEXTO_OFERTAS.splitlines()
pares = mapear(linhas, lambda l: [(p, 1) for p in l.split()])
print("grupo de 'oferta' depois do shuffle:", embaralhar(pares)["oferta"])
print(sorted(contar_palavras(linhas).items(), key=lambda kv: -kv[1])[:5])'''),

    ("tarefa",
     "**A primeira sessão Spark.** Crie `spark = sessao()` e mostre a versão, o *master* e o número de núcleos "
     "(`spark.sparkContext.defaultParallelism`). Gere os dados de estudo com `gerar_dados()`: na primeira vez demora "
     "um pouco.",
     r'''spark = sessao()
sc = spark.sparkContext
print("Spark", spark.version, "| master", sc.master, "| paralelismo", sc.defaultParallelism)
arquivos = gerar_dados()
for k, v in arquivos.items():
    print(f"{k:<11}{v}")'''),

    ("tarefa",
     "**Contagem de palavras em RDD.** Faça a mesma contagem com `sc.parallelize(linhas)` e `flatMap` → `map` → "
     "`reduceByKey`. Repare que é o MapReduce do seu módulo, mas distribuído. Depois conte as páginas mais "
     "acessadas nos 120 mil `acessos.log` com `sc.textFile` (o campo 7 da linha é a página).",
     r'''rdd = sc.parallelize(linhas)
contagem = rdd.flatMap(lambda l: l.split()).map(lambda p: (p, 1)).reduceByKey(lambda a, b: a + b)
print(contagem.takeOrdered(5, key=lambda kv: -kv[1]))
logs = sc.textFile(str(arquivos["logs"]))
print(logs.count(), "linhas |", logs.map(lambda l: (l.split()[6], 1)).reduceByKey(lambda a, b: a + b).collect())'''),

    ("tarefa",
     "**Preguiça (avaliação lazy).** Meça o tempo de criar uma transformação pesada (`map` com uma conta em 2 "
     "milhões de números) e o tempo de pedir o resultado (`count`). As transformações só montam o plano; o "
     "trabalho acontece na **ação**.",
     r'''t0 = time.perf_counter(); pesado = sc.range(0, 2_000_000).map(lambda x: math.sqrt(x) * 2).filter(lambda v: v > 100)
t1 = time.perf_counter(); n = pesado.count(); t2 = time.perf_counter()
print(f"definir a transformação: {t1 - t0:.4f}s | ação count(): {t2 - t1:.2f}s | resultado {n:,}")'''),
]
