TITULO = "Arquitetura do Spark e RDDs na prática"
MISSAO = (
    "Capítulos 2 a 4: como uma aplicação Spark se organiza (*driver*, *executors*, *jobs*, *stages*, *tasks*) e o "
    "trabalho com **RDDs**: carregar, transformar com chave-valor, juntar e ordenar. Você vai analisar as vendas da "
    "Pampa no nível mais baixo do Spark e enxergar onde acontecem os *shuffles*, a parte cara."
)
ENTREGA = "o módulo `PKG/rdd_vendas.py` (receita por loja, ticket médio e top produtos com RDD) e a leitura do plano de execução (`toDebugString`)."
LEITURA = [("Spark Deployment Modes", 42), ("Anatomy of a Spark Application", 60), ("Introduction to RDDs", 74),
           ("Loading Data into RDDs", 76), ("Operations on RDDs", 87)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- O **driver** é o seu programa: monta o plano e distribui as **tasks** aos **executors**.\n"
     "- Cada **ação** vira um **job**, que é dividido em **stages** nos pontos de **shuffle**, onde os dados trocam "
     "de partição (`reduceByKey`, `join`, `sortBy`).\n"
     "- Transformações sem shuffle (`map`, `filter`) ficam no mesmo stage.\n"
     "- Um RDD é imutável, particionado e sabe **recalcular** a si mesmo a partir da sua linhagem: é a tolerância a "
     "falhas."),

    ("tarefa",
     "**Carregar como RDD.** Leia as vendas em Parquet como DataFrame e converta com `.rdd`. Mostre o número de "
     "partições, a primeira linha e o tipo do objeto. Leia também `produtos.csv` com `sc.textFile`, pulando o "
     "cabeçalho.",
     r'''spark = sessao(); sc = spark.sparkContext; arquivos = gerar_dados()
vendas = spark.read.parquet(str(arquivos["vendas"])).rdd
print(vendas.getNumPartitions(), "partições |", vendas.first())
bruto = sc.textFile(str(arquivos["produtos"])); cab = bruto.first()
produtos = bruto.filter(lambda l: l != cab).map(lambda l: l.split(","))
print(produtos.take(2))'''),

    ("arquivo",
     "**Análises com RDD.** Crie `rdd_vendas.py` com funções que recebem o RDD de vendas (linhas com `loja_id`, "
     "`produto_id`, `valor` e `quantidade`):\n"
     "- `receita_por_loja(rdd)`: `(loja, soma)`, com `reduceByKey`;\n"
     "- `ticket_medio(rdd)`: `(loja, média)`, com `aggregateByKey` (soma e contagem juntas);\n"
     "- `top_produtos(rdd, n)`: os n produtos com mais unidades, com `takeOrdered`.",
     "rdd_vendas.py",
     r'''"""Análises de vendas com a API de RDD."""


def receita_por_loja(rdd):
    return rdd.map(lambda v: (v["loja_id"], v["valor"])).reduceByKey(lambda a, b: a + b)


def ticket_medio(rdd):
    soma_cont = rdd.map(lambda v: (v["loja_id"], v["valor"])).aggregateByKey(
        (0.0, 0), lambda acc, x: (acc[0] + x, acc[1] + 1), lambda a, b: (a[0] + b[0], a[1] + b[1]))
    return soma_cont.mapValues(lambda sc: sc[0] / sc[1])


def top_produtos(rdd, n=5):
    return (rdd.map(lambda v: (v["produto_id"], v["quantidade"])).reduceByKey(lambda a, b: a + b)
            .takeOrdered(n, key=lambda kv: -kv[1]))'''),

    ("tarefa",
     "**Use o módulo.** Mostre a receita por loja em ordem (`sortBy`), o ticket médio e o top 5 produtos. Junte o "
     "top 5 com os nomes dos produtos com um `join` de RDDs (chave = id).",
     r'''from PKG.rdd_vendas import receita_por_loja, ticket_medio, top_produtos
print(receita_por_loja(vendas).sortBy(lambda kv: -kv[1]).map(lambda kv: (kv[0], round(kv[1]))).collect())
print(sorted((k, round(v, 2)) for k, v in ticket_medio(vendas).collect()))
top = sc.parallelize(top_produtos(vendas, 5))
nomes = produtos.map(lambda p: (int(p[0]), p[1]))
print(top.join(nomes).sortBy(lambda kv: -kv[1][0]).collect())'''),

    ("tarefa",
     "**Onde estão os stages?** Mostre o `toDebugString()` de `receita_por_loja(vendas).sortBy(...)`. Cada recuo "
     "com `+-` é uma fronteira de shuffle. Quantos shuffles você vê?",
     r'''plano = receita_por_loja(vendas).sortBy(lambda kv: -kv[1]).toDebugString().decode()
print(plano)
print("shuffles:", plano.count("ShuffledRDD"))'''),

    ("tarefa",
     "**`groupByKey` × `reduceByKey`.** Some o valor por produto dos dois jeitos e meça o tempo. O `reduceByKey` "
     "soma **antes** do shuffle, em cada partição (o *combiner*), e manda bem menos dados pela rede.",
     r'''pares = vendas.sample(False, 0.25, seed=1).map(lambda v: (v["produto_id"], v["valor"]))   # 25%: o groupByKey guarda listas enormes
t0 = time.perf_counter(); a = pares.groupByKey().mapValues(sum).count(); t1 = time.perf_counter()
b = pares.reduceByKey(lambda x, y: x + y).count(); t2 = time.perf_counter()
print(f"groupByKey {t1 - t0:.2f}s | reduceByKey {t2 - t1:.2f}s | mesmos {a} produtos")'''),
]
