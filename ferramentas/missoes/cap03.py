TITULO = "Spark Core avançado: variáveis compartilhadas, partições e cache"
MISSAO = (
    "O capítulo 5 é o das otimizações. Você vai:\n"
    "- usar **broadcast**, que manda a tabela de produtos uma vez para cada executor;\n"
    "- usar **acumuladores**, que contam linhas ruins sem `collect`;\n"
    "- controlar as **partições** (`repartition`, `coalesce`, `partitionBy`, `mapPartitions`);\n"
    "- medir o efeito do **cache**;\n"
    "- tratar o pior problema de desempenho na prática: a **chave desbalanceada** (*skew*) do produto campeão, com "
    "*salting*."
)
ENTREGA = "o módulo `PKG/otimizacao.py` (junção com broadcast, contagem com acumulador, tamanho das partições e soma com salting) e uma tabela de tempos antes e depois."
LEITURA = [("Shared Variables in Spark", 126), ("Partitioning Data in Spark", 135), ("RDD Storage Options", 142),
           ("Data Sampling with Spark", 154), ("Optimizing Spark", 163)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- **Broadcast:** cópia somente leitura enviada uma vez por executor, ótima para tabelas pequenas de consulta.\n"
     "- **Acumulador:** contador que as tasks só **somam** e o driver lê.\n"
     "- **Partições:** são a unidade de paralelismo. Poucas deixam núcleos ociosos; muitas criam sobrecarga.\n"
     "- **Cache:** guarda um RDD/DataFrame usado várias vezes.\n"
     "- **Skew:** quando uma chave concentra os dados, uma task faz quase todo o trabalho. O *salting* acrescenta um "
     "sufixo aleatório à chave, espalha o trabalho e depois junta."),

    ("arquivo",
     "**As otimizações.** Crie `otimizacao.py` com:\n"
     "- `com_nomes(rdd_vendas, bc_produtos)`: acrescenta a categoria a cada venda usando o broadcast "
     "(`bc.value[pid]`), sem `join`;\n"
     "- `validar(rdd, acc_ruins)`: devolve só as vendas com valor > 0 e soma 1 no acumulador para cada ruim;\n"
     "- `tamanhos_particoes(rdd)`: a lista com o número de linhas por partição (`glom` ou `mapPartitions`);\n"
     "- `soma_com_sal(pares, sais=8)`: soma por chave em duas etapas, com a chave `(k, sal)` e depois `k`.",
     "otimizacao.py",
     r'''"""Otimizações de Spark Core: broadcast, acumulador, partições e salting."""
import random


def com_nomes(rdd_vendas, bc_produtos):
    return rdd_vendas.map(lambda v: (bc_produtos.value[v["produto_id"]], v["valor"]))


def validar(rdd, acc_ruins):
    def ok(v):
        if v["valor"] is None or v["valor"] <= 0:
            acc_ruins.add(1)
            return False
        return True
    return rdd.filter(ok)


def tamanhos_particoes(rdd):
    return rdd.mapPartitions(lambda it: [sum(1 for _ in it)]).collect()


def soma_com_sal(pares, sais=8):
    salgado = pares.map(lambda kv: ((kv[0], random.randint(0, sais - 1)), kv[1]))
    parcial = salgado.reduceByKey(lambda a, b: a + b)
    return parcial.map(lambda kv: (kv[0][0], kv[1])).reduceByKey(lambda a, b: a + b)'''),

    ("tarefa",
     "**Broadcast × join.** Calcule a receita por categoria de dois jeitos, (a) com `join` de RDDs e (b) com "
     "broadcast do dicionário `produto_id → categoria`, e compare os tempos. Os resultados devem ser iguais.",
     r'''from PKG.otimizacao import com_nomes, validar, tamanhos_particoes, soma_com_sal
spark = sessao(); sc = spark.sparkContext; arquivos = gerar_dados()
vendas = spark.read.parquet(str(arquivos["vendas"])).rdd
prod = pd.read_csv(arquivos["produtos"]); mapa = dict(zip(prod.produto_id, prod.categoria))
t0 = time.perf_counter()
a = (vendas.map(lambda v: (v["produto_id"], v["valor"])).join(sc.parallelize(list(mapa.items())))
     .map(lambda kv: (kv[1][1], kv[1][0])).reduceByKey(lambda x, y: x + y).collectAsMap())
t1 = time.perf_counter()
bc = sc.broadcast(mapa); b = com_nomes(vendas, bc).reduceByKey(lambda x, y: x + y).collectAsMap()
t2 = time.perf_counter()
print(f"join {t1 - t0:.2f}s | broadcast {t2 - t1:.2f}s | iguais: {all(abs(a[k] - b[k]) <= 1e-9 * abs(a[k]) + 0.01 for k in a)}")'''),

    ("tarefa",
     "**Acumulador.** Misture 1.000 vendas \"ruins\" (valor 0 ou `None`) numa amostra e valide com o seu `validar`. "
     "O acumulador só tem valor **depois** de uma ação: mostre-o antes e depois do `count`.",
     r'''from pyspark.sql import Row
ruins = sc.parallelize([Row(valor=0.0 if i % 2 else None, loja_id=1, produto_id=1, quantidade=1) for i in range(1000)])
amostra = vendas.sample(False, 0.01, seed=1).union(ruins)
acc = sc.accumulator(0)
validas = validar(amostra, acc)
print("antes da ação:", acc.value); n = validas.count(); print("depois:", acc.value, "| válidas:", n)'''),

    ("tarefa",
     "**Partições.** Mostre os tamanhos das partições das vendas e depois de `repartition(8)` e de `coalesce(2)`. "
     "Particione os pares `(loja, valor)` com `partitionBy(4)` e confira que cada loja cai sempre na mesma partição "
     "(`glom` + `set` das chaves).",
     r'''print("original:", tamanhos_particoes(vendas))
print("repartition(8):", tamanhos_particoes(vendas.repartition(8)))
print("coalesce(2):", tamanhos_particoes(vendas.coalesce(2)))
por_loja = vendas.map(lambda v: (v["loja_id"], v["valor"])).partitionBy(4)
print([sorted(set(k for k, _ in part)) for part in por_loja.glom().collect()])'''),

    ("tarefa",
     "**Cache.** Monte um RDD caro (vendas com `map` que calcula o valor unitário) e rode **três** ações seguidas "
     "sem cache e depois com `cache()`. Compare o tempo total. Use `unpersist()` no fim.",
     r'''caro = vendas.map(lambda v: (v["produto_id"], v["valor"] / v["quantidade"]))
def tres_acoes(r):
    t = time.perf_counter(); r.count(); r.map(lambda kv: kv[1]).max(); r.keys().distinct().count(); return time.perf_counter() - t
sem = tres_acoes(caro); caro.cache(); com = tres_acoes(caro); de_novo = tres_acoes(caro); caro.unpersist()
print(f"sem cache {sem:.2f}s | 1ª com cache (preenche) {com:.2f}s | 2ª com cache {de_novo:.2f}s")'''),

    ("tarefa",
     "**Skew e salting.** O produto 3 tem 15% de todas as vendas. Mostre o tamanho das partições depois de um "
     "`partitionBy(8)` por produto: uma fica gigante. Compare o tempo da soma por produto normal com o "
     "`soma_com_sal`. Os totais têm de bater.",
     r'''pares = vendas.map(lambda v: (v["produto_id"], v["valor"]))
print("partições por produto:", tamanhos_particoes(pares.partitionBy(8)))
t0 = time.perf_counter(); n1 = pares.reduceByKey(lambda a, b: a + b).collectAsMap(); t1 = time.perf_counter()
n2 = soma_com_sal(pares).collectAsMap(); t2 = time.perf_counter()
print(f"normal {t1 - t0:.2f}s | com sal {t2 - t1:.2f}s | produto 3: {n1[3]:,.0f} = {n2[3]:,.0f}")
# Num cluster de verdade, o ganho do salting aparece quando a partição gigante vira o gargalo; local, com 2 núcleos, ele é pequeno.'''),
]
