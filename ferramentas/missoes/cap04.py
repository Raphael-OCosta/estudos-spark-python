TITULO = "Spark SQL e DataFrames"
MISSAO = (
    "A API que você mais vai usar (no Fabric, no Databricks e em qualquer lugar): **DataFrames e Spark SQL**. Você "
    "vai:\n"
    "- definir esquemas e transformar colunas;\n"
    "- agregar e juntar com o *broadcast hint*;\n"
    "- usar **funções de janela**;\n"
    "- comparar UDF em Python com função nativa;\n"
    "- ler o plano do otimizador **Catalyst** com `explain`;\n"
    "- tratar dados aninhados em JSON (o lado \"NoSQL\" do capítulo 6)."
)
ENTREGA = "o módulo `PKG/relatorios.py` (vendas mensais por estado, ranking de produtos por loja com janela e crescimento mês a mês) e a mesma análise escrita em SQL."
LEITURA = [("Introduction to Spark SQL", 176), ("Using Spark with NoSQL Systems", 210)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "Um DataFrame é um RDD **com esquema**. Como o Spark sabe os tipos e as colunas, o **Catalyst** reescreve a "
     "consulta antes de rodar:\n"
     "- empurra os filtros para a leitura;\n"
     "- lê só as colunas usadas (*column pruning*);\n"
     "- escolhe o tipo de join.\n\n"
     "O **Tungsten** executa em código gerado. Funções nativas (`F.*`) participam disso; uma UDF Python é uma caixa "
     "preta e obriga a mandar cada linha para o Python."),

    ("tarefa",
     "**Ler com esquema e transformar.** Leia as vendas (Parquet), os produtos e as lojas (CSV, com `header=True` e "
     "`inferSchema=True`). Mostre o `printSchema` das vendas e crie as colunas `mes` (`F.date_format(\"data\", "
     "\"yyyy-MM\")`) e `valor_unitario`.",
     r'''from pyspark.sql import functions as F, Window
spark = sessao(); arquivos = gerar_dados()
vendas = spark.read.parquet(str(arquivos["vendas"]))
produtos = spark.read.csv(str(arquivos["produtos"]), header=True, inferSchema=True)
lojas = spark.read.csv(str(arquivos["lojas"]), header=True, inferSchema=True)
vendas.printSchema()
vendas = vendas.withColumn("mes", F.date_format("data", "yyyy-MM")).withColumn("valor_unitario", F.round(F.col("valor") / F.col("quantidade"), 2))
vendas.show(3)'''),

    ("arquivo",
     "**Os relatórios.** Crie `relatorios.py` com funções que recebem os DataFrames:\n"
     "- `mensal_por_estado(vendas, lojas)`: junta com `F.broadcast(lojas)` e soma o valor por `estado` e `mes`;\n"
     "- `ranking_produtos(vendas, produtos, n=3)`: por loja, os n produtos de maior receita, com "
     "`Window.partitionBy(\"loja_id\").orderBy(desc)` e `F.dense_rank`;\n"
     "- `crescimento(mensal)`: com `F.lag` numa janela por estado ordenada por mês, a variação % mês a mês.",
     "relatorios.py",
     r'''"""Relatórios de vendas com DataFrames do Spark."""
from pyspark.sql import Window
from pyspark.sql import functions as F


def mensal_por_estado(vendas, lojas):
    return (vendas.join(F.broadcast(lojas), "loja_id").groupBy("estado", "mes")
            .agg(F.round(F.sum("valor"), 2).alias("receita"), F.count("*").alias("vendas")))


def ranking_produtos(vendas, produtos, n=3):
    receita = vendas.groupBy("loja_id", "produto_id").agg(F.sum("valor").alias("receita"))
    janela = Window.partitionBy("loja_id").orderBy(F.desc("receita"))
    return (receita.withColumn("posicao", F.dense_rank().over(janela)).filter(F.col("posicao") <= n)
            .join(F.broadcast(produtos.select("produto_id", "nome")), "produto_id"))


def crescimento(mensal):
    janela = Window.partitionBy("estado").orderBy("mes")
    return mensal.withColumn("anterior", F.lag("receita").over(janela)).withColumn(
        "variacao_pct", F.round((F.col("receita") / F.col("anterior") - 1) * 100, 1))'''),

    ("tarefa",
     "**Use os relatórios.** Mostre os 6 primeiros meses de crescimento do RS, o ranking de produtos da loja 1 e o "
     "plano físico da receita mensal (`explain()`): procure `BroadcastHashJoin` e as colunas lidas no "
     "`FileScan`.",
     r'''from PKG.relatorios import mensal_por_estado, ranking_produtos, crescimento
mensal = mensal_por_estado(vendas, lojas)
crescimento(mensal).filter("estado = 'RS'").orderBy("mes").show(6)
ranking_produtos(vendas, produtos).filter("loja_id = 1").orderBy("posicao").show()
mensal.explain()'''),

    ("tarefa",
     "**A mesma coisa em SQL.** Registre `vendas`, `lojas` e `produtos` como *views* temporárias e escreva em SQL "
     "a receita por estado e o top 3 por loja, com `DENSE_RANK() OVER (PARTITION BY ...)`. Confira que o resultado "
     "bate com a versão em DataFrame.",
     r'''vendas.createOrReplaceTempView("vendas"); lojas.createOrReplaceTempView("lojas"); produtos.createOrReplaceTempView("produtos")
spark.sql("""SELECT l.estado, ROUND(SUM(v.valor), 2) AS receita FROM vendas v JOIN lojas l USING (loja_id)
             GROUP BY l.estado ORDER BY receita DESC""").show()
top_sql = spark.sql("""SELECT * FROM (SELECT loja_id, produto_id, SUM(valor) AS receita,
                       DENSE_RANK() OVER (PARTITION BY loja_id ORDER BY SUM(valor) DESC) AS posicao
                       FROM vendas GROUP BY loja_id, produto_id) WHERE posicao <= 3""")
print("bate com o DataFrame:", top_sql.count() == ranking_produtos(vendas, produtos).count())'''),

    ("tarefa",
     "**UDF × função nativa.** Classifique cada venda em `\"pequena\"` (< R$ 20), `\"média\"` ou `\"grande\"` "
     "(> R$ 80): (a) com uma UDF Python e (b) com `F.when`. Meça o tempo do `groupBy(...).count()` de cada uma.",
     r'''from pyspark.sql.types import StringType
faixa_py = F.udf(lambda v: "pequena" if v < 20 else ("grande" if v > 80 else "média"), StringType())
faixa_nat = F.when(F.col("valor") < 20, "pequena").when(F.col("valor") > 80, "grande").otherwise("média")
for nome, expr in [("UDF Python", faixa_py("valor")), ("F.when nativo", faixa_nat)]:
    t = time.perf_counter(); r = vendas.withColumn("faixa", expr).groupBy("faixa").count().collect()
    print(f"{nome:<14}{time.perf_counter() - t:.2f}s", sorted((x["faixa"], x["count"]) for x in r))'''),

    ("tarefa",
     "**Dados aninhados (estilo NoSQL).** Monte um DataFrame de pedidos online em JSON, em que cada pedido tem uma "
     "**lista de itens** (`[{\"produto_id\":..., \"qtd\":...}]`). Use `F.explode` para virar uma linha por item, "
     "some as quantidades por produto e volte a agrupar como lista com `F.collect_list`.",
     r'''pedidos = spark.createDataFrame([
    {"pedido": 1, "cliente": "ana", "itens": [{"produto_id": 3, "qtd": 2}, {"produto_id": 10, "qtd": 1}]},
    {"pedido": 2, "cliente": "bia", "itens": [{"produto_id": 3, "qtd": 5}]},
    {"pedido": 3, "cliente": "ana", "itens": [{"produto_id": 7, "qtd": 1}, {"produto_id": 10, "qtd": 4}]}])
linhas = pedidos.select("pedido", "cliente", F.explode("itens").alias("item")).select("pedido", "cliente", "item.produto_id", "item.qtd")
linhas.show()
linhas.groupBy("produto_id").agg(F.sum("qtd").alias("total")).show()
linhas.groupBy("cliente").agg(F.collect_list("produto_id").alias("produtos")).show()'''),
]
