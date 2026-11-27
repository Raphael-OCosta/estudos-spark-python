TITULO = "Machine learning com Spark MLlib"
MISSAO = (
    "O capítulo 8 apresenta o ML distribuído. Com a MLlib, os modelos treinam onde os dados estão, sem `toPandas`. "
    "Você vai:\n"
    "- montar um **Pipeline** (`StringIndexer`, `OneHotEncoder`, `VectorAssembler` e modelo) que prevê se um "
    "cliente vai fazer uma compra grande;\n"
    "- ajustar o pipeline com `CrossValidator`;\n"
    "- segmentar lojas com **k-means**;\n"
    "- construir um **sistema de recomendação** com ALS (fatoração de matrizes), o clássico do Spark."
)
ENTREGA = "o módulo `PKG/ml_pampa.py`, com o pipeline de classificação, o k-means e o recomendador ALS, e as métricas de cada um."
LEITURA = [("Machine Learning with Spark", 274), ("Using Notebooks with Spark", 290), ("Spark and R", 258)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "A MLlib copia a ideia do scikit-learn:\n"
     "- **Transformers** têm `transform`;\n"
     "- **Estimators** têm `fit`, que devolve um Transformer;\n"
     "- o **Pipeline** encadeia os dois.\n\n"
     "Diferença importante: todas as características vão para **uma coluna de vetor** (`features`), montada pelo "
     "`VectorAssembler`. O **ALS** fatora a matriz usuário × produto em vetores pequenos e recomenda o que os "
     "vetores dizem que você vai gostar."),

    ("tarefa",
     "**A base de clientes.** A partir das vendas, monte uma linha por cliente com número de compras, gasto médio, "
     "lojas distintas, categoria favorita e o alvo `grande_comprador` (gasto total no 4º trimestre acima do "
     "percentil 80), usando só as compras **até setembro** como características. Mostre o tamanho e a taxa do alvo.",
     r'''from pyspark.sql import functions as F, Window
spark = sessao(); arquivos = gerar_dados()
vendas = spark.read.parquet(str(arquivos["vendas"]))
produtos = spark.read.csv(str(arquivos["produtos"]), header=True, inferSchema=True)
v = vendas.join(F.broadcast(produtos.select("produto_id", "categoria")), "produto_id")
ate_set, q4 = v.filter("data < '2025-10-01'"), v.filter("data >= '2025-10-01'")
fav = (ate_set.groupBy("cliente_id", "categoria").count()
       .withColumn("r", F.row_number().over(Window.partitionBy("cliente_id").orderBy(F.desc("count"))))
       .filter("r = 1").select("cliente_id", F.col("categoria").alias("cat_favorita")))
caract = ate_set.groupBy("cliente_id").agg(F.count("*").alias("compras"), F.avg("valor").alias("gasto_medio"),
                                           F.countDistinct("loja_id").alias("lojas")).join(fav, "cliente_id")
gasto_q4 = q4.groupBy("cliente_id").agg(F.sum("valor").alias("gasto_q4"))
p80 = gasto_q4.approxQuantile("gasto_q4", [0.8], 0.01)[0]
base = caract.join(gasto_q4, "cliente_id", "left").fillna(0, ["gasto_q4"]).withColumn("grande_comprador", (F.col("gasto_q4") > p80).cast("int")).drop("gasto_q4")
base.cache(); print(base.count(), "clientes | taxa do alvo:", round(base.agg(F.avg("grande_comprador")).first()[0], 3))'''),

    ("arquivo",
     "**O módulo de ML.** Crie `ml_pampa.py` com:\n"
     "- `pipeline_classificacao(modelo)`: `StringIndexer(cat_favorita)` → `OneHotEncoder` → `VectorAssembler` "
     "(compras, gasto_medio, lojas, cat_ohe) → modelo;\n"
     "- `kmeans_lojas(vendas, k)`: um vetor por loja (a fração da receita em cada dia da semana) e o `KMeans`;\n"
     "- `recomendador(avaliacoes, rank=8)`: `ALS(userCol, itemCol, ratingCol, coldStartStrategy=\"drop\")`.",
     "ml_pampa.py",
     r'''"""Machine learning distribuído com a MLlib."""
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F


def pipeline_classificacao(modelo):
    return Pipeline(stages=[
        StringIndexer(inputCol="cat_favorita", outputCol="cat_idx", handleInvalid="keep"),
        OneHotEncoder(inputCol="cat_idx", outputCol="cat_ohe"),
        VectorAssembler(inputCols=["compras", "gasto_medio", "lojas", "cat_ohe"], outputCol="features"),
        modelo])


def kmeans_lojas(vendas, k=3, semente=1):
    dia = vendas.withColumn("dia", F.dayofweek("data"))
    pivo = dia.groupBy("loja_id").pivot("dia", list(range(1, 8))).agg(F.sum("valor"))
    total = sum(F.col(str(d)) for d in range(1, 8))
    frac = pivo.select("loja_id", *[(F.col(str(d)) / total).alias(f"d{d}") for d in range(1, 8)])
    vet = VectorAssembler(inputCols=[f"d{d}" for d in range(1, 8)], outputCol="features").transform(frac)
    modelo = KMeans(k=k, seed=semente).fit(vet)
    return modelo, modelo.transform(vet)


def recomendador(avaliacoes, rank=8, semente=1):
    return ALS(userCol="usuario_id", itemCol="produto_id", ratingCol="nota", rank=rank, maxIter=10, regParam=0.1,
               coldStartStrategy="drop", seed=semente).fit(avaliacoes)'''),

    ("tarefa",
     "**Classificação.** Separe 80/20 (`randomSplit`) e treine dois pipelines: `LogisticRegression` e "
     "`RandomForestClassifier(numTrees=50)`. Compare a AUC com o `BinaryClassificationEvaluator`. Depois ajuste a "
     "regularização da logística com o `CrossValidator` (3 dobras, `regParam` em 0,0, 0,01 e 0,1).",
     r'''from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from PKG.ml_pampa import pipeline_classificacao, kmeans_lojas, recomendador
dados = base.withColumnRenamed("grande_comprador", "label")
tr, te = dados.randomSplit([.8, .2], seed=7)
aval = BinaryClassificationEvaluator(metricName="areaUnderROC")
for nome, m in [("logística", LogisticRegression(maxIter=50)), ("random forest", RandomForestClassifier(numTrees=50, seed=1))]:
    print(f"{nome:<14} AUC {aval.evaluate(pipeline_classificacao(m).fit(tr).transform(te)):.4f}")
lr = LogisticRegression(maxIter=50); pipe = pipeline_classificacao(lr)
grade = ParamGridBuilder().addGrid(lr.regParam, [0.0, 0.01, 0.1]).build()
cv = CrossValidator(estimator=pipe, estimatorParamMaps=grade, evaluator=aval, numFolds=3, seed=1).fit(tr)
print("AUC média por regParam:", [round(x, 4) for x in cv.avgMetrics], "| teste:", round(aval.evaluate(cv.transform(te)), 4))'''),

    ("tarefa",
     "**Segmentar as lojas.** Rode o `kmeans_lojas` com k=3 e mostre a que grupo cada loja (com a cidade) pertence. "
     "Os perfis semanais são parecidos ou diferentes? Diga o que isso significa para dados gerados com dia uniforme.",
     r'''lojas = spark.read.csv(str(arquivos["lojas"]), header=True, inferSchema=True)
modelo_k, grupos = kmeans_lojas(vendas, 3)
grupos.join(lojas, "loja_id").select("loja_id", "cidade", "prediction").orderBy("prediction").show()
print("custo (soma das distâncias²):", round(modelo_k.summary.trainingCost, 6))
# Os dados fictícios sorteiam o dia de forma uniforme: as lojas ficam quase iguais e o k-means separa ruído. Nem todo agrupamento acha algo.'''),

    ("tarefa",
     "**Recomendação com ALS.** Leia `avaliacoes.csv`, separe 80/20, treine o `recomendador` e meça o RMSE no teste "
     "(`RegressionEvaluator`). Compare com a linha de base \"nota média de cada produto\". Mostre as 5 "
     "recomendações para o usuário 1, com o nome dos produtos.",
     r'''from pyspark.ml.evaluation import RegressionEvaluator
av = spark.read.csv(str(arquivos["avaliacoes"]), header=True, inferSchema=True)
a_tr, a_te = av.randomSplit([.8, .2], seed=3)
als = recomendador(a_tr)
rmse = RegressionEvaluator(metricName="rmse", labelCol="nota", predictionCol="prediction")
print("ALS RMSE:", round(rmse.evaluate(als.transform(a_te)), 4))
media_prod = a_tr.groupBy("produto_id").agg(F.avg("nota").alias("prediction"))
print("linha de base RMSE:", round(rmse.evaluate(a_te.join(media_prod, "produto_id")), 4))
recs = als.recommendForUserSubset(av.filter("usuario_id = 1").select("usuario_id").distinct(), 5)
recs.select(F.explode("recommendations").alias("r")).select("r.produto_id", F.round("r.rating", 2).alias("nota_prevista")).join(produtos, "produto_id").select("nome", "nota_prevista").show()'''),
]
