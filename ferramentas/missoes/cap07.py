TITULO = "Projeto: pipeline de dados em camadas (bronze, prata, ouro)"
MISSAO = (
    "Fechando com o que se faz no dia a dia de um Lakehouse (Fabric, Databricks) e com os temas do livro *Big Data "
    "Analytics* (Bahga e Madisetti): ingestão, limpeza e camadas analíticas. Você vai:\n"
    "- ingerir os logs de acesso brutos (**bronze**);\n"
    "- fazer o *parse* com expressões regulares e limpar (**prata**);\n"
    "- produzir tabelas de negócio (**ouro**): funil de conversão, erros por hora e lojas;\n"
    "- comparar o tempo do Spark com o do pandas, para saber **quando** o Spark compensa."
)
ENTREGA = "o módulo `PKG/camadas.py` (bronze → prata → ouro com regex e validação) e as tabelas ouro salvas em `saidas/ouro/`, mais a medição Spark × pandas."
LEITURA = [("Introduction to Big Data, Distributed Computing, and Hadoop (revisão)", 20),
           ("Optimizing Spark (revisão)", 163), ("Introduction to Spark SQL (revisão)", 176)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "A **arquitetura medalhão** tem três camadas:\n"
     "- **bronze**: o dado como chegou, para auditar e reprocessar;\n"
     "- **prata**: limpo, tipado e sem duplicados;\n"
     "- **ouro**: agregado para o negócio.\n\n"
     "Cada camada é uma tabela, e as transformações são **funções puras e testáveis**. Isso vale o mesmo com Spark, "
     "pandas ou SQL."),

    ("arquivo",
     "**As camadas.** Crie `camadas.py` com:\n"
     "- `bronze(spark, arquivos)`: `spark.read.text` de uma **lista** de arquivos (no Windows sem winutils, um caminho com `*` trava o Spark), mais as colunas `arquivo` e `ingestao`;\n"
     "- `prata(df_bronze)`: `F.regexp_extract` para ip, data_hora, método, página, status e bytes; converte os "
     "tipos, descarta as linhas que não casaram (página vazia) e remove duplicados;\n"
     "- `ouro_funil(prata)`: visitantes distintos (por IP) em cada etapa (`/produto`, `/carrinho`, `/checkout`) e a "
     "taxa de conversão;\n"
     "- `ouro_erros_por_hora(prata)`: a contagem de status ≥ 500 e de 404 por hora.",
     "camadas.py",
     r'''"""Pipeline em camadas (medalhão) para os logs de acesso."""
from pyspark.sql import functions as F

PADRAO = r'^(\S+) - - \[([^\]]+)\] "(\w+) (\S+) [^"]*" (\d{3}) (\d+)$'


def bronze(spark, arquivos):
    return spark.read.text([str(a) for a in arquivos]).withColumn("arquivo", F.input_file_name()).withColumn("ingestao", F.current_timestamp())


def prata(df_bronze):
    campos = {"ip": 1, "data_hora": 2, "metodo": 3, "pagina": 4, "status": 5, "bytes": 6}
    df = df_bronze.select(*[F.regexp_extract("value", PADRAO, i).alias(n) for n, i in campos.items()])
    return (df.filter(F.col("pagina") != "")
            .withColumn("data_hora", F.to_timestamp("data_hora", "yyyy-MM-dd HH:mm:ss"))
            .withColumn("status", F.col("status").cast("int")).withColumn("bytes", F.col("bytes").cast("long"))
            .dropDuplicates())


def ouro_funil(df_prata):
    etapas = ["/produto", "/carrinho", "/checkout"]
    contagem = {e: df_prata.filter(F.col("pagina") == e).select("ip").distinct().count() for e in etapas}
    linhas = [(e, n, round(n / contagem[etapas[0]], 3)) for e, n in contagem.items()]
    return df_prata.sparkSession.createDataFrame(linhas, ["etapa", "visitantes", "taxa_vs_produto"])


def ouro_erros_por_hora(df_prata):
    return (df_prata.withColumn("hora", F.hour("data_hora")).groupBy("hora")
            .agg(F.sum((F.col("status") >= 500).cast("int")).alias("erros_5xx"),
                 F.sum((F.col("status") == 404).cast("int")).alias("nao_encontrado"), F.count("*").alias("acessos"))
            .orderBy("hora"))'''),

    ("tarefa",
     "**Bronze e prata.** Ingerir, mostrar 3 linhas brutas, transformar em prata e conferir a **qualidade**: "
     "quantas linhas entraram, quantas saíram, quantos status distintos e se há data nula. Acrescente 50 linhas "
     "corrompidas num segundo arquivo (`acessos_ruins.log`) e mostre que a prata as descarta.",
     r'''from pyspark.sql import functions as F
from PKG.camadas import bronze, prata, ouro_funil, ouro_erros_por_hora
spark = sessao(); arquivos = gerar_dados()
ruins = arquivos["logs"].parent / "acessos_ruins.log"
ruins.write_text("".join(f"linha corrompida {i}\n" for i in range(50)), encoding="utf-8")
b = bronze(spark, sorted(arquivos["logs"].parent.glob("acessos*.log"))); b.select("value").show(3, truncate=False)
p = prata(b); p.cache()
print("bronze", b.count(), "| prata", p.count(), "| status:", sorted(r[0] for r in p.select("status").distinct().collect()),
      "| datas nulas:", p.filter(F.col("data_hora").isNull()).count())'''),

    ("tarefa",
     "**Ouro.** Gere o funil e os erros por hora e salve os dois em `../saidas/ouro/` com a função `salvar` "
     "(Parquet). Leia de volta um deles com o Spark para conferir. Qual a taxa de conversão de produto para "
     "checkout?",
     r'''funil = ouro_funil(p); funil.show()
erros = ouro_erros_por_hora(p); erros.show(5)
for nome, df in [("funil", funil), ("erros_por_hora", erros)]:
    salvar(df, RAIZ / "saidas" / "ouro" / f"{nome}.parquet")
print(spark.read.parquet(str(RAIZ / "saidas" / "ouro" / "funil.parquet")).count(), "linhas lidas de volta")'''),

    ("tarefa",
     "**Spark × pandas: quando compensa?** Faça a mesma agregação (receita por loja e mês) nas vendas com o pandas e "
     "com o Spark, para 200 mil, 1 milhão e 2 milhões de linhas, e meça os tempos. Numa máquina só, com dados que "
     "cabem na memória, o pandas costuma vencer. O Spark ganha quando os dados **não cabem**, ou quando há um "
     "cluster.",
     r'''vendas_pd = pd.read_parquet(arquivos["vendas"])
vendas_sp = spark.read.parquet(str(arquivos["vendas"]))
for n in [200_000, 1_000_000, 2_000_000]:
    t0 = time.perf_counter()
    sub = vendas_pd.head(n); sub.groupby([sub.loja_id, sub.data.dt.to_period("M")])["valor"].sum()
    t1 = time.perf_counter()
    vendas_sp.limit(n).groupBy("loja_id", F.date_format("data", "yyyy-MM")).agg(F.sum("valor")).collect()
    t2 = time.perf_counter()
    print(f"{n:>9,} linhas: pandas {t1 - t0:.2f}s | Spark {t2 - t1:.2f}s")'''),

    ("texto",
     "## Levando para o Fabric\n"
     "No notebook do Fabric, a sessão `spark` já existe. Troque `salvar(df, ...)` por "
     "`df.write.format(\"delta\").mode(\"overwrite\").saveAsTable(\"ouro_funil\")`. As funções `bronze`, `prata` e "
     "`ouro_*` funcionam **sem mudar uma linha**: é a vantagem de escrevê-las como funções puras."),
]
