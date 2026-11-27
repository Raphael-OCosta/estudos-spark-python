TITULO = "Processamento de streams: micro-lotes, janelas e atrasos"
MISSAO = (
    "Os freezers das lojas mandam leituras de temperatura a cada minuto, e a Pampa quer um **alerta quase em tempo "
    "real** quando um freezer esquenta. O capítulo 7 apresenta o Spark Streaming e o Structured Streaming. O "
    "Structured Streaming trata um stream como uma **tabela que cresce** e processa em **micro-lotes**.\n\n"
    "No Windows, o `readStream` precisa do `winutils.exe` para gravar o *checkpoint*. Por isso aqui você implementa "
    "o **mesmo modelo** com lotes do Spark: estado acumulado, janelas de tempo e *watermark* para dados atrasados. "
    "O código oficial de `readStream` fica ao lado, pronto para rodar no Fabric ou no Databricks."
)
ENTREGA = "o módulo `PKG/fluxo.py`, um processador de micro-lotes com estado (médias por janela de 10 minutos, watermark de 15 minutos e alertas)."
LEITURA = [("Introducing Spark Streaming", 224), ("Structured Streaming", 238), ("Using Spark with Messaging Platforms", 243)]

PASSOS = [
    ("texto",
     "## Ideia em 30 segundos\n"
     "- A cada **gatilho** (*trigger*), o Spark lê **só os dados novos**, atualiza o **estado** (por exemplo, a soma "
     "e a contagem por janela) e emite o resultado.\n"
     "- **Janela de evento:** agrupa pelo tempo em que o evento **aconteceu** (`minuto`), não pelo tempo em que "
     "chegou.\n"
     "- **Watermark:** \"aceito atrasos de até 15 minutos\". Janelas mais velhas que isso são fechadas e saem do "
     "estado, que não cresce para sempre.\n\n"
     "O código equivalente no Fabric/Databricks:\n"
     "```python\n"
     "(spark.readStream.schema(esquema).json(\"sensores/\")\n"
     "   .withWatermark(\"ts\", \"15 minutes\")\n"
     "   .groupBy(F.window(\"ts\", \"10 minutes\"), \"freezer\").agg(F.avg(\"temperatura\"))\n"
     "   .writeStream.outputMode(\"update\").format(\"delta\").option(\"checkpointLocation\", ...).start())\n"
     "```"),

    ("tarefa",
     "**Os lotes.** Liste os 6 arquivos de `sensores/` (um por micro-lote), leia o primeiro com `spark.read.json` e "
     "mostre o esquema e 5 linhas. Quantas leituras chegam **atrasadas**, com o minuto menor que o início do lote "
     "(`lote × 10`)?",
     r'''from pyspark.sql import functions as F
spark = sessao(); arquivos = gerar_dados()
lotes = sorted(arquivos["sensores"].glob("lote_*.json"))
print([p.name for p in lotes])
l0 = spark.read.json(str(lotes[0])); l0.printSchema(); l0.show(5)
for i, p in enumerate(lotes):
    print(p.name, "atrasadas:", spark.read.json(str(p)).filter(F.col("minuto") < i * 10).count())'''),

    ("arquivo",
     "**O processador de micro-lotes.** Crie `fluxo.py` com a classe `Fluxo(spark, janela=10, watermark=15, "
     "limite=-12.0)`:\n"
     "- `estado`: um DataFrame do pandas com `freezer`, `janela_ini`, `soma` e `n`;\n"
     "- `processar(caminho_lote)`:\n"
     "  1. lê o lote com o Spark;\n"
     "  2. descarta os eventos mais velhos que `max_minuto_visto - watermark`;\n"
     "  3. agrega o lote por freezer e janela (`floor(minuto / janela) * janela`);\n"
     "  4. junta ao estado, somando;\n"
     "  5. **fecha** as janelas abaixo do watermark (remove do estado);\n"
     "  6. devolve os alertas: janelas atualizadas com média > `limite`;\n"
     "- `descartados`: o contador de eventos jogados fora por atraso.",
     "fluxo.py",
     r'''"""Micro-lotes com estado: o modelo do Structured Streaming implementado com lotes do Spark."""
import pandas as pd
from pyspark.sql import functions as F


class Fluxo:
    def __init__(self, spark, janela=10, watermark=15, limite=-12.0):
        self.spark, self.janela, self.watermark, self.limite = spark, janela, watermark, limite
        self.estado = pd.DataFrame(columns=["freezer", "janela_ini", "soma", "n"])
        self.max_visto, self.descartados = -1, 0

    def processar(self, caminho_lote):
        lote = self.spark.read.json(str(caminho_lote))
        corte = self.max_visto - self.watermark
        self.descartados += lote.filter(F.col("minuto") < corte).count()
        lote = lote.filter(F.col("minuto") >= corte)
        agg = (lote.withColumn("janela_ini", (F.floor(F.col("minuto") / self.janela) * self.janela).cast("int"))
               .groupBy("freezer", "janela_ini").agg(F.sum("temperatura").alias("soma"), F.count("*").alias("n"))
               .toPandas())
        self.max_visto = max(self.max_visto, int(lote.agg(F.max("minuto")).collect()[0][0] or -1))
        juntos = pd.concat([self.estado, agg]).groupby(["freezer", "janela_ini"], as_index=False)[["soma", "n"]].sum()
        fechar = juntos["janela_ini"] + self.janela <= self.max_visto - self.watermark
        self.estado = juntos[~fechar].reset_index(drop=True)
        atualizadas = juntos.merge(agg[["freezer", "janela_ini"]], on=["freezer", "janela_ini"])
        atualizadas["media"] = (atualizadas["soma"] / atualizadas["n"]).round(2)
        return atualizadas[atualizadas["media"] > self.limite][["freezer", "janela_ini", "media", "n"]]'''),

    ("tarefa",
     "**Rode o stream.** Processe os 6 lotes em ordem. Para cada um, mostre o número de alertas, o tamanho do "
     "estado (quantas janelas abertas) e os descartados acumulados. Nos lotes 3 a 5, alguns freezers esquentam.",
     r'''from PKG.fluxo import Fluxo
fl = Fluxo(spark)
for i, p in enumerate(lotes):
    alertas = fl.processar(p)
    print(f"lote {i}: alertas {len(alertas):>2} | janelas no estado {len(fl.estado):>3} | descartados {fl.descartados}")
print(alertas.sort_values("media", ascending=False).head())'''),

    ("tarefa",
     "**Sem watermark, o estado explode.** Repita com `watermark=10_000` (aceita qualquer atraso) e compare o "
     "tamanho do estado no fim. É o que acontece em produção quando se esquece o watermark.",
     r'''sem = Fluxo(spark, watermark=10_000)
for p in lotes:
    sem.processar(p)
print("janelas em memória: com watermark", len(fl.estado), "| sem watermark", len(sem.estado))'''),

    ("tarefa",
     "**Tempo de evento × tempo de chegada.** Junte todos os lotes num só DataFrame e calcule a média por freezer "
     "em janelas de 10 minutos de **evento** com `F.window`, convertendo o minuto em timestamp (`F.timestamp_seconds(F.col(\"minuto\") * 60)`). Compare as janelas quentes com os alertas do seu fluxo: devem coincidir.",
     r'''todos = spark.read.json([str(p) for p in lotes]).withColumn("ts", F.timestamp_seconds(F.col("minuto") * 60))
quentes = (todos.groupBy(F.window("ts", "10 minutes"), "freezer").agg(F.round(F.avg("temperatura"), 2).alias("media"))
           .filter("media > -12").orderBy(F.desc("media")))
quentes.show(5, truncate=False)
print("janelas quentes no lote completo:", quentes.count())'''),
]
