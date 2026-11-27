"""Dados fictícios da rede de supermercados Pampa e a fábrica de sessões Spark do laboratório.

Use nos cadernos com `from dados import *` (a Preparação já faz isso).

  sessao(nucleos=2)       SparkSession local, silenciosa, pronta para Windows (Python 3.11 + Java 8)
  gerar_dados()           cria (uma vez) os arquivos em saidas/dados: vendas em Parquet (2 milhões de linhas),
                          produtos e lojas em CSV, logs de acesso em texto, avaliações e lotes de sensores em JSON
  DADOS                   pasta dos arquivos gerados
  salvar(df_spark, caminho, formato)   grava um DataFrame do Spark via pandas (no Windows o Spark precisa do
                          winutils.exe para gravar; aqui evitamos essa dependência; no Fabric/Databricks use df.write)

Por que Python 3.11? O PySpark 3.5 quebra o "Python worker" no Windows com Python 3.12.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "saidas" / "dados"
DADOS.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
# Prefere um JDK 17 de 64 bits (winget install Microsoft.OpenJDK.17); o Java 8 de 32 bits só aguenta 1 GB.
_JDKS = sorted(Path(os.environ.get("LOCALAPPDATA", "")).glob("Programs/Microsoft/jdk-17*")) + \
    sorted(Path("C:/Program Files/Microsoft").glob("jdk-17*"))
if _JDKS:
    os.environ["JAVA_HOME"] = str(_JDKS[-1])
    os.environ["PATH"] = str(_JDKS[-1] / "bin") + os.pathsep + os.environ["PATH"]
MEMORIA = "3g" if _JDKS else "1g"


def sessao(nucleos=2, nome="estudos-spark", **conf):
    from pyspark.sql import SparkSession
    b = (SparkSession.builder.master(f"local[{nucleos}]").appName(nome)
         .config("spark.ui.enabled", "false").config("spark.driver.host", "127.0.0.1")
         .config("spark.sql.shuffle.partitions", "8").config("spark.driver.memory", MEMORIA)
         .config("spark.ui.showConsoleProgress", "false").config("spark.sql.session.timeZone", "UTC"))
    for k, v in conf.items():
        b = b.config(k.replace("_", "."), v)
    s = b.getOrCreate()
    s.sparkContext.setLogLevel("ERROR")
    return s


def salvar(df, caminho, formato="parquet"):
    pdf = df.toPandas()
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    getattr(pdf, "to_" + formato)(caminho, index=False) if formato != "json" else pdf.to_json(caminho, orient="records", lines=True, force_ascii=False)
    return caminho


LOJAS = pd.DataFrame({"loja_id": range(1, 13),
                      "cidade": ["Porto Alegre", "Pelotas", "Caxias do Sul", "Santa Maria", "Passo Fundo", "Canoas",
                                 "Florianópolis", "Joinville", "Blumenau", "Curitiba", "Londrina", "Maringá"],
                      "estado": ["RS"] * 6 + ["SC"] * 3 + ["PR"] * 3,
                      "area_m2": [2200, 1500, 1800, 1300, 1200, 1600, 2000, 1700, 1400, 2500, 1600, 1500]})
CATEGORIAS = {"hortifruti": 6.5, "padaria": 8.0, "bebidas": 9.5, "limpeza": 14.0, "carnes": 38.0, "laticínios": 11.0,
              "mercearia": 12.0, "higiene": 15.0}


def _produtos(r):
    linhas, pid = [], 1
    for cat, preco in CATEGORIAS.items():
        for k in range(25):
            linhas.append((pid, f"{cat}_{k + 1:02d}", cat, round(float(preco * r.lognormal(0, .35)), 2)))
            pid += 1
    return pd.DataFrame(linhas, columns=["produto_id", "nome", "categoria", "preco"])


def gerar_dados(n_vendas=2_000_000, semente=10, forcar=False):
    """Gera os arquivos de estudo uma vez (cerca de 30 MB). Devolve um dicionário com os caminhos."""
    caminhos = {"vendas": DADOS / "vendas.parquet", "produtos": DADOS / "produtos.csv", "lojas": DADOS / "lojas.csv",
                "logs": DADOS / "acessos.log", "avaliacoes": DADOS / "avaliacoes.csv", "sensores": DADOS / "sensores"}
    if not forcar and all(Path(p).exists() for p in caminhos.values()):
        return caminhos
    r = np.random.default_rng(semente)
    prod = _produtos(r)
    prod.to_csv(caminhos["produtos"], index=False)
    LOJAS.to_csv(caminhos["lojas"], index=False)
    peso_loja = LOJAS["area_m2"].to_numpy() / LOJAS["area_m2"].sum()
    loja = r.choice(LOJAS["loja_id"], n_vendas, p=peso_loja)
    produto = r.integers(1, len(prod) + 1, n_vendas)
    produto[r.random(n_vendas) < 0.15] = 3                         # um produto campeão (assimetria de chaves)
    dia = pd.Timestamp("2025-01-01") + pd.to_timedelta(r.integers(0, 365, n_vendas), unit="D")
    # lojas de shopping (capitais) vendem mais no fim de semana: parte das vendas é empurrada para o sábado
    shopping = np.isin(loja, [1, 7, 10])
    empurra = shopping & (r.random(n_vendas) < .35)
    dia = pd.DatetimeIndex(dia)
    dia = dia.where(~empurra, dia + pd.to_timedelta((5 - dia.dayofweek) % 7, unit="D"))
    dia = dia.where(dia.year == 2025, dia - pd.Timedelta(days=7))
    qtd = r.integers(1, 6, n_vendas)
    preco = prod.set_index("produto_id").loc[produto, "preco"].to_numpy()
    desconto = np.where(r.random(n_vendas) < .1, .15, 0)
    # clientes diferentes: alguns compram muito e com cestas maiores, o ano todo (dá sinal para prever o 4º trimestre)
    peso_cli = r.lognormal(0, 1.0, 50000)
    cliente = r.choice(np.arange(1, 50001), n_vendas, p=peso_cli / peso_cli.sum())
    qtd = np.clip(qtd + (peso_cli[cliente - 1] > np.quantile(peso_cli, .8)) * r.integers(0, 4, n_vendas), 1, 9)
    pd.DataFrame({"venda_id": np.arange(1, n_vendas + 1), "data": dia, "loja_id": loja, "produto_id": produto,
                  "quantidade": qtd, "valor": np.round(qtd * preco * (1 - desconto), 2),
                  "cliente_id": cliente}).to_parquet(caminhos["vendas"], index=False)
    paginas = ["/", "/ofertas", "/produto", "/carrinho", "/checkout", "/login", "/busca"]
    with open(caminhos["logs"], "w", encoding="utf-8") as f:
        for i in range(120_000):
            ip = f"10.{r.integers(0, 4)}.{r.integers(0, 256)}.{r.integers(1, 255)}"
            pag = r.choice(paginas, p=[.25, .2, .25, .12, .06, .07, .05])
            status = r.choice([200, 200, 200, 200, 304, 404, 500], p=[.6, .1, .1, .1, .05, .04, .01])
            f.write(f'{ip} - - [2025-03-{1 + i // 4000:02d} {i % 24:02d}:{i % 60:02d}:{(i * 7) % 60:02d}] "GET {pag} HTTP/1.1" {status} {int(r.integers(200, 9000))}\n')
    usuarios, itens = 800, len(prod)
    gosto = r.normal(0, 1, (usuarios, 4)); perfil = r.normal(0, 1, (itens, 4))
    pares = {(int(u), int(i)) for u, i in zip(r.integers(0, usuarios, 30000), r.integers(0, itens, 30000))}
    av = [(u + 1, i + 1, float(np.clip(np.round(3 + gosto[u] @ perfil[i] * .8 + r.normal(0, .5)), 1, 5))) for u, i in pares]
    pd.DataFrame(av, columns=["usuario_id", "produto_id", "nota"]).to_csv(caminhos["avaliacoes"], index=False)
    pasta = caminhos["sensores"]; pasta.mkdir(exist_ok=True)
    for lote in range(6):                                         # 6 micro-lotes de leituras de freezers
        with open(pasta / f"lote_{lote:02d}.json", "w", encoding="utf-8") as f:
            for k in range(500):
                minuto = lote * 10 + int(r.integers(0, 10)) - (int(r.integers(0, 15)) if r.random() < .05 else 0)
                freezer = f"F{int(r.integers(1, 9))}"
                temp = r.normal(-18, 1.2) + (9 if (lote >= 3 and freezer == "F3") else 0)   # o F3 pifa no lote 3
                f.write(json.dumps({"freezer": freezer, "loja_id": int(r.integers(1, 13)),
                                    "minuto": max(minuto, 0), "temperatura": round(float(temp), 2)}) + "\n")
    return caminhos


TEXTO_OFERTAS = """oferta de arroz e feijão na loja de porto alegre
oferta de carne para churrasco no fim de semana
arroz integral e feijão preto em promoção
churrasco com carne de primeira e carvão em oferta
leite e pão na padaria com desconto para clientes
promoção de bebidas para o churrasco de domingo"""
