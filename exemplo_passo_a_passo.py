"""Exemplo em células, para rodar no VS Code.

Abra este arquivo e clique em "Run Cell" acima de cada `# %%`, ou use
Shift+Enter. Cada célula roda na Janela Interativa, então as variáveis ficam
disponíveis entre células e você inspeciona os resultados intermediários —
que é a forma de entender onde o pipeline vai bem ou mal.

Rode `python verificar_ambiente.py --tide-dir tide_models` antes disto.
"""

# %% [markdown]
# ## 1. Configuração
# Um ROI pequeno e poucos anos primeiro. Depois que o fluxo inteiro passar,
# aumente. Não comece com 40 anos da costa inteira.

# %%
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

from costa_br.pipeline import Config

config = Config(
    name="guanabara_teste",
    bbox=(-43.20, -22.95, -43.10, -22.87),   # oeste, sul, leste, norte
    year_start=2018,
    year_end=2021,
    backend="inpe",                           # ou "mpc"
    resolution=30.0,
    max_cloud_scene=80.0,                     # nuvem da cena inteira, %
    max_cloud_roi=0.40,                       # fração inutilizável da ROI
    tide_model="EOT20",                       # ou "FES2022"
    tide_directory="tide_models",             # pasta raiz dos modelos
    min_scenes_per_year=3,
    output_dir="saida/guanabara_teste",
)
print(config.bbox, "centro:", config.centre)

# %% [markdown]
# ## 2. Só catálogo e maré
# Segundos, sem baixar pixel. Se algo está errado na configuração, é aqui que
# aparece — e não depois de meia hora de download.

# %%
from costa_br.pipeline import run

resultado = run(config, dry_run=True)
print(resultado.tide_stats.report())
for aviso in resultado.warnings:
    print("AVISO:", aviso)

# %% [markdown]
# ## 3. Quantas cenas por ano, e quantas na janela de maré
# `time_source` diz de onde veio a hora de aquisição: `stac` (publicada),
# `mtl` (lida do metadado) ou `estimated` (órbita). No backend do INPE o
# normal é `mtl`.

# %%
cenas = resultado.scenes
print(cenas.groupby("year")[["in_window"]].agg(["size", "sum"]))
print()
print("origem da hora de aquisição:")
print(cenas["time_source"].value_counts())
print()
print("janela de maré escolhida (m sobre o NMM): %.2f a %.2f"
      % resultado.scenes.attrs["tide_window"])

# %% [markdown]
# ## 4. A distribuição de maré amostrada
# Se o histograma das cenas não cobre a faixa do modelo, a órbita está
# amostrando preferencialmente uma fase da maré, e o produto final sai
# deslocado. É o `tide_bias` do relatório.

# %%
import matplotlib.pyplot as plt

fig, eixo = plt.subplots(figsize=(8, 3.5))
eixo.hist(cenas["tide_msl"].dropna(), bins=24, color="0.7",
          edgecolor="0.3", label="maré das cenas")
baixa, alta = resultado.scenes.attrs["tide_window"]
eixo.axvspan(baixa, alta, color="tab:blue", alpha=0.15,
             label="janela adaptativa")
eixo.axvline(0.0, color="k", ls="--", lw=1, label="nível médio")
eixo.set_xlabel("maré no instante da aquisição (m sobre o NMM)")
eixo.set_ylabel("número de cenas")
eixo.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Pipeline completo
# Agora sim baixa pixel. Comece com o ROI pequeno acima: alguns minutos.

# %%
resultado = run(config)
import pandas as pd

print(pd.DataFrame(resultado.per_year).to_string(index=False))
for aviso in resultado.warnings:
    print("AVISO:", aviso)

# %% [markdown]
# ## 6. Olhar o resultado antes de confiar nele
# Duas colunas importam no resumo: `separability` (abaixo de ~0,3 o limiar de
# Otsu daquele ano é mal definido) e `n_scenes` (com menos de 3, a mediana
# não é robusta).

# %%
linhas = resultado.shorelines
fig, eixo = plt.subplots(figsize=(7, 7))
for ano, grupo in linhas.groupby("year"):
    grupo.plot(ax=eixo, linewidth=1.2, label=str(ano))
eixo.legend(title="ano")
eixo.set_title("linhas de costa anuais")
eixo.set_aspect("equal")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Transectos e taxas
# Precisa de uma baseline: uma linha desenhada em terra, grosso modo paralela
# à costa. Desenhe no QGIS e salve como GeoPackage, no MESMO CRS das linhas
# (veja `linhas.crs`).
#
# O `flip` decide de que lado está o mar. Se `taxas` reclamar que nenhum
# transecto cruzou as linhas, inverta o `flip`.

# %%
print("CRS das linhas:", linhas.crs)

# %%
import geopandas as gpd

from costa_br.pipeline import run_rates

baseline = gpd.read_file("baseline.gpkg").to_crs(linhas.crs)
medidas, taxas = run_rates(
    resultado,
    baseline=baseline,
    spacing=100.0,    # metros entre transectos
    length=600.0,     # comprimento, tem de cruzar a costa em todos os anos
    offset=-150.0,    # recuo da origem para o lado da terra
    flip=False,       # inverta se não cruzar
    slope=0.05,       # tan(beta); None para não corrigir a maré
)
print(taxas[["transect_id", "n", "lrr", "lrr_ci95", "r2", "significant"]]
      .to_string(index=False))

# %% [markdown]
# ## 8. Declividade a partir dos próprios dados
# Em vez de adotar 0,05 no palpite, estime. Se devolver `nan`, a série é
# curta ou a faixa de maré amostrada é pequena demais — e aí é mais honesto
# não corrigir do que corrigir com um número sem sustentação.

# %%
from costa_br.correct import estimate_slope

um = medidas[medidas["transect_id"] == medidas["transect_id"].min()]
tan_beta, diagnostico = estimate_slope(um["tide_msl"], um["distance"])
print("tan(beta) estimado:", tan_beta)
print(diagnostico)
