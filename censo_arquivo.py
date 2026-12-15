import pandas as pd
from pystac_client import Client

from costa_br.catalog import INPE_STAC, parse_product_id

busca = Client.open(INPE_STAC).search(
    collections=["landsat-2"],
    bbox=[-43.20, -22.95, -43.10, -22.87],
    datetime="1984-01-01/2025-12-31",
)

linhas = []
for item in busca.items():
    try:
        info = parse_product_id(item.id)
    except ValueError:
        continue
    linhas.append({
        "ano": info["acquired"].year,
        "plataforma": info["platform"],
        "pathrow": f'{info["wrs_path"]}/{info["wrs_row"]:03d}',
        "nuvem": item.properties.get("eo:cloud_cover", 100.0),
    })

df = pd.DataFrame(linhas)
print(f"{len(df)} cenas no total\n")

print("--- path/row que intersectam o ROI")
print(df["pathrow"].value_counts().to_string(), "\n")

print("--- cenas por ano e plataforma (todas)")
print(df.pivot_table(index="ano", columns="plataforma",
                     values="nuvem", aggfunc="size", fill_value=0).to_string(), "\n")

print("--- cenas por ano com nuvem <= 80%")
util = df[df["nuvem"] <= 80]
print(util.groupby("ano").size().to_string(), "\n")

print("--- anos com menos de 3 cenas aproveitaveis (mediana nao robusta)")
contagem = util.groupby("ano").size()
print(contagem[contagem < 3].to_string() or "nenhum")