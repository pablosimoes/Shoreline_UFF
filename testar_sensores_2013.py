"""Mede o desvio entre sensores usando o ano de sobreposição.

Em 2013 o arquivo do INPE tem cenas de Landsat 7 (ETM+) e de Landsat 8
(OLI) sobre a Baía de Guanabara. Extrair a linha de costa de 2013 duas
vezes, uma com cada sensor, isola o viés instrumental: a costa é a mesma,
então qualquer diferença sistemática vem da diferença de banda e
radiometria entre os sensores.

Isso importa porque um degrau na transição de sensor se confunde com erosão
real numa regressão de décadas. Se as duas linhas coincidirem, a série é
homogênea. Se houver desvio, ele tem de ser corrigido antes de calcular
qualquer taxa.

NÃO precisa do modelo de maré: a comparação é entre dois conjuntos de cenas
do mesmo ano, e o efeito da maré entra como dispersão em ambos, não como
diferença entre eles. Precisa de rede, para baixar os pixels.

    python testar_sensores_2013.py
"""

from __future__ import annotations

import logging

import numpy as np

from costa_br import composite, imagery, waterline
from costa_br.catalog import get_catalog

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("sensores")

BBOX = (-43.20, -22.95, -43.10, -22.87)
ANO = 2013
RESOLUCAO = 30.0
MAX_NUVEM_CENA = 60.0
MAX_NUVEM_ROI = 0.40


def compor(cenas, grade, etiqueta):
    """Carrega as cenas, compõe a mediana e extrai a linha."""
    rasters = []
    for cena in cenas:
        try:
            raster = imagery.load_mndwi(cena, grade)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s falhou: %s", cena.item_id, exc)
            continue
        inutil = raster.cloud_fraction_roi()
        if inutil > MAX_NUVEM_ROI:
            log.info("%s descartada (%.0f%% da ROI sem dado)",
                     cena.item_id, 100 * inutil)
            continue
        rasters.append(raster)
        log.info("%s aproveitada (%.0f%% sem dado)",
                 cena.item_id, 100 * inutil)

    if len(rasters) < 2:
        log.error("%s: apenas %d cena(s) aproveitável(is)", etiqueta, len(rasters))
        return None, None, None

    comp = composite.median_composite(
        rasters,
        year=ANO,
        tide_values=np.zeros(len(rasters)),   # irrelevante nesta comparação
        tide_window=(0.0, 0.0),
        min_count=2,
    )
    linhas, _, limiares, separabilidade = waterline.extract_waterline(
        comp.mndwi,
        grade,
        valid=comp.valid(2),
        attributes={"sensor": etiqueta},
    )
    log.info(
        "%s: %d cenas, limiar %.3f, separabilidade %.2f, %d linha(s), %.0f m",
        etiqueta, comp.n_scenes, limiares.value, separabilidade,
        len(linhas), linhas.length.sum() if len(linhas) else 0.0,
    )
    return linhas, comp, limiares


def desvio_entre(linhas_a, linhas_b, passo=30.0):
    """Distância de pontos da linha A até a linha B, em metros.

    Amostra a linha mais longa de A a cada ``passo`` metros e mede a
    distância até a geometria de B. Não tem sinal (é distância), então o
    diagnóstico de viés vem da distribuição: uma mediana bem acima de zero
    com dispersão pequena indica deslocamento sistemático; mediana pequena
    indica coincidência.
    """
    from shapely.geometry import Point
    from shapely.ops import unary_union

    maior_a = max(linhas_a.geometry, key=lambda g: g.length)
    todas_b = unary_union(list(linhas_b.geometry))

    n = max(2, int(maior_a.length // passo))
    distancias = []
    for i in range(n + 1):
        ponto = maior_a.interpolate(min(i * passo, maior_a.length))
        distancias.append(todas_b.distance(Point(ponto)))
    return np.asarray(distancias, dtype="float64")


def main() -> int:
    catalogo = get_catalog("inpe")
    cenas = catalogo.search(
        bbox=BBOX,
        start=f"{ANO}-01-01",
        end=f"{ANO}-12-31",
        max_cloud=MAX_NUVEM_CENA,
    )
    por_sensor = {"landsat-7": [], "landsat-8": []}
    for cena in cenas:
        if cena.platform in por_sensor:
            por_sensor[cena.platform].append(cena)

    print()
    for nome, lista in por_sensor.items():
        print(f"{nome}: {len(lista)} cenas com nuvem <= {MAX_NUVEM_CENA:.0f}%")
    print()

    if min(len(v) for v in por_sensor.values()) < 2:
        print("Cenas insuficientes em um dos sensores. Aumente MAX_NUVEM_CENA")
        print("ou use outro ano de sobreposição (1999 a 2011 tem L5 e L7).")
        return 1

    grade = imagery.target_grid(BBOX, resolution=RESOLUCAO)
    print(f"grade: {grade.crs} {grade.width}x{grade.height} a {grade.resolution:.0f} m\n")

    # Processa TODOS os sensores antes de decidir. A primeira versão disto
    # dava return no primeiro que falhasse, então o segundo nunca rodava e
    # a falha parecia específica de um sensor quando era geral.
    resultados = {}
    for nome, lista in por_sensor.items():
        print(f"--- {nome}")
        linhas, comp, limiares = compor(lista, grade, nome)
        if linhas is not None and len(linhas) > 0:
            resultados[nome] = (linhas, comp, limiares)
        else:
            print(f"{nome}: não produziu linha")
        print()

    faltando = [n for n in por_sensor if n not in resultados]
    if faltando:
        print("=" * 64)
        print("Sem linha para: " + ", ".join(faltando))
        print("A comparação entre sensores precisa dos dois. Se a falha for")
        print("igual nos dois, o problema não é do sensor: rode")
        print("  python diagnosticar_leitura.py")
        return 1

    l7 = resultados["landsat-7"][0]
    l8 = resultados["landsat-8"][0]

    d = desvio_entre(l7, l8)
    print("=" * 64)
    print("DESVIO ENTRE SENSORES, mesmo ano, mesma costa")
    print("=" * 64)
    print(f"pontos comparados   : {d.size}")
    print(f"mediana             : {np.median(d):7.1f} m")
    print(f"media               : {d.mean():7.1f} m")
    print(f"percentil 90        : {np.percentile(d, 90):7.1f} m")
    print(f"maximo              : {d.max():7.1f} m")
    print()
    print(f"limiar L7           : {resultados['landsat-7'][2].value:+.3f}")
    print(f"limiar L8           : {resultados['landsat-8'][2].value:+.3f}")
    print()
    meio_pixel = RESOLUCAO / 2
    if np.median(d) < meio_pixel:
        print(f"LEITURA: mediana abaixo de meio pixel ({meio_pixel:.0f} m).")
        print("Os sensores concordam. A serie pode ser tratada como homogenea.")
    elif np.median(d) < RESOLUCAO * 2:
        print(f"LEITURA: desvio de {np.median(d):.0f} m, entre meio pixel e dois")
        print("pixels. Pequeno, mas verifique se e sistematico antes de")
        print("calcular taxas sobre a transicao de 2013.")
    else:
        print(f"LEITURA: desvio de {np.median(d):.0f} m, acima de dois pixels.")
        print("Ha vies instrumental relevante. Calcular tendencia de 1989 a")
        print("2025 sem corrigir isso misturaria o degrau de sensor com")
        print("erosao real. Opcoes: calcular taxas por era de sensor")
        print("separadamente, ou estimar o offset neste ano e aplicar.")

    saida = "saida/sensores_2013"
    import pathlib

    pathlib.Path(saida).mkdir(parents=True, exist_ok=True)
    for nome, (linhas, _, _) in resultados.items():
        destino = f"{saida}/linha_2013_{nome.replace('-', '')}.gpkg"
        linhas.to_file(destino, driver="GPKG")
        print(f"\ngravado: {destino}")
    print("Abra os dois no QGIS e olhe onde elas divergem: divergencia")
    print("concentrada em trecho de praia e diferente de divergencia espalhada.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
