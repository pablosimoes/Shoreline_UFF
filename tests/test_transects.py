"""Testes de transectos, taxas e correção de maré."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import LineString

from costa_br.correct import correct_distances, estimate_slope, runup_offset
from costa_br.transects import (
    generate_transects,
    intersect,
    rates,
    remove_outliers,
)

CRS = "EPSG:32723"
TREND = -0.5
SLOPE = 0.05


def serie_sintetica(seed=5, n_por_ano=6, anos=range(1990, 2021)):
    """Linhas anuais com tendência e deslocamento de maré conhecidos."""
    import geopandas as gpd

    rng = np.random.default_rng(seed)
    registros, obs = [], 0
    for ano in anos:
        for _ in range(n_por_ano):
            mare = 0.55 * np.sin(rng.uniform(0, 2 * np.pi))
            # maré alta empurra a linha d'água para TERRA (x menor)
            x = (
                300
                + TREND * (ano - 1990)
                - mare / SLOPE
                + rng.normal(0, 8)
            )
            registros.append(
                {
                    "geometry": LineString([(x, -200), (x, 1200)]),
                    "year": ano,
                    "obs": obs,
                    "tide_msl": mare,
                }
            )
            obs += 1
    return gpd.GeoDataFrame(registros, crs=CRS)


def medir(linhas):
    import geopandas as gpd  # noqa: F401

    base = LineString([(0, 0), (0, 1000)])
    transectos = generate_transects(
        base, spacing=500, length=900, offset=-150, flip=True
    )
    tabela = intersect(transectos, linhas, label_field="obs")
    return tabela.merge(linhas[["obs", "year", "tide_msl"]], on="obs")


def test_transecto_aponta_para_o_mar_com_flip():
    base = LineString([(0, 0), (0, 1000)])
    sem = generate_transects(base, spacing=500, length=100, offset=0)
    com = generate_transects(base, spacing=500, length=100, offset=0, flip=True)
    assert sem[0].bearing[0] == pytest.approx(-1.0)
    assert com[0].bearing[0] == pytest.approx(1.0)


def test_sem_cruzamento_avisa_em_vez_de_quebrar():
    """Transecto no sentido errado devolve tabela vazia com colunas."""
    base = LineString([(0, 0), (0, 1000)])
    transectos = generate_transects(base, spacing=500, length=100, offset=0)
    tabela = intersect(transectos, serie_sintetica(), label_field="obs")
    assert tabela.empty
    assert "distance" in tabela.columns


def test_distancia_corresponde_a_geometria():
    medida = medir(serie_sintetica())
    assert not medida.empty
    assert set(medida["n_hits"]) == {1}


def test_remove_outliers_nao_come_a_tendencia():
    """Regressão do bug que achatava a erosão.

    MAD sobre valores brutos remove o primeiro e o último ano de uma série
    com tendência, porque são os mais distantes da mediana, e a taxa cai de
    -0,5 para -0,33 m/ano. O MAD tem de ser calculado sobre os resíduos.
    """
    import pandas as pd

    anos = np.arange(1990, 2021, dtype=float)
    distancia = 450.0 + TREND * (anos - 1990)
    frame = pd.DataFrame(
        {
            "transect_id": 0,
            "year": anos,
            "distance": distancia,
            "x": 0.0,
            "y": 0.0,
        }
    )
    sobre_residuos = remove_outliers(frame, time_field="year")
    assert not sobre_residuos["is_outlier"].any()

    taxa = rates(frame, time_field="year", column="distance")
    assert taxa["lrr"].iloc[0] == pytest.approx(TREND, abs=1e-6)


def test_taxa_recupera_a_tendencia():
    medida = medir(serie_sintetica())
    anual = medida.groupby(["transect_id", "year"], as_index=False)[
        "distance"
    ].median()
    anual["x"] = 0.0
    anual["y"] = 0.0
    taxa = rates(anual, time_field="year", column="distance")
    assert taxa["lrr"].mean() == pytest.approx(TREND, abs=0.2)
    assert taxa["n"].min() >= 25


def test_declividade_estimada_a_partir_dos_dados():
    medida = medir(serie_sintetica())
    um = medida[medida["transect_id"] == 0].sort_values("obs")
    tan_beta, diag = estimate_slope(um["tide_msl"], um["distance"])
    assert tan_beta == pytest.approx(SLOPE, rel=0.15)
    assert diag["variance_reduction"] > 0.2


def test_declividade_recusa_quando_nao_ha_sinal():
    """Sem maré na série, não se estima declividade — devolve nan."""
    rng = np.random.default_rng(0)
    mare = np.zeros(40)
    distancia = 450 + rng.normal(0, 8, 40)
    tan_beta, diag = estimate_slope(mare, distancia)
    assert np.isnan(tan_beta)
    assert "reason" in diag


def test_declividade_recusa_serie_curta():
    tan_beta, diag = estimate_slope([0.1, -0.1, 0.2], [450, 455, 448])
    assert np.isnan(tan_beta)
    assert "reason" in diag


def test_correcao_de_mare_tem_o_sinal_certo():
    """Maré acima do alvo encurta a distância medida; a correção devolve."""
    import pandas as pd

    frame = pd.DataFrame(
        {"transect_id": [0, 0], "tide_msl": [0.5, -0.5], "distance": [440.0, 460.0]}
    )
    corrigido = correct_distances(frame, slope=SLOPE)
    assert corrigido["distance_corrected"].iloc[0] == pytest.approx(450.0)
    assert corrigido["distance_corrected"].iloc[1] == pytest.approx(450.0)


def test_correcao_reduz_dispersao_da_tendencia():
    """O argumento central: a correção melhora a PRECISÃO da taxa.

    O ganho é em dispersão, não em exatidão: as duas estimativas são
    centradas na verdade (a maré é simétrica, logo não enviesa a média), e o
    que a correção faz é reduzir o espalhamento entre realizações. Afirmar
    ganho de exatidão com uma dúzia de sementes seria ler ruído.
    """
    brutos, corrigidos = [], []
    for seed in range(12):
        medida = medir(serie_sintetica(seed=seed))
        medida = correct_distances(medida, slope=SLOPE)
        for coluna, destino in (
            ("distance", brutos),
            ("distance_corrected", corrigidos),
        ):
            anual = medida.groupby(["transect_id", "year"], as_index=False)[
                coluna
            ].median()
            anual["x"] = 0.0
            anual["y"] = 0.0
            destino.append(
                rates(anual, time_field="year", column=coluna)["lrr"].mean()
            )
    assert np.std(corrigidos) < np.std(brutos)
    assert abs(np.mean(brutos) - TREND) < 0.05
    assert abs(np.mean(corrigidos) - TREND) < 0.05


def test_taxa_forte_e_detectada_como_significativa():
    import pandas as pd

    rng = np.random.default_rng(3)
    anos = np.arange(1990, 2021, dtype=float)
    forte = pd.DataFrame(
        {"transect_id": 0, "year": anos,
         "distance": 450 - 2.0 * (anos - 1990) + rng.normal(0, 3, anos.size),
         "x": 0.0, "y": 0.0}
    )
    assert rates(forte, time_field="year")["significant"].iloc[0]


def test_falso_positivo_fica_na_taxa_nominal():
    """Série sem tendência: o IC de 95% tem de errar ~5% das vezes.

    Testar uma única realização aqui não diz nada — com 31 pontos e 10 m de
    ruído o erro padrão da taxa é 0,20 m/ano, então uma em cada vinte
    sementes produz uma tendência "significativa" por acaso. O que se pode
    afirmar é a TAXA de falso positivo.
    """
    import pandas as pd

    anos = np.arange(1990, 2021, dtype=float)
    positivos = 0
    n = 300
    for seed in range(n):
        rng = np.random.default_rng(seed)
        plana = pd.DataFrame(
            {"transect_id": 0, "year": anos,
             "distance": 450 + rng.normal(0, 10, anos.size),
             "x": 0.0, "y": 0.0}
        )
        positivos += bool(rates(plana, time_field="year")["significant"].iloc[0])
    taxa = positivos / n
    assert 0.01 < taxa < 0.12, f"taxa de falso positivo {taxa:.1%}"


def test_espraiamento_empurra_para_terra():
    """O termo de runup é um viés, sempre no mesmo sentido."""
    offset = runup_offset([1.5, 3.5], slope=SLOPE)
    assert np.all(offset < 0)
    assert abs(offset[1]) > abs(offset[0])
