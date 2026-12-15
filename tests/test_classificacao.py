"""Testes da classificação continente / massa d'água e do filtro de contraste.

O que estes testes guardam é a razão de ser da reescrita: em estuário
túrbido o Otsu de duas classes escorrega para dentro do corpo d'água quando
o continente ocupa pouco da ROI, e a fração de continente na ROI VÁLIDA
muda de ano para ano com a máscara de nuvem. O teste
:func:`test_multiotsu_nao_pula_para_dentro_da_agua` é o que trava isso.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from rasterio.transform import from_origin

from costa_br.imagery import Grid
from costa_br.waterline import (
    MNDWI_PIVO,
    classificar,
    contraste_das_linhas,
    extract_waterline,
)

#: O k-médias usa scikit-learn, que é dependência OPCIONAL: o método padrão
#: ('multiotsu') não precisa dele. Sem o pacote, estes testes pulam em vez de
#: falhar — uma instalação mínima tem de passar na suíte inteira.
precisa_sklearn = pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None,
    reason="k-médias precisa de scikit-learn (pip install scikit-learn)",
)

RES = 30.0
LADO = 300

#: valores típicos de MNDWI e NDVI das classes de um estuário de mangue
MANGUE = (-0.35, 0.70)
AREIA = (-0.15, 0.12)
TURVA = (0.10, -0.10)
LIMPA = (0.48, -0.45)
SIGMA = 0.09


def grade(lado: int = LADO) -> Grid:
    return Grid(
        crs="EPSG:32723",
        transform=from_origin(600000, 7500000, RES, RES),
        width=lado,
        height=lado,
        resolution=RES,
    )


def cena_em_faixas(faixas, seed: int = 5):
    """Imagem de faixas verticais. ``faixas`` é [((mndwi, ndvi), largura), ...]."""
    rng = np.random.default_rng(seed)
    mndwi, ndvi = [], []
    for (mu_m, mu_v), largura in faixas:
        mndwi.append(np.full((LADO, largura), mu_m))
        ndvi.append(np.full((LADO, largura), mu_v))
    m = np.concatenate(mndwi, axis=1) + rng.normal(0, SIGMA, (LADO, sum(f[1] for f in faixas)))
    v = np.concatenate(ndvi, axis=1) + rng.normal(0, SIGMA, m.shape)
    return np.clip(m, -1, 1).astype("float32"), np.clip(v, -1, 1).astype("float32")


# ---------------------------------------------------------------------------
# O problema que motivou a reescrita
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("largura_mangue", [90, 60, 36, 15])
def test_multiotsu_nao_pula_para_dentro_da_agua(largura_mangue):
    """Com pouco continente, o Otsu de 2 classes escorrega; o multi-Otsu não.

    A fronteira verdadeira é a borda do mangue. Conforme ela encolhe na ROI,
    o Otsu de duas classes passa a partir água turva contra água limpa, que
    é uma fronteira DENTRO do corpo d'água.
    """
    resto = LADO - largura_mangue
    mndwi, _ = cena_em_faixas(
        [(MANGUE, largura_mangue), (TURVA, resto // 2), (LIMPA, resto - resto // 2)]
    )
    contato = (MANGUE[0] + TURVA[0]) / 2
    interno = (TURVA[0] + LIMPA[0]) / 2

    multi = classificar(mndwi, metodo="multiotsu", k=3)
    assert multi.confiavel
    assert abs(multi.limiar - contato) < abs(multi.limiar - interno), (
        f"multi-Otsu caiu em {multi.limiar:+.3f}, mais perto da fronteira "
        f"interna da água ({interno:+.3f}) que do contato ({contato:+.3f})"
    )
    # e o limiar quase não se move com a proporção
    assert multi.limiar < MNDWI_PIVO


def test_otsu_de_duas_classes_realmente_escorrega():
    """Documenta o defeito. Se este teste parar de falhar, o cenário mudou."""
    mndwi, _ = cena_em_faixas([(MANGUE, 24), (TURVA, 150), (LIMPA, 126)])
    simples = classificar(mndwi, metodo="otsu")
    contato = (MANGUE[0] + TURVA[0]) / 2
    interno = (TURVA[0] + LIMPA[0]) / 2
    assert abs(simples.limiar - interno) < abs(simples.limiar - contato)


def test_limiar_estavel_quando_a_pluma_cresce():
    """Entre anos, só o que muda é a extensão da água turva."""
    limiares = []
    for turva in (40, 90, 140, 190):
        mndwi, _ = cena_em_faixas(
            [(MANGUE, 60), (TURVA, turva), (LIMPA, LADO - 60 - turva)]
        )
        limiares.append(classificar(mndwi, metodo="multiotsu", k=3).limiar)
    assert np.ptp(limiares) < 0.05, f"limiares {limiares}"


# ---------------------------------------------------------------------------
# A rotulagem
# ---------------------------------------------------------------------------


def test_mangue_e_areia_ficam_os_dois_no_continente():
    """Duas classes de continente: o corte tem de ser no MAIOR vão, não no
    limiar mais baixo. Cortar no mais baixo jogaria a areia para a água."""
    mndwi, ndvi = cena_em_faixas([(MANGUE, 90), (AREIA, 60), (LIMPA, 150)])
    cl = classificar(mndwi, metodo="multiotsu", k=3)
    assert cl.confiavel
    assert cl.grupos_agua == (2,), f"grupos de água {cl.grupos_agua}"
    # a areia (MNDWI -0,15) tem de estar fora da água
    assert cl.limiar > AREIA[0]


def test_so_agua_e_marcado_como_nao_confiavel():
    """ROI oceânica: não há continente, e inventar um é o pior erro possível."""
    mndwi, _ = cena_em_faixas([(LIMPA, 150), ((0.40, -0.40), 150)])
    cl = classificar(mndwi, metodo="multiotsu", k=3)
    assert not cl.confiavel
    assert "água" in cl.motivo


def test_so_continente_e_marcado_como_nao_confiavel():
    mndwi, _ = cena_em_faixas([(MANGUE, 150), (AREIA, 150)])
    cl = classificar(mndwi, metodo="multiotsu", k=3)
    assert not cl.confiavel
    assert "continente" in cl.motivo


@precisa_sklearn
def test_ndvi_puxa_vegetacao_para_o_continente():
    """Mangue alagado: MNDWI sobe, mas o NDVI continua denunciando vegetação."""
    mangue_alagado = (0.05, 0.65)
    mndwi, ndvi = cena_em_faixas([(mangue_alagado, 90), (LIMPA, 210)])
    com_ndvi = classificar(
        {"mndwi": mndwi, "ndvi": ndvi}, metodo="kmeans", k=2
    )
    # a vegetação não pode acabar rotulada como água
    assert com_ndvi.grupos_agua == (1,)


@precisa_sklearn
def test_kmeans_de_um_atributo_reproduz_o_multiotsu():
    """Em uma dimensão os dois otimizam o mesmo critério."""
    mndwi, _ = cena_em_faixas([(MANGUE, 90), (TURVA, 100), (LIMPA, 110)])
    a = classificar(mndwi, metodo="multiotsu", k=3)
    b = classificar(mndwi, metodo="kmeans", k=3)
    assert abs(a.limiar - b.limiar) < 0.02, f"{a.limiar:+.3f} vs {b.limiar:+.3f}"


@precisa_sklearn
def test_padronizar_muda_o_agrupamento_multiatributo():
    """Escalonamento não é detalhe: muda a distância euclidiana."""
    mndwi, ndvi = cena_em_faixas([(MANGUE, 90), (TURVA, 100), (LIMPA, 110)])
    atributos = {"mndwi": mndwi, "ndvi": ndvi}
    com = classificar(atributos, metodo="kmeans", k=3, padronizar=True)
    sem = classificar(atributos, metodo="kmeans", k=3, padronizar=False)
    assert com.metodo.endswith("-z")
    assert not sem.metodo.endswith("-z")
    assert com.confiavel and sem.confiavel


def test_poucos_pixels_nao_quebra():
    minusculo = np.full((20, 20), 0.3, dtype="float32")
    cl = classificar(minusculo, metodo="multiotsu", k=3)
    assert not cl.confiavel
    assert "válidos" in cl.motivo


# ---------------------------------------------------------------------------
# Contraste
# ---------------------------------------------------------------------------


def _contraste_de(campo_1d):
    """Extrai a linha de um perfil e devolve o contraste medido nela."""
    g = grade()
    mndwi = np.tile(np.asarray(campo_1d, dtype="float64"), (LADO, 1)).astype("float32")
    linhas, _, _, _ = extract_waterline(
        mndwi, g, method="otsu", min_waterbody_area=3e5, min_island_area=3e5,
        valid=np.ones_like(mndwi, dtype=bool),
    )
    assert len(linhas) >= 1 and "contraste" in linhas.columns
    return float(linhas["contraste"].max())


def test_contraste_separa_margem_de_pluma():
    """Margem é degrau; borda de pluma é rampa. A medida tem de ver isso.

    O que importa não é o valor absoluto e sim a ORDEM DE GRANDEZA entre os
    dois casos — é ela que torna possível escolher um corte sem precisar de
    calibração fina. Medido aqui, a razão passa de 50 vezes.
    """
    xs = np.arange(LADO)
    # margem de verdade: degrau de 0,80 em um pixel
    degrau = np.where(xs < 150, -0.35, 0.45)
    # borda de pluma: a mesma variação espalhada por 200 pixels (6 km)
    rampa = -0.35 + np.clip((xs - 50) / 200.0, 0, 1) * 0.80

    c_degrau = _contraste_de(degrau)
    c_rampa = _contraste_de(rampa)
    assert c_degrau > 20 * c_rampa, (
        f"degrau {c_degrau:.3f} vs rampa {c_rampa:.3f} MNDWI/100 m"
    )
    # e o degrau fica na ordem de 1 MNDWI por 100 m
    assert 0.3 < c_degrau < 3.0


def test_contraste_minimo_descarta_linha_fraca():
    g = grade()
    mndwi, _ = cena_em_faixas([(MANGUE, 150), (LIMPA, 150)])
    base, _, _, _ = extract_waterline(
        mndwi, g, method="otsu", min_waterbody_area=3e5, min_island_area=3e5,
        valid=np.ones_like(mndwi, dtype=bool),
    )
    assert len(base) >= 1
    # um corte absurdamente alto tem de levar tudo
    filtrado, _, _, _ = extract_waterline(
        mndwi, g, method="otsu", min_waterbody_area=3e5, min_island_area=3e5,
        valid=np.ones_like(mndwi, dtype=bool), contraste_minimo=1e6,
    )
    assert len(filtrado) == 0


def test_contraste_de_lista_vazia_nao_quebra():
    import geopandas as gpd

    vazio = gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs="EPSG:32723")
    saida = contraste_das_linhas(vazio, np.zeros((10, 10)), grade(10))
    assert saida.size == 0


# ---------------------------------------------------------------------------
# Integração com extract_waterline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "metodo, usa_ndvi",
    [
        ("otsu", False),
        ("multiotsu", False),
        pytest.param("kmeans", True, marks=precisa_sklearn),
    ],
)
def test_extract_waterline_aceita_os_tres_metodos(metodo, usa_ndvi):
    g = grade()
    mndwi, ndvi = cena_em_faixas([(MANGUE, 90), (TURVA, 100), (LIMPA, 110)])
    valido = np.ones_like(mndwi, dtype=bool)
    linhas, agua, limiares, sep = extract_waterline(
        mndwi, g, method=metodo,
        atributos_extra={"ndvi": ndvi} if usa_ndvi else None,
        min_waterbody_area=3e5, min_island_area=3e5, valid=valido,
    )
    assert agua.shape == mndwi.shape
    assert np.isfinite(limiares.value)
    assert 0.0 <= sep <= 1.0
    if metodo != "otsu":
        assert limiares.classificacao is not None


@precisa_sklearn
def test_kmeans_sem_sklearn_da_recado_util():
    """Se o scikit-learn sumir, a mensagem tem de dizer o que fazer."""
    import costa_br.waterline as W

    fonte = Path(W.__file__).read_text(encoding="utf-8")
    assert "pip install scikit-learn" in fonte


def test_otsu_continua_identico_ao_comportamento_antigo():
    """O caminho histórico não pode ter mudado de resultado."""
    from costa_br.waterline import bimodality, compute_threshold

    g = grade()
    mndwi, _ = cena_em_faixas([(MANGUE, 120), (LIMPA, 180)])
    valido = np.ones_like(mndwi, dtype=bool)
    _, _, limiares, sep = extract_waterline(
        mndwi, g, method="otsu", min_waterbody_area=3e5,
        min_island_area=3e5, valid=valido,
    )
    direto = compute_threshold(mndwi, method="otsu")
    assert limiares.value == pytest.approx(direto.value)
    assert sep == pytest.approx(bimodality(mndwi, direto.value))
