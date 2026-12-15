"""Testes do módulo de imagens, sem rede.

Esta suíte existe porque a primeira versão tinha um bug que derrubava a
leitura de TODAS as cenas, de todos os sensores, e nenhum dos 56 testes
anteriores o pegou: eles operavam só sobre arrays em memória, e nunca
exercitavam `rasterio.Env`, o `WarpedVRT` nem `load_mndwi`.

A lição é que a fronteira com a biblioteca externa é justamente o que
precisa de teste, e ela é testável sem rede: basta escrever um GeoTIFF local
e apontar um `Scene` sintético para ele.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from costa_br.catalog import Scene
from costa_br.imagery import (
    C2_SR_OFFSET,
    C2_SR_SCALE,
    GDAL_ENV,
    _read_to_grid,
    load_mndwi,
    target_grid,
    utm_epsg_for,
)

UTC = dt.timezone.utc
RES = 30.0


def test_gdal_env_e_aceito_pelo_rasterio():
    """Regressão do bug que travava toda leitura.

    GDAL_CACHEMAX é tratado de forma especial pelo rasterio e exige int; a
    string "256" levantava TypeError dentro do Cython, antes de abrir
    qualquer arquivo. O teste é trivial e teria economizado uma sessão de
    depuração.
    """
    with rasterio.Env(**GDAL_ENV):
        pass


@pytest.mark.parametrize("chave", sorted(GDAL_ENV))
def test_cada_chave_do_gdal_env_isolada(chave):
    """Localiza qual chave quebra, se alguma voltar a quebrar."""
    with rasterio.Env(**{chave: GDAL_ENV[chave]}):
        pass


def test_gdal_cachemax_e_inteiro():
    assert isinstance(GDAL_ENV["GDAL_CACHEMAX"], int)
    assert not isinstance(GDAL_ENV["GDAL_CACHEMAX"], bool)


def escrever_banda(caminho, valores, epsg=32723, origem=(600000, 7500000)):
    """GeoTIFF local uint16, para servir de asset falso."""
    altura, largura = valores.shape
    perfil = {
        "driver": "GTiff",
        "height": altura,
        "width": largura,
        "count": 1,
        "dtype": "uint16",
        "crs": f"EPSG:{epsg}",
        "transform": from_origin(origem[0], origem[1], RES, RES),
        "tiled": True,
        "blockxsize": 128,
        "blockysize": 128,
        "compress": "deflate",
    }
    with rasterio.open(caminho, "w", **perfil) as destino:
        destino.write(valores.astype("uint16"), 1)
    return str(caminho)


def cena_sintetica(tmp_path, plataforma="landsat-5", lado=160, nublado=False):
    """Scene apontando para GeoTIFFs locais, com uma costa reta.

    Reproduz a razão de reflectância de superfície em DN do Collection 2:
    água tem verde alto e SWIR baixo; terra o contrário.
    """
    def para_dn(reflectancia):
        return (reflectancia - C2_SR_OFFSET) / C2_SR_SCALE

    agua = np.zeros((lado, lado), dtype=bool)
    agua[:, lado // 2:] = True

    verde = np.where(agua, para_dn(0.09), para_dn(0.07))
    swir = np.where(agua, para_dn(0.02), para_dn(0.22))
    qa = np.zeros((lado, lado), dtype="uint16")
    if nublado:
        qa[: lado // 4, :] = 1 << 3          # nuvem no quarto norte

    assets = {
        "green": escrever_banda(tmp_path / "green.tif", verde),
        "swir16": escrever_banda(tmp_path / "swir16.tif", swir),
        "qa_pixel": escrever_banda(tmp_path / "qa.tif", qa),
    }
    return Scene(
        item_id=f"TESTE_{plataforma}",
        datetime=dt.datetime(2005, 1, 16, 12, 51, tzinfo=UTC),
        platform=plataforma,
        wrs_path=217,
        wrs_row=76,
        cloud_cover=10.0,
        assets=assets,
        bbox=(-43.2, -22.95, -43.1, -22.87),
        backend="teste",
    ), agua


def grade_da_cena(lado=160):
    from costa_br.imagery import Grid

    return Grid(
        crs="EPSG:32723",
        transform=from_origin(600000, 7500000, RES, RES),
        width=lado,
        height=lado,
        resolution=RES,
    )


def test_read_to_grid_le_arquivo_local(tmp_path):
    valores = np.full((160, 160), 12345, dtype="uint16")
    caminho = escrever_banda(tmp_path / "b.tif", valores)
    lido = _read_to_grid(caminho, grade_da_cena())
    assert lido.shape == (160, 160)
    assert int(lido[80, 80]) == 12345


def test_read_to_grid_reamostra_para_a_grade(tmp_path):
    """Grade de 15 m sobre fonte de 30 m: dobra as dimensões."""
    from costa_br.imagery import Grid

    valores = np.full((160, 160), 1000, dtype="uint16")
    caminho = escrever_banda(tmp_path / "b.tif", valores)
    fina = Grid(
        crs="EPSG:32723",
        transform=from_origin(600000, 7500000, 15.0, 15.0),
        width=320,
        height=320,
        resolution=15.0,
    )
    assert _read_to_grid(caminho, fina).shape == (320, 320)


def test_load_mndwi_ponta_a_ponta(tmp_path):
    """O caminho completo: três bandas, máscara, escala, MNDWI."""
    cena, agua = cena_sintetica(tmp_path)
    raster = load_mndwi(cena, grade_da_cena())

    assert raster.mndwi.shape == (160, 160)
    assert raster.valid.all()
    assert raster.cloud_fraction_roi() == pytest.approx(0.0)

    mndwi_agua = raster.mndwi[agua]
    mndwi_terra = raster.mndwi[~agua]
    # (0.09 - 0.02) / (0.09 + 0.02) = +0.636 na água
    assert np.nanmedian(mndwi_agua) == pytest.approx(0.636, abs=0.02)
    # (0.07 - 0.22) / (0.07 + 0.22) = -0.517 na terra
    assert np.nanmedian(mndwi_terra) == pytest.approx(-0.517, abs=0.02)
    assert np.nanmedian(mndwi_agua) > 0 > np.nanmedian(mndwi_terra)


def test_load_mndwi_respeita_a_mascara_de_nuvem(tmp_path):
    cena, _ = cena_sintetica(tmp_path, nublado=True)
    raster = load_mndwi(cena, grade_da_cena())
    assert raster.cloud_fraction_roi() == pytest.approx(0.25, abs=0.02)
    assert np.isnan(raster.mndwi[:40, :]).all()
    assert not np.isnan(raster.mndwi[80, :]).any()


def test_load_mndwi_sem_escala_muda_o_resultado(tmp_path):
    """O fator de escala do C2 não é inócuo numa razão normalizada.

    O código original deixava a escala comentada, calculando o MNDWI sobre
    os DN crus. Como o offset de -0.2 não se cancela, os valores — e logo os
    limiares — ficam diferentes dos da literatura.
    """
    cena, agua = cena_sintetica(tmp_path)
    grade = grade_da_cena()
    com = load_mndwi(cena, grade, apply_scale=True)
    sem = load_mndwi(cena, grade, apply_scale=False)

    # os dois caminhos têm de produzir dado VÁLIDO; a primeira versão deste
    # teste passava porque o caminho sem escala devolvia tudo NaN, o que é
    # "diferente" mas por estar quebrado
    assert com.valid.any() and sem.valid.any()
    assert np.isfinite(com.mndwi[agua]).any()
    assert np.isfinite(sem.mndwi[agua]).any()

    mediana_com = float(np.nanmedian(com.mndwi[agua]))
    mediana_sem = float(np.nanmedian(sem.mndwi[agua]))
    assert abs(mediana_com - mediana_sem) > 0.05, (
        f"com escala {mediana_com:.3f}, sem escala {mediana_sem:.3f}"
    )


def test_load_mndwi_falha_claro_se_falta_banda(tmp_path):
    cena, _ = cena_sintetica(tmp_path)
    del cena.assets["swir16"]
    with pytest.raises(KeyError, match="swir16"):
        load_mndwi(cena, grade_da_cena())


def test_dn_zero_e_tratado_como_preenchimento(tmp_path):
    """DN 0 é fill nas bandas de reflectância, não reflectância de -0.2."""
    lado = 100
    verde = np.full((lado, lado), 12000, dtype="uint16")
    swir = np.full((lado, lado), 9000, dtype="uint16")
    verde[:20, :] = 0                       # faixa sem dado, estilo SLC-off
    assets = {
        "green": escrever_banda(tmp_path / "g.tif", verde),
        "swir16": escrever_banda(tmp_path / "s.tif", swir),
        "qa_pixel": escrever_banda(
            tmp_path / "q.tif", np.zeros((lado, lado), dtype="uint16")
        ),
    }
    cena = Scene(
        item_id="TESTE_FILL",
        datetime=dt.datetime(2005, 1, 16, 12, 51, tzinfo=UTC),
        platform="landsat-7",
        wrs_path=217,
        wrs_row=76,
        cloud_cover=0.0,
        assets=assets,
        bbox=(-43.2, -22.95, -43.1, -22.87),
        backend="teste",
    )
    raster = load_mndwi(cena, grade_da_cena(lado))
    assert not raster.valid[:20, :].any()
    assert raster.valid[50, :].all()


@pytest.mark.parametrize(
    "lon,lat,epsg",
    [
        (-43.2, -22.9, 32723),   # Rio de Janeiro
        (-44.3, -2.5, 32723),    # São Luís
        (-38.5, -3.7, 32724),    # Fortaleza
        (-50.0, 0.0, 32622),     # Macapá, hemisfério norte
    ],
)
def test_fuso_utm_por_posicao(lon, lat, epsg):
    assert utm_epsg_for(lon, lat) == epsg


def test_grade_cobre_o_bbox_pedido():
    from pyproj import Transformer

    bbox = (-43.30, -22.98, -43.10, -22.80)
    grade = target_grid(bbox, resolution=30.0)
    t = Transformer.from_crs("EPSG:4326", grade.crs, always_xy=True)
    xs, ys = t.transform([bbox[0], bbox[2]], [bbox[1], bbox[3]])

    esquerda = grade.transform.c
    topo = grade.transform.f
    direita = esquerda + grade.width * grade.resolution
    base = topo - grade.height * grade.resolution
    assert esquerda <= min(xs) and direita >= max(xs)
    assert base <= min(ys) and topo >= max(ys)
