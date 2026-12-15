"""Testes do catálogo. Nenhum acesso à rede."""

from __future__ import annotations

import datetime as dt

import pytest

from costa_br.catalog import (
    MtlTimeCache,
    estimate_overpass_utc,
    parse_product_id,
    scene_center_time_from_mtl,
)

UTC = dt.timezone.utc


@pytest.mark.parametrize(
    "item_id,plataforma,path,row",
    [
        ("LT05_L2SP_217076_19951223_20200911_02_T1", "landsat-5", 217, 76),
        ("LC08_L2SP_217076_20201227_20210310_02_T2", "landsat-8", 217, 76),
        ("LE07_L2SP_216076_20200322_20200822_02_T1", "landsat-7", 216, 76),
        ("LC09_L2SP_001001_20230101_20230105_02_T1", "landsat-9", 1, 1),
        ("LT04_L2SP_220080_19890215_20200916_02_T1", "landsat-4", 220, 80),
    ],
)
def test_parse_do_product_id(item_id, plataforma, path, row):
    """O STAC do INPE não publica platform nem wrs_path/row.

    Eles têm de sair do identificador do produto.
    """
    info = parse_product_id(item_id)
    assert info["platform"] == plataforma
    assert info["wrs_path"] == path
    assert info["wrs_row"] == row


def test_parse_rejeita_identificador_estranho():
    with pytest.raises(ValueError):
        parse_product_id("S2A_MSIL2A_20200101T000000")
    with pytest.raises(ValueError):
        parse_product_id("LX99_L2SP_217076_20201227_20210310_02_T1")


def test_scene_center_time_do_mtl():
    """SCENE_CENTER_TIME traz 7 dígitos de fração; datetime aceita 6."""
    mtl = {
        "LANDSAT_METADATA_FILE": {
            "IMAGE_ATTRIBUTES": {
                "DATE_ACQUIRED": "2020-12-27",
                "SCENE_CENTER_TIME": "12:51:42.5874250Z",
            }
        }
    }
    stamp = scene_center_time_from_mtl(mtl)
    assert stamp.year == 2020 and stamp.month == 12 and stamp.day == 27
    assert (stamp.hour, stamp.minute, stamp.second) == (12, 51, 42)
    assert stamp.tzinfo is not None


def test_estimativa_de_passagem_bate_com_o_real():
    """Sem o MTL, a hora vem do nó descendente.

    Referência: LC08_L2SP_217076_20200330 passou às 12:51:42Z sobre a Baía
    de Guanabara, segundo o Planetary Computer. A estimativa tem de cair a
    poucos minutos disso — é esse o erro que se aceita quando o MTL falha.
    """
    estimado = estimate_overpass_utc(
        dt.datetime(2020, 3, 30, tzinfo=UTC), longitude=-43.2,
        platform="landsat-8",
    )
    real = dt.datetime(2020, 3, 30, 12, 51, 42, tzinfo=UTC)
    erro_min = abs((estimado - real).total_seconds()) / 60.0
    assert erro_min < 15.0, f"erro de {erro_min:.1f} min"


def test_estimativa_varia_com_a_longitude():
    """Mais a oeste, passagem mais tarde em UTC (4 min por grau)."""
    data = dt.datetime(2020, 3, 30, tzinfo=UTC)
    leste = estimate_overpass_utc(data, -38.0, "landsat-8")
    oeste = estimate_overpass_utc(data, -60.0, "landsat-8")
    delta_h = (oeste - leste).total_seconds() / 3600.0
    assert delta_h == pytest.approx(22.0 / 15.0, abs=0.01)


def test_cache_de_horarios(tmp_path):
    caminho = tmp_path / "horas.json"
    cache = MtlTimeCache(caminho)
    assert cache.get("X") is None
    quando = dt.datetime(2020, 12, 27, 12, 51, 42, tzinfo=UTC)
    cache.set("X", quando)
    cache.flush()
    assert MtlTimeCache(caminho).get("X") == quando


def test_cache_sobrevive_arquivo_corrompido(tmp_path):
    caminho = tmp_path / "horas.json"
    caminho.write_text("isto nao e json")
    cache = MtlTimeCache(caminho)
    assert cache.get("qualquer") is None
