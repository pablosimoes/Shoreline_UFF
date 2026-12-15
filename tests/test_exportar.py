"""Testes da exportação dos resultados para uma pasta escolhida."""

from __future__ import annotations

import datetime as dt
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from costa_br.exportar import (
    CONTEUDOS,
    FORMATOS,
    copiar_pasta_de_saida,
    escolher_pasta,
    exportar,
)
from costa_br.pipeline import Config, Result

UTC = dt.timezone.utc


@pytest.fixture
def resultado(tmp_path):
    """Resultado sintético, com tudo que a exportação sabe gravar."""
    cfg = Config(
        name="sitio", bbox=(-43.20, -22.95, -43.10, -22.87),
        year_start=2013, year_end=2015,
        output_dir=str(tmp_path / "saida" / "sitio"),
    )
    linhas = gpd.GeoDataFrame(
        {
            "year": [2013, 2014],
            "n_scenes": [8, 9],
            "separability": [0.81, 0.77],   # 12 letras: o shapefile trunca
            "contraste": [0.71, 0.68],
            "confiavel": [True, True],
            "geometry": [
                LineString([(600000, 7480000), (600300, 7480300)]),
                LineString([(600010, 7480000), (600310, 7480300)]),
            ],
        },
        crs="EPSG:32723",
    )
    r = Result(config=cfg)
    r.shorelines = linhas
    r.scenes = pd.DataFrame(
        {
            "item_id": ["A", "B"],
            "datetime": [dt.datetime(2013, 5, 1, tzinfo=UTC),
                         dt.datetime(2014, 6, 1, tzinfo=UTC)],
            "tide_msl": [0.1, -0.2],
            "in_window": [True, True],
            "year": [2013, 2014],
        }
    )
    r.per_year = [
        {"year": 2013, "n_scenes": 8, "threshold": -0.12, "confiavel": True},
        {"year": 2014, "n_scenes": 9, "threshold": -0.13, "confiavel": True},
    ]
    r.warnings = ["um aviso qualquer"]
    return r


# ---------------------------------------------------------------------------


def test_exporta_gpkg_e_tabelas(resultado, tmp_path):
    destino = tmp_path / "entrega"
    arquivos, avisos = exportar(resultado, destino)
    nomes = {a.name for a in arquivos}
    assert "sitio_linhas.gpkg" in nomes
    assert "sitio_cenas.csv" in nomes
    assert "sitio_resumo_anual.csv" in nomes
    assert "sitio_avisos.txt" in nomes
    assert all(a.exists() and a.stat().st_size > 0 for a in arquivos)
    # o GPKG tem de voltar igual
    volta = gpd.read_file(destino / "sitio_linhas.gpkg")
    assert len(volta) == 2
    assert volta.crs.to_epsg() == 32723
    assert "separability" in volta.columns, "GPKG não trunca nome de campo"


def test_cria_a_pasta_se_nao_existir(resultado, tmp_path):
    destino = tmp_path / "nao" / "existe" / "ainda"
    arquivos, _ = exportar(resultado, destino, incluir=("linhas",))
    assert destino.is_dir() and arquivos


def test_geojson_reprojeta_para_wgs84_e_avisa(resultado, tmp_path):
    arquivos, avisos = exportar(
        resultado, tmp_path / "x", formatos=("geojson",), incluir=("linhas",)
    )
    assert arquivos, avisos
    volta = gpd.read_file(arquivos[0])
    assert volta.crs.to_epsg() == 4326
    assert any("WGS84" in a for a in avisos), "a reprojeção tem de ser dita"


def test_shapefile_avisa_o_truncamento(resultado, tmp_path):
    arquivos, avisos = exportar(
        resultado, tmp_path / "x", formatos=("shp",), incluir=("linhas",)
    )
    assert arquivos, avisos
    assert any("separability" in a and "separabil" in a for a in avisos), (
        f"faltou avisar do truncamento: {avisos}"
    )


def test_csv_leva_a_geometria_em_wkt(resultado, tmp_path):
    arquivos, _ = exportar(
        resultado, tmp_path / "x", formatos=("csv",), incluir=("linhas",)
    )
    tabela = pd.read_csv(arquivos[0])
    assert "wkt" in tabela.columns
    assert tabela["wkt"].iloc[0].startswith("LINESTRING")


def test_config_sai_em_json_relegivel(resultado, tmp_path):
    arquivos, _ = exportar(
        resultado, tmp_path / "x", incluir=("config",)
    )
    dados = json.loads(arquivos[0].read_text(encoding="utf-8"))
    assert dados["name"] == "sitio"
    assert Config(**{**dados, "bbox": tuple(dados["bbox"])}).name == "sitio"


def test_varios_formatos_de_uma_vez(resultado, tmp_path):
    arquivos, avisos = exportar(
        resultado, tmp_path / "x", formatos=("gpkg", "geojson", "csv"),
        incluir=("linhas",),
    )
    assert {a.suffix for a in arquivos} == {".gpkg", ".geojson", ".csv"}


def test_sem_linhas_avisa_em_vez_de_quebrar(tmp_path):
    cfg = Config(name="vazio", bbox=(0, 0, 1, 1), year_start=2013, year_end=2014)
    arquivos, avisos = exportar(Result(config=cfg), tmp_path / "x")
    assert arquivos == []
    assert any("não produziu linhas" in a for a in avisos)


def test_nao_sobrescreve_quando_pedido(resultado, tmp_path):
    destino = tmp_path / "x"
    exportar(resultado, destino, incluir=("linhas",))
    arquivos, avisos = exportar(
        resultado, destino, incluir=("linhas",), sobrescrever=False
    )
    assert arquivos == []
    assert any("já existe" in a for a in avisos)


def test_formato_desconhecido_explica(resultado, tmp_path):
    with pytest.raises(ValueError, match="formato"):
        exportar(resultado, tmp_path / "x", formatos=("dwg",))


def test_conteudo_desconhecido_explica(resultado, tmp_path):
    with pytest.raises(ValueError, match="conteúdo"):
        exportar(resultado, tmp_path / "x", incluir=("tudo",))


def test_prefixo_renomeia_os_arquivos(resultado, tmp_path):
    arquivos, _ = exportar(
        resultado, tmp_path / "x", incluir=("linhas",), prefixo="guapimirim_2013_2015"
    )
    assert arquivos[0].name == "guapimirim_2013_2015_linhas.gpkg"


def test_copiar_pasta_de_saida(resultado, tmp_path):
    origem = tmp_path / "saida" / "sitio"
    origem.mkdir(parents=True)
    (origem / "qualquer.txt").write_text("oi", encoding="utf-8")
    destino = copiar_pasta_de_saida(resultado, tmp_path / "copia")
    assert (destino / "qualquer.txt").read_text(encoding="utf-8") == "oi"


def test_copiar_sem_pasta_de_saida_explica(resultado, tmp_path):
    with pytest.raises(FileNotFoundError):
        copiar_pasta_de_saida(resultado, tmp_path / "copia")


def test_escolher_pasta_devolve_none_sem_display(monkeypatch):
    """Sem interface gráfica o seletor não pode explodir: devolve None."""
    import costa_br.exportar as E

    def falha(*a, **k):
        raise RuntimeError("no display")

    monkeypatch.setattr(E, "escolher_pasta", E.escolher_pasta)
    import builtins

    real = builtins.__import__

    def sem_tkinter(nome, *a, **k):
        if nome == "tkinter":
            raise ImportError("sem tkinter")
        return real(nome, *a, **k)

    monkeypatch.setattr(builtins, "__import__", sem_tkinter)
    assert escolher_pasta() is None


def test_tabela_de_formatos_coerente():
    for nome, (driver, extensao, wgs84) in FORMATOS.items():
        assert extensao.startswith(".")
        assert isinstance(wgs84, bool)
        if nome != "csv":
            assert driver, f"{nome} sem driver"
    assert "linhas" in CONTEUDOS


def test_exporta_para_caminho_com_til(resultado, tmp_path, monkeypatch):
    """'~' tem de ser expandido, e não virar uma pasta chamada '~'."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    arquivos, _ = exportar(resultado, "~/saida_teste", incluir=("linhas",))
    assert arquivos
    assert "~" not in str(arquivos[0])
