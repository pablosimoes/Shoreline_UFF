"""Teste de integração do pipeline, com tudo simulado.

Este arquivo existe por um motivo concreto: o `pipeline.py` é o módulo de
cola, foi onde apareceram os bugs mais custosos, e não tinha teste nenhum
porque parecia depender de rede. Não depende — basta substituir o catálogo,
o motor de maré e o leitor de imagem por versões sintéticas.

O bug que motivou o arquivo: o dicionário ``attributes`` passado a
``extract_waterline`` referenciava ``thresholds.value``, que é VALOR DE
RETORNO da própria chamada. Python avalia os argumentos antes de chamar,
então a variável ainda não existia e o pipeline quebrava com
``UnboundLocalError`` — depois de já ter baixado todas as imagens.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from rasterio.transform import from_origin

from costa_br import imagery, pipeline
from costa_br.catalog import Scene
from costa_br.imagery import Grid, SceneRaster
from costa_br.pipeline import Config, run

UTC = dt.timezone.utc
BBOX = (-43.20, -22.95, -43.10, -22.87)


class CatalogoFalso:
    """Devolve N cenas por ano, sem rede."""

    def __init__(self, anos, por_ano=8):
        self.anos = anos
        self.por_ano = por_ano

    def search(self, bbox, start, end, max_cloud=100.0, **kwargs):
        cenas = []
        for ano in self.anos:
            for i in range(self.por_ano):
                quando = dt.datetime(ano, 1, 1, 12, 51, tzinfo=UTC) + dt.timedelta(
                    days=16 * i
                )
                cenas.append(
                    Scene(
                        item_id=f"LC08_L2SP_217076_{ano}{i:02d}",
                        datetime=quando,
                        platform="landsat-8",
                        wrs_path=217,
                        wrs_row=76,
                        cloud_cover=10.0,
                        assets={},
                        bbox=tuple(bbox),
                        backend="falso",
                        time_source="mtl",
                    )
                )
        return cenas


class MotorFalso:
    """Maré senoidal determinística, para a janela adaptativa ter o que medir."""

    name = "falso"

    def predict(self, times, longitude=None, latitude=None):
        stamps = np.asarray(
            [np.datetime64(t.replace(tzinfo=None), "s") for t in times],
            dtype="datetime64[s]",
        )
        horas = stamps.astype("float64") / 3600.0
        return 0.55 * np.sin(2 * np.pi * horas / 12.42)


def raster_falso(scene, grid, **kwargs):
    """Costa reta com um pouco de ruído, na grade pedida."""
    rng = np.random.default_rng(abs(hash(scene.item_id)) % 2**32)
    xs = np.arange(grid.width)
    fronteira = grid.width * 0.4
    fracao_agua = np.clip((xs - fronteira) + 0.5, 0, 1)
    campo = np.tile(fracao_agua, (grid.height, 1))
    mndwi = campo * 0.40 + (1 - campo) * (-0.35)
    mndwi = mndwi + rng.normal(0, 0.06, campo.shape)
    valido = np.ones(campo.shape, dtype=bool)
    return SceneRaster(
        item_id=scene.item_id,
        mndwi=mndwi.astype("float32"),
        valid=valido,
        grid=grid,
    )


@pytest.fixture
def ambiente(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pipeline, "get_catalog", lambda nome, **kw: CatalogoFalso([2019, 2020])
    )
    monkeypatch.setattr(
        pipeline, "build_tide_engine", lambda cfg: (MotorFalso(), None)
    )
    monkeypatch.setattr(imagery, "load_mndwi", raster_falso)
    monkeypatch.setattr(pipeline.imagery, "load_mndwi", raster_falso)
    # grade pequena, para o teste ser rápido
    monkeypatch.setattr(
        pipeline.imagery,
        "target_grid",
        lambda bbox, resolution=30.0, epsg=None: Grid(
            crs="EPSG:32723",
            transform=from_origin(600000, 7500000, resolution, resolution),
            width=120,
            height=100,
            resolution=resolution,
        ),
    )
    return tmp_path


def configuracao(tmp_path, **extra):
    base = dict(
        name="teste",
        bbox=BBOX,
        year_start=2019,
        year_end=2020,
        tide_central_fraction=1.0,
        min_scenes_per_year=3,
        output_dir=str(tmp_path / "saida"),
    )
    base.update(extra)
    return Config(**base)


def test_dry_run_para_antes_de_ler_pixel(ambiente):
    resultado = run(configuracao(ambiente), dry_run=True)
    assert resultado.scenes is not None
    assert len(resultado.scenes) == 16
    assert resultado.tide_stats is not None
    assert resultado.shorelines is None
    assert resultado.per_year == []


def test_pipeline_completo_produz_linhas(ambiente):
    resultado = run(configuracao(ambiente))
    assert resultado.shorelines is not None
    assert len(resultado.shorelines) > 0
    assert len(resultado.per_year) == 2
    assert {d["year"] for d in resultado.per_year} == {2019, 2020}


def test_linhas_carregam_limiar_e_separabilidade(ambiente):
    """Regressão do UnboundLocalError.

    Estes dois campos só existem depois de `extract_waterline` retornar, e
    por isso não podem ser passados no `attributes` da própria chamada.
    """
    resultado = run(configuracao(ambiente))
    linhas = resultado.shorelines
    for coluna in ("year", "n_scenes", "tide_mean", "threshold", "separability"):
        assert coluna in linhas.columns, coluna
    assert linhas["threshold"].notna().all()
    assert linhas["separability"].between(0.0, 1.0).all()


def test_resumo_anual_tem_as_metricas(ambiente):
    resultado = run(configuracao(ambiente))
    for registro in resultado.per_year:
        for chave in ("year", "n_scenes", "threshold", "separability",
                      "tide_mean", "line_length_m"):
            assert chave in registro
        assert registro["n_scenes"] > 0
        assert registro["line_length_m"] > 0


def test_arquivos_sao_gravados(ambiente):
    config = configuracao(ambiente)
    run(config)
    saida = ambiente / "saida"
    assert (saida / "teste_cenas.csv").exists()
    assert (saida / "teste_linhas.gpkg").exists()
    assert (saida / "teste_resumo_anual.csv").exists()


def test_avisa_quando_o_ano_tem_poucas_cenas(monkeypatch, ambiente):
    monkeypatch.setattr(
        pipeline, "get_catalog",
        lambda nome, **kw: CatalogoFalso([2019, 2020], por_ano=2),
    )
    resultado = run(configuracao(ambiente, min_scenes_per_year=3))
    assert any("cena(s) na janela" in a for a in resultado.warnings)


def test_catalogo_vazio_nao_quebra(monkeypatch, ambiente):
    class Vazio:
        def search(self, *a, **k):
            return []

    monkeypatch.setattr(pipeline, "get_catalog", lambda nome, **kw: Vazio())
    resultado = run(configuracao(ambiente))
    assert resultado.shorelines is None
    assert any("nenhuma cena" in a for a in resultado.warnings)


def test_janela_de_mare_e_registrada(ambiente):
    resultado = run(configuracao(ambiente), dry_run=True)
    baixa, alta = resultado.scenes.attrs["tide_window"]
    assert baixa < alta
    assert resultado.scenes["in_window"].sum() > 0


def test_datum_nr_exige_estacao_com_z0(ambiente):
    """Converter janela de NR para NMM sem z0 tem de falhar, não adivinhar."""
    config = configuracao(ambiente, tide_window_nr=(0.51, 0.96))
    with pytest.raises(ValueError, match="z0"):
        run(config)


# ---------------------------------------------------------------------------
# Seleção por melhor maré (uma cena por ano)
# ---------------------------------------------------------------------------


def test_best_tide_usa_uma_cena_por_ano(ambiente):
    resultado = run(configuracao(ambiente, selection="best_tide"))
    assert len(resultado.per_year) == 2
    for registro in resultado.per_year:
        assert registro["n_scenes"] == 1
        assert ";" not in registro["items"]


def test_best_tide_escolhe_a_mare_mais_proxima_do_alvo(ambiente):
    """A cena escolhida tem de ser a de menor |maré - alvo| do ano."""
    import pandas as pd

    config = configuracao(ambiente, selection="best_tide", tide_target=0.0)
    resultado = run(config)

    cenas = pd.read_csv(ambiente / "saida" / "teste_cenas.csv")
    escolhidas = {r["year"]: r["items"] for r in resultado.per_year}
    for ano, item in escolhidas.items():
        doano = cenas[cenas["year"] == ano].dropna(subset=["tide_msl"])
        melhor = doano.loc[doano["tide_msl"].abs().idxmin(), "item_id"]
        assert item == melhor, f"{ano}: escolheu {item}, melhor era {melhor}"


def test_best_tide_ignora_a_janela(ambiente):
    """Mesmo com janela estreitíssima, best_tide ainda produz uma linha/ano."""
    resultado = run(
        configuracao(
            ambiente, selection="best_tide", tide_central_fraction=0.01
        )
    )
    assert len(resultado.per_year) == 2


def test_median_e_best_tide_dao_resultados_diferentes(ambiente):
    mediana = run(configuracao(ambiente, selection="median"))
    melhor = run(configuracao(ambiente, selection="best_tide"))
    n_mediana = sum(r["n_scenes"] for r in mediana.per_year)
    n_melhor = sum(r["n_scenes"] for r in melhor.per_year)
    assert n_melhor < n_mediana
    assert n_melhor == len(melhor.per_year)


def test_selection_invalida_falha_cedo(ambiente):
    with pytest.raises(ValueError, match="selection"):
        run(configuracao(ambiente, selection="qualquer"))
