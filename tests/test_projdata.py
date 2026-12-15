"""Testes da proteção contra um proj.db alheio.

Reproduz o cenário real encontrado em campo: uma máquina com PostgreSQL 16 +
PostGIS 3.4 define PROJ_LIB globalmente apontando para um proj.db de layout
2, e o GDAL do rasterio passa a não resolver nenhum código EPSG, falhando
com "The EPSG code is unknown" na leitura de toda cena.
"""

from __future__ import annotations

import os
import sqlite3

import pytest

from costa_br._projdata import (
    MIN_LAYOUT_MINOR,
    bundled_proj_dirs,
    ensure_proj_data,
    inspect_proj_data,
    proj_db_layout,
)


def escrever_proj_db_falso(caminho, layout_minor):
    """proj.db mínimo, só com a tabela metadata que o GDAL consulta."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    conexao = sqlite3.connect(caminho)
    try:
        conexao.execute("CREATE TABLE metadata (key TEXT, value TEXT)")
        if layout_minor is not None:
            conexao.execute(
                "INSERT INTO metadata VALUES "
                "('DATABASE.LAYOUT.VERSION.MINOR', ?)",
                (str(layout_minor),),
            )
        conexao.commit()
    finally:
        conexao.close()
    return caminho


@pytest.fixture
def ambiente_limpo(monkeypatch):
    for var in ("PROJ_DATA", "PROJ_LIB"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_le_o_layout_do_proj_db(tmp_path):
    db = escrever_proj_db_falso(tmp_path / "proj.db", 6)
    assert proj_db_layout(db) == 6


def test_layout_de_arquivo_inexistente_e_none(tmp_path):
    assert proj_db_layout(tmp_path / "nao_existe.db") is None


def test_layout_de_arquivo_que_nao_e_sqlite(tmp_path):
    arquivo = tmp_path / "proj.db"
    arquivo.write_bytes(b"isto nao e um banco sqlite")
    assert proj_db_layout(arquivo) is None


def test_layout_sem_a_chave_e_none(tmp_path):
    db = escrever_proj_db_falso(tmp_path / "proj.db", None)
    assert proj_db_layout(db) is None


def test_rodas_instaladas_trazem_proj_db_utilizavel():
    """O banco que acompanha rasterio/pyproj tem de servir de reserva."""
    diretorios = bundled_proj_dirs()
    assert diretorios, "nenhum proj.db encontrado nas rodas instaladas"
    layouts = [proj_db_layout(d / "proj.db") for d in diretorios]
    assert any(
        layout is not None and layout >= MIN_LAYOUT_MINOR for layout in layouts
    ), f"layouts encontrados: {layouts}"


def test_repoe_quando_o_ambiente_aponta_para_banco_antigo(
    ambiente_limpo, tmp_path
):
    """O caso PostGIS: layout 2 no ambiente, tem de ser substituído."""
    postgis = tmp_path / "postgis-3.4" / "proj"
    escrever_proj_db_falso(postgis / "proj.db", 2)
    ambiente_limpo.setenv("PROJ_LIB", str(postgis))

    resultado = ensure_proj_data()

    assert resultado is not None
    assert str(postgis) not in resultado
    assert proj_db_layout(os.path.join(resultado, "proj.db")) >= MIN_LAYOUT_MINOR
    # as duas variáveis têm de ficar coerentes: o GDAL pode ler qualquer uma
    assert os.environ["PROJ_DATA"] == resultado
    assert os.environ["PROJ_LIB"] == resultado


def test_repoe_quando_o_caminho_do_ambiente_nao_existe(
    ambiente_limpo, tmp_path
):
    ambiente_limpo.setenv("PROJ_DATA", str(tmp_path / "inexistente"))
    assert ensure_proj_data() is not None


def test_preserva_um_ambiente_que_ja_esta_correto(ambiente_limpo, tmp_path):
    """Não mexer no que funciona: um PROJ próprio e novo é respeitado."""
    proprio = tmp_path / "meu_proj"
    escrever_proj_db_falso(proprio / "proj.db", 7)
    ambiente_limpo.setenv("PROJ_DATA", str(proprio))

    assert ensure_proj_data() == str(proprio)
    assert os.environ["PROJ_DATA"] == str(proprio)


def test_force_substitui_mesmo_ambiente_valido(ambiente_limpo, tmp_path):
    proprio = tmp_path / "meu_proj"
    escrever_proj_db_falso(proprio / "proj.db", 7)
    ambiente_limpo.setenv("PROJ_DATA", str(proprio))

    resultado = ensure_proj_data(force=True)
    assert resultado != str(proprio)


def test_define_as_variaveis_quando_estavam_ausentes(ambiente_limpo):
    resultado = ensure_proj_data()
    assert resultado is not None
    assert os.environ["PROJ_DATA"] == resultado


def test_diagnostico_relata_sem_alterar(ambiente_limpo, tmp_path):
    postgis = tmp_path / "proj"
    escrever_proj_db_falso(postgis / "proj.db", 2)
    ambiente_limpo.setenv("PROJ_LIB", str(postgis))

    relato = inspect_proj_data()
    assert relato["em_uso"] == str(postgis)
    assert relato["layout_em_uso"] == 2
    assert relato["em_uso_ok"] is False
    assert relato["disponiveis"]
    # não alterou nada
    assert os.environ["PROJ_LIB"] == str(postgis)
    assert "PROJ_DATA" not in os.environ


def test_import_do_pacote_deixa_proj_utilizavel():
    """Após importar costa_br, o EPSG tem de resolver de fato."""
    import costa_br
    from pyproj import CRS

    assert costa_br.PROJ_DATA_EM_USO is not None
    assert CRS.from_epsg(32723).to_epsg() == 32723
