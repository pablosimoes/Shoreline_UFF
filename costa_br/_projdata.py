"""Protege o PROJ de uma instalação alheia na mesma máquina.

PROBLEMA
--------
O GDAL e o PROJ localizam o banco de dados de referenciais (``proj.db``)
pelas variáveis de ambiente ``PROJ_DATA`` (PROJ >= 9.1) e ``PROJ_LIB``
(versões anteriores). Qualquer programa instalado no sistema pode definir
essas variáveis globalmente — PostGIS, QGIS, Oracle, SAGA e ArcGIS fazem
isso — e aí o rasterio passa a ler o ``proj.db`` do outro programa em vez
do que vem na própria roda.

Quando o banco alheio é de uma versão mais antiga, o resultado é::

    PROJ: proj_create_from_database: ...\\postgis-3.4\\proj\\proj.db contains
    DATABASE.LAYOUT.VERSION.MINOR = 2 whereas a number >= 6 is expected.
    ...
    The EPSG code is unknown.

Nenhum código EPSG resolve, e toda reprojeção falha. O erro aparece como
falha de leitura das cenas, o que leva a culpar o dado ou o sensor.

SOLUÇÃO
-------
:func:`ensure_proj_data` verifica o ``proj.db`` apontado pelo ambiente lendo
o campo ``DATABASE.LAYOUT.VERSION.MINOR`` direto do SQLite. Se estiver
ausente, ilegível ou antigo, repõe as variáveis apontando para o banco que
vem com o ``rasterio`` ou o ``pyproj``.

Isto precisa rodar ANTES de o GDAL inicializar, isto é, antes do primeiro
``import rasterio`` — por isso é chamada em ``costa_br/__init__.py``. Só
altera o ambiente do processo atual: nada é escrito no sistema, e a
instalação do outro programa continua intacta.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
import sqlite3

logger = logging.getLogger(__name__)

#: Layout mínimo de proj.db que o GDAL atual aceita.
MIN_LAYOUT_MINOR = 6

_ENV_VARS = ("PROJ_DATA", "PROJ_LIB")


def proj_db_layout(db: pathlib.Path) -> int | None:
    """Lê ``DATABASE.LAYOUT.VERSION.MINOR`` de um ``proj.db``.

    Devolve ``None`` se o arquivo não existe, não é SQLite ou não tem a
    chave. É o mesmo campo citado na mensagem de erro do GDAL.
    """
    db = pathlib.Path(db)
    if not db.is_file():
        return None
    try:
        conexao = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            linha = conexao.execute(
                "SELECT value FROM metadata "
                "WHERE key = 'DATABASE.LAYOUT.VERSION.MINOR'"
            ).fetchone()
        finally:
            conexao.close()
    except sqlite3.Error:
        return None
    if not linha:
        return None
    try:
        return int(linha[0])
    except (TypeError, ValueError):
        return None


def _usavel(diretorio) -> bool:
    if not diretorio:
        return False
    layout = proj_db_layout(pathlib.Path(diretorio) / "proj.db")
    return layout is not None and layout >= MIN_LAYOUT_MINOR


def bundled_proj_dirs() -> list[pathlib.Path]:
    """Diretórios de ``proj.db`` que vêm nas rodas instaladas.

    Localiza os pacotes por ``find_spec``, sem importá-los: importar o
    rasterio aqui já inicializaria o GDAL com o ambiente errado.
    """
    candidatos: list[pathlib.Path] = []

    spec = importlib.util.find_spec("rasterio")
    if spec is not None and spec.origin:
        candidatos.append(pathlib.Path(spec.origin).parent / "proj_data")

    spec = importlib.util.find_spec("pyproj")
    if spec is not None and spec.origin:
        base = pathlib.Path(spec.origin).parent
        candidatos.append(base / "proj_dir" / "share" / "proj")
        candidatos.append(base / "share" / "proj")

    vistos, saida = set(), []
    for caminho in candidatos:
        chave = str(caminho)
        if chave in vistos:
            continue
        vistos.add(chave)
        if (caminho / "proj.db").is_file():
            saida.append(caminho)
    return saida


def inspect_proj_data() -> dict:
    """Diagnóstico, sem alterar nada. Usado pelo verificar_ambiente.py."""
    ambiente = {var: os.environ.get(var) for var in _ENV_VARS}
    atual = ambiente["PROJ_DATA"] or ambiente["PROJ_LIB"]
    return {
        "env": ambiente,
        "em_uso": atual,
        "layout_em_uso": (
            proj_db_layout(pathlib.Path(atual) / "proj.db") if atual else None
        ),
        "em_uso_ok": _usavel(atual),
        "disponiveis": [
            {
                "caminho": str(caminho),
                "layout": proj_db_layout(caminho / "proj.db"),
            }
            for caminho in bundled_proj_dirs()
        ],
    }


def ensure_proj_data(force: bool = False) -> str | None:
    """Garante que PROJ_DATA/PROJ_LIB apontem para um proj.db utilizável.

    Devolve o diretório em uso ao final, ou ``None`` se nenhum utilizável
    foi encontrado. Não faz nada quando o ambiente já está correto, a menos
    que ``force`` seja verdadeiro.
    """
    atual = os.environ.get("PROJ_DATA") or os.environ.get("PROJ_LIB")

    if atual and _usavel(atual) and not force:
        return atual

    if atual and not _usavel(atual):
        layout = proj_db_layout(pathlib.Path(atual) / "proj.db")
        logger.warning(
            "PROJ_DATA/PROJ_LIB aponta para %s, cujo proj.db é inutilizável "
            "(layout %s, esperado >= %d). Provavelmente vem de outro "
            "programa instalado (PostGIS, QGIS, ArcGIS). Repondo para o "
            "banco que acompanha o rasterio/pyproj apenas neste processo.",
            atual,
            layout,
            MIN_LAYOUT_MINOR,
        )

    for caminho in bundled_proj_dirs():
        if _usavel(caminho):
            for var in _ENV_VARS:
                os.environ[var] = str(caminho)
            logger.info("PROJ_DATA definido como %s", caminho)
            return str(caminho)

    if atual:
        logger.error(
            "nenhum proj.db utilizável encontrado; as reprojeções vão falhar "
            "com 'The EPSG code is unknown'"
        )
    return None
