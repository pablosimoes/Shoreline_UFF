"""Salvar os resultados de uma rodada numa pasta escolhida pelo usuário.

O pipeline já grava tudo em ``saida/<nome>/``, mas essa pasta fica dentro do
projeto e tem nome fixo. Este módulo existe para a outra necessidade: levar o
resultado para onde ele vai ser usado — a pasta do artigo, um drive
compartilhado, a pasta de um projeto do QGIS — e no formato que o destino
pede.

Funções puras aqui; o painel de botões está em :mod:`costa_br.interativo`.

Formatos
--------

=========== ===================================================================
``gpkg``    GeoPackage. É o padrão e o melhor: arquivo único, sem limite de
            tamanho de nome de campo, abre no QGIS e no ArcGIS.
``shp``     Shapefile. Só use se o destino exigir. São 4 a 6 arquivos por
            camada, e **os nomes de campo são truncados em 10 caracteres**:
            ``separability`` vira ``separabil``. A função avisa quando isso
            acontece.
``geojson`` Texto, bom para web e para versionar no git. A especificação
            exige WGS84, então a reprojeção é feita automaticamente.
``kml``     Google Earth. Também exige WGS84. Depende do driver KML estar
            compilado no seu GDAL; se não estiver, a função diz isso em vez
            de falhar com erro críptico.
``csv``     Só a tabela de atributos, sem geometria útil. Para quem vai
            abrir no Excel.
=========== ===================================================================
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = [
    "FORMATOS",
    "escolher_pasta",
    "abrir_pasta",
    "exportar",
]

#: formato -> (driver OGR, extensão, precisa de WGS84)
FORMATOS = {
    "gpkg": ("GPKG", ".gpkg", False),
    "shp": ("ESRI Shapefile", ".shp", False),
    "geojson": ("GeoJSON", ".geojson", True),
    "kml": ("KML", ".kml", True),
    "csv": (None, ".csv", False),
}

#: o que pode ser incluído na exportação
CONTEUDOS = ("linhas", "cenas", "resumo", "avisos", "config", "mapa")


def escolher_pasta(inicial=None, titulo: str = "Escolha a pasta de destino"):
    """Abre o seletor de pastas do sistema. Devolve ``Path`` ou ``None``.

    Usa o ``tkinter``, que acompanha o Python no Windows e abre o diálogo
    nativo. Roda no mesmo processo do kernel, então só funciona quando o
    notebook está no SEU computador — num Jupyter remoto o diálogo abriria
    na máquina do servidor, onde ninguém o veria. Nesse caso (e em qualquer
    falha) devolve ``None``, e quem chamou deve cair para o campo de texto.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        logger.warning("tkinter indisponível; digite o caminho à mão")
        return None

    raiz = None
    try:
        raiz = tk.Tk()
        raiz.withdraw()
        # sem isto o diálogo abre ATRÁS do VS Code e parece que travou
        raiz.attributes("-topmost", True)
        raiz.update()
        escolhida = filedialog.askdirectory(
            initialdir=str(inicial) if inicial else None, title=titulo
        )
    except Exception as exc:  # noqa: BLE001 - ambiente sem display, etc.
        logger.warning("não foi possível abrir o seletor de pastas: %s", exc)
        return None
    finally:
        if raiz is not None:
            try:
                raiz.destroy()
            except Exception:  # noqa: BLE001
                pass
    return Path(escolhida) if escolhida else None


def abrir_pasta(pasta) -> bool:
    """Abre a pasta no gerenciador de arquivos do sistema."""
    import os
    import subprocess
    import sys

    pasta = Path(pasta)
    if not pasta.is_dir():
        return False
    try:
        if sys.platform == "win32":
            os.startfile(str(pasta))  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.run(["open", str(pasta)], check=False)
        else:
            subprocess.run(["xdg-open", str(pasta)], check=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("não foi possível abrir a pasta: %s", exc)
        return False
    return True


def _nomes_truncados(colunas) -> list[tuple[str, str]]:
    """Campos que o Shapefile vai truncar em 10 caracteres."""
    return [(c, c[:10]) for c in colunas if len(c) > 10 and c != "geometry"]


def _gravar_vetor(gdf, destino: Path, formato: str, avisos: list[str]):
    """Grava um GeoDataFrame no formato pedido. Devolve o caminho ou None."""
    driver, extensao, precisa_wgs84 = FORMATOS[formato]
    destino = destino.with_suffix(extensao)

    dados = gdf
    if precisa_wgs84 and gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        dados = gdf.to_crs(4326)
        avisos.append(
            f"{destino.name}: reprojetado para WGS84 (o formato {formato} exige)"
        )

    if formato == "csv":
        tabela = dados.drop(columns="geometry").copy()
        tabela["wkt"] = dados.geometry.to_wkt()
        tabela.to_csv(destino, index=False, encoding="utf-8-sig")
        return destino

    if formato == "shp":
        truncados = _nomes_truncados(dados.columns)
        if truncados:
            avisos.append(
                f"{destino.name}: Shapefile trunca nome de campo em 10 letras — "
                + ", ".join(f"{a} -> {b}" for a, b in truncados)
            )

    try:
        dados.to_file(destino, driver=driver)
    except Exception as exc:  # noqa: BLE001 - driver ausente no GDAL
        avisos.append(
            f"{destino.name}: o GDAL desta instalação não gravou em {formato} "
            f"({str(exc)[:90]}). Use 'gpkg', que funciona em qualquer build."
        )
        return None
    return destino


def exportar(
    resultado,
    pasta,
    formatos=("gpkg",),
    incluir=("linhas", "cenas", "resumo", "avisos"),
    prefixo: str | None = None,
    sobrescrever: bool = True,
):
    """Grava os resultados de uma rodada em ``pasta``.

    ``resultado`` é o :class:`~costa_br.pipeline.Result` devolvido por
    :func:`costa_br.interativo.rodar` ou :func:`costa_br.pipeline.run`.

    ``formatos`` só se aplica às linhas; as tabelas saem sempre em CSV.
    ``incluir`` escolhe o que entra, entre :data:`CONTEUDOS`.

    Devolve ``(arquivos, avisos)``: a lista de caminhos gravados e a lista de
    recados sobre o que a gravação teve de adaptar — reprojeção, truncamento
    de nome de campo, driver indisponível. Vale ler os avisos: eles contam o
    que o formato de destino fez com o seu dado.
    """
    import geopandas as gpd  # noqa: F401 - garante o backend de IO

    pasta = Path(pasta).expanduser()
    pasta.mkdir(parents=True, exist_ok=True)
    nome = prefixo or getattr(resultado.config, "name", "costa_br")
    arquivos: list[Path] = []
    avisos: list[str] = []

    desconhecidos = set(formatos) - set(FORMATOS)
    if desconhecidos:
        raise ValueError(
            f"formato(s) desconhecido(s): {sorted(desconhecidos)}; "
            f"use {sorted(FORMATOS)}"
        )
    desconhecidos = set(incluir) - set(CONTEUDOS)
    if desconhecidos:
        raise ValueError(
            f"conteúdo(s) desconhecido(s): {sorted(desconhecidos)}; "
            f"use {sorted(CONTEUDOS)}"
        )

    def livre(caminho: Path) -> Path | None:
        if caminho.exists() and not sobrescrever:
            avisos.append(f"{caminho.name}: já existe e sobrescrever=False; pulado")
            return None
        return caminho

    # --- linhas ---------------------------------------------------------
    if "linhas" in incluir:
        linhas = getattr(resultado, "shorelines", None)
        if linhas is None or not len(linhas):
            avisos.append("a rodada não produziu linhas; nada a exportar")
        else:
            for formato in formatos:
                alvo = livre(pasta / f"{nome}_linhas{FORMATOS[formato][1]}")
                if alvo is None:
                    continue
                gravado = _gravar_vetor(linhas, alvo, formato, avisos)
                if gravado is not None:
                    arquivos.append(gravado)

    # --- tabelas --------------------------------------------------------
    if "cenas" in incluir and getattr(resultado, "scenes", None) is not None:
        alvo = livre(pasta / f"{nome}_cenas.csv")
        if alvo is not None:
            resultado.scenes.to_csv(alvo, index=False, encoding="utf-8-sig")
            arquivos.append(alvo)

    if "resumo" in incluir and getattr(resultado, "per_year", None):
        alvo = livre(pasta / f"{nome}_resumo_anual.csv")
        if alvo is not None:
            resultado.resumo.to_csv(alvo, index=False, encoding="utf-8-sig")
            arquivos.append(alvo)

    if "avisos" in incluir and getattr(resultado, "warnings", None):
        alvo = livre(pasta / f"{nome}_avisos.txt")
        if alvo is not None:
            alvo.write_text("\n".join(resultado.warnings), encoding="utf-8")
            arquivos.append(alvo)

    # --- configuração, para a rodada ser reprodutível --------------------
    if "config" in incluir and getattr(resultado, "config", None) is not None:
        alvo = livre(pasta / f"{nome}_config.json")
        if alvo is not None:
            try:
                resultado.config.to_json(alvo)
                arquivos.append(alvo)
            except Exception as exc:  # noqa: BLE001
                avisos.append(f"config não pôde ser gravada: {str(exc)[:80]}")

    # --- mapa interativo como HTML autônomo ------------------------------
    if "mapa" in incluir:
        alvo = livre(pasta / f"{nome}_mapa.html")
        if alvo is not None:
            caminho = _gravar_mapa(resultado, alvo, avisos)
            if caminho is not None:
                arquivos.append(caminho)

    return arquivos, avisos


def _gravar_mapa(resultado, destino: Path, avisos: list[str]):
    """Mapa interativo em HTML autônomo, para abrir no navegador."""
    linhas = getattr(resultado, "shorelines", None)
    if linhas is None or not len(linhas):
        return None
    mapa = getattr(resultado, "mapa", None)
    if mapa is None:
        try:
            from . import graficos

            mapa = graficos.mapa_das_linhas(linhas)
        except ImportError:
            avisos.append("mapa HTML exige ipyleaflet instalado; pulado")
            return None
        except Exception as exc:  # noqa: BLE001
            avisos.append(f"mapa HTML não pôde ser montado: {str(exc)[:80]}")
            return None
    try:
        mapa.save(str(destino), title=f"costa_br — {resultado.config.name}")
    except Exception as exc:  # noqa: BLE001
        avisos.append(f"mapa HTML não pôde ser gravado: {str(exc)[:80]}")
        return None
    return destino


def copiar_pasta_de_saida(resultado, destino, sobrescrever: bool = True):
    """Copia a pasta ``saida/<nome>/`` inteira para ``destino``.

    Atalho para quem quer tudo que o pipeline já gravou, tal como está, sem
    escolher formato nem conteúdo.
    """
    origem = Path(resultado.config.output_dir)
    if not origem.is_dir():
        raise FileNotFoundError(f"a pasta de saída não existe: {origem}")
    destino = Path(destino).expanduser() / origem.name
    if destino.exists() and not sobrescrever:
        raise FileExistsError(f"{destino} já existe")
    shutil.copytree(origem, destino, dirs_exist_ok=sobrescrever)
    return destino
