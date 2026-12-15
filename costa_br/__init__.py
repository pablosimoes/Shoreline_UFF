"""costa_br — linha de costa por satélite a partir de catálogos STAC abertos.

Porte do fluxo original em Google Earth Engine para um ambiente aberto, sem
dependência de conta ou de serviço proprietário, com a maré prevista no
instante de cada aquisição em vez de lida de uma planilha.

Uso interativo, em notebook::

    from costa_br import interativo
    painel = interativo.painel()

Uso em script::

    from costa_br.pipeline import Config, run
    config = Config(
        name="guanabara",
        bbox=(-43.30, -22.98, -43.10, -22.80),
        year_start=2010,
        year_end=2015,
        tide_directory="~/modelos/tide_models",
    )
    resultado = run(config)

Definição de linha de costa adotada: o contato da MASSA D'ÁGUA com algo
sólido — continente, vegetação, areia, rocha. Lama, banco saturado, água
turva e sedimento em suspensão são massa d'água, porque não são continente.
É essa definição que a rotulagem de :func:`costa_br.waterline.classificar`
implementa.

Crédito do fluxo original: Pablo Sérgio Simões (LAGEF/UFF).
"""

from __future__ import annotations

from ._projdata import ensure_proj_data

#: Executado no import, ANTES do primeiro `import rasterio`, porque o GDAL
#: lê PROJ_DATA/PROJ_LIB na inicialização. Protege contra um proj.db antigo
#: deixado no ambiente por outro programa (PostGIS, QGIS, ArcGIS), que faz
#: toda reprojeção falhar com "The EPSG code is unknown". Altera apenas o
#: ambiente deste processo. Ver costa_br/_projdata.py.
PROJ_DATA_EM_USO = ensure_proj_data()

__version__ = "0.2.0"

__all__ = [
    "PROJ_DATA_EM_USO",
    "ensure_proj_data",
    "catalog",
    "composite",
    "correct",
    "exportar",
    "graficos",
    "imagery",
    "interativo",
    "observador",
    "pipeline",
    "tides",
    "transects",
    "waterline",
]


def __getattr__(name: str):
    """Importa os submódulos sob demanda.

    ``interativo`` e ``graficos`` puxam matplotlib, ipywidgets e ipyleaflet.
    Carregá-los no import do pacote tornaria ``import costa_br`` lento em
    script e quebraria em ambiente sem interface. Com isto,
    ``from costa_br import interativo`` continua funcionando e quem só quer
    o pipeline não paga nada.
    """
    if name in __all__:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
