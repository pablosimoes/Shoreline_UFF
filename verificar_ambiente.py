"""Verificador de ambiente. Rode isto PRIMEIRO, antes de qualquer pipeline.

    python verificar_ambiente.py
    python verificar_ambiente.py --tide-dir tide_models

Checa, em ordem: versão do Python, pacotes obrigatórios, pacotes opcionais,
acesso de rede aos catálogos STAC, e os arquivos do modelo de maré. Cada
item imprime OK, AVISO ou FALTA, e no fim diz o que fazer.

O teste do modelo de maré é o que mais poupa tempo: ele pergunta ao pyTMD
INSTALADO qual arquivo ele espera, em vez de confiar em documentação, porque
a estrutura de pastas e a extensão (.nc ou .nc.gz) mudam entre versões.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

OBRIGATORIOS = [
    ("numpy", "1.24"),
    ("scipy", "1.10"),
    ("pandas", "2.0"),
    ("skimage", "0.21"),
    ("rasterio", "1.3"),
    ("geopandas", "0.14"),
    ("shapely", "2.0"),
    ("pyproj", "3.5"),
    ("pystac_client", "0.7"),
]

OPCIONAIS = [
    ("pyTMD", "modelo global de maré (FES2022, EOT20)"),
    ("planetary_computer", "backend 'mpc' (assinatura dos assets)"),
    ("eo_tides", "utilitários de maré, inclui list_models"),
    ("pytest", "rodar os testes"),
    ("matplotlib", "gráficos"),
]

CATALOGOS = {
    "INPE": "https://data.inpe.br/bdc/stac/v1/",
    "Planetary Computer": "https://planetarycomputer.microsoft.com/api/stac/v1",
}

MARCA = {"ok": "  OK  ", "aviso": " AVISO", "falta": " FALTA"}
_problemas: list[str] = []


def diz(estado: str, titulo: str, detalhe: str = "") -> None:
    print(f"[{MARCA[estado]}] {titulo}" + (f" — {detalhe}" if detalhe else ""))
    if estado == "falta":
        _problemas.append(titulo)


def versao(modulo) -> str:
    for atributo in ("__version__", "version"):
        valor = getattr(modulo, atributo, None)
        if isinstance(valor, str):
            return valor
        if valor is not None:
            cheia = getattr(valor, "full_version", None)
            if isinstance(cheia, str):
                return cheia
    return "?"


def checar_python() -> None:
    maior, menor = sys.version_info[:2]
    texto = f"{maior}.{menor}.{sys.version_info[2]}"
    if (maior, menor) < (3, 10):
        diz("falta", "Python", f"{texto} — precisa de 3.10 ou mais novo")
    elif (maior, menor) >= (3, 14):
        diz("aviso", "Python", f"{texto} — muito novo, rodas podem faltar")
    else:
        diz("ok", "Python", texto)
    print(f"         interpretador: {sys.executable}")


def checar_pacotes() -> None:
    print("\n--- pacotes obrigatórios")
    for nome, minimo in OBRIGATORIOS:
        try:
            modulo = importlib.import_module(nome)
        except ImportError:
            diz("falta", nome, f"não instalado (mínimo {minimo})")
        else:
            diz("ok", nome, versao(modulo))

    print("\n--- pacotes opcionais")
    for nome, para_que in OPCIONAIS:
        try:
            modulo = importlib.import_module(nome)
        except ImportError:
            diz("aviso", nome, f"ausente — {para_que}")
        else:
            diz("ok", nome, versao(modulo))


def checar_pacote_local() -> None:
    print("\n--- pacote costa_br")
    try:
        import costa_br
        from costa_br import catalog, pipeline, tides, waterline  # noqa: F401
    except ImportError as exc:
        diz("falta", "costa_br", f"{exc} — rode: pip install -e .")
    else:
        diz("ok", "costa_br", f"{costa_br.__version__} em {Path(costa_br.__file__).parent}")


def checar_rede() -> None:
    print("\n--- acesso aos catálogos STAC")
    import urllib.error
    import urllib.request

    for nome, url in CATALOGOS.items():
        try:
            with urllib.request.urlopen(url, timeout=20) as resposta:  # noqa: S310
                codigo = resposta.status
        except urllib.error.HTTPError as exc:
            codigo = exc.code
        except Exception as exc:  # noqa: BLE001
            diz("falta", nome, f"inacessível: {type(exc).__name__}")
            continue
        if 200 <= codigo < 400:
            diz("ok", nome, f"HTTP {codigo}")
        else:
            diz("aviso", nome, f"HTTP {codigo}")


def checar_proj() -> None:
    """Detecta um proj.db alheio no ambiente, que quebra toda reprojeção."""
    print("\n--- banco de referenciais (PROJ)")
    from costa_br._projdata import MIN_LAYOUT_MINOR, inspect_proj_data

    relato = inspect_proj_data()
    em_uso = relato["em_uso"]
    if em_uso is None:
        diz("ok", "PROJ_DATA/PROJ_LIB", "não definidas; o rasterio usa o próprio")
    elif relato["em_uso_ok"]:
        diz("ok", "proj.db em uso", f"layout {relato['layout_em_uso']} em {em_uso}")
    else:
        diz(
            "falta",
            "proj.db em uso",
            f"layout {relato['layout_em_uso']} (esperado >= {MIN_LAYOUT_MINOR}) "
            f"em {em_uso} — vem de outro programa (PostGIS, QGIS, ArcGIS)",
        )
        print("         o costa_br repõe isto automaticamente no import;")
        print("         este aviso é só para você saber que está acontecendo")

    import costa_br

    if costa_br.PROJ_DATA_EM_USO:
        diz("ok", "PROJ após correção", costa_br.PROJ_DATA_EM_USO)
    else:
        diz("falta", "PROJ após correção", "nenhum proj.db utilizável")

    try:
        from pyproj import CRS

        CRS.from_epsg(32723)
    except Exception as exc:  # noqa: BLE001
        diz("falta", "resolver EPSG:32723", f"{type(exc).__name__}: {exc}")
    else:
        diz("ok", "resolver EPSG:32723", "fuso 23 sul reconhecido")


def checar_netcdf() -> None:
    """Checa se o xarray CONSEGUE abrir um NetCDF4, não só se importa.

    O pyTMD lê os arquivos do modelo de maré via xarray/h5netcdf, e o
    h5netcdf precisa do h5py — que não é dependência obrigatória de
    nenhum dos dois. Sem ele, tudo importa normalmente e a falha só
    aparece na primeira previsão de maré, como
    "No module named 'h5py', backend not available".
    """
    print("\n--- leitura de NetCDF (necessária para o modelo de maré)")
    try:
        import numpy as np
        import xarray as xr
    except ImportError as exc:
        diz("falta", "xarray", str(exc))
        return

    motores = sorted(xr.backends.list_engines())
    diz("ok", "motores do xarray", ", ".join(motores))

    import tempfile
    from pathlib import Path as _Path

    destino = _Path(tempfile.mkdtemp()) / "teste.nc"
    conjunto = xr.Dataset(
        {"amplitude": (("lat", "lon"), np.zeros((2, 2)))},
        coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    for motor in ("h5netcdf", "netcdf4"):
        if motor not in motores:
            continue
        try:
            conjunto.to_netcdf(destino, engine=motor)
            with xr.open_dataset(destino, engine=motor):
                pass
        except Exception as exc:  # noqa: BLE001
            diz("falta", f"abrir NetCDF com {motor}", str(exc)[:90])
            if "h5py" in str(exc):
                print("         resolva com: pip install h5py")
        else:
            diz("ok", f"abrir NetCDF com {motor}", "escrita e leitura")
            return

    diz(
        "falta",
        "backend de NetCDF",
        "nenhum funcional; o modelo de maré não poderá ser lido "
        "(pip install h5py)",
    )


def checar_marés(diretorio: str | None) -> None:
    print("\n--- modelo de maré")
    try:
        import pyTMD  # noqa: F401
    except ImportError:
        diz(
            "aviso",
            "pyTMD",
            "ausente; use o motor de constantes harmônicas locais",
        )
        return

    if diretorio is None:
        diz("aviso", "pasta do modelo", "não informada (use --tide-dir)")
        return

    caminho = Path(diretorio).expanduser().resolve()
    if not caminho.exists():
        diz("falta", "pasta do modelo", f"{caminho} não existe")
        return

    from costa_br.tides import PyTMDEngine

    algum = False
    for modelo in ("EOT20", "FES2022", "FES2014", "GOT5.5"):
        resultado = PyTMDEngine.expected_path(modelo, caminho)
        if resultado.startswith("OK:"):
            diz("ok", modelo, resultado[4:])
            algum = True
        else:
            print(f"[ ----- ] {modelo:9s} espera: {resultado}")
    if not algum:
        diz(
            "falta",
            "arquivos do modelo",
            "nenhum modelo encontrado; compare os caminhos 'espera:' acima "
            "com o que você baixou (inclusive a extensão .nc ou .nc.gz)",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tide-dir", default=None, help="pasta raiz dos modelos de maré"
    )
    parser.add_argument(
        "--sem-rede", action="store_true", help="pula o teste de rede"
    )
    args = parser.parse_args()

    print("=" * 72)
    print("costa_br — verificação de ambiente")
    print("=" * 72)
    checar_python()
    checar_pacotes()
    checar_pacote_local()
    checar_proj()
    if not args.sem_rede:
        checar_rede()
    checar_netcdf()
    checar_marés(args.tide_dir)

    print("\n" + "=" * 72)
    if _problemas:
        print(f"{len(_problemas)} item(ns) bloqueante(s): " + ", ".join(_problemas))
        print("Resolva-os antes de rodar o pipeline. Avisos não bloqueiam.")
        return 1
    print("Ambiente pronto. Próximo passo:")
    print("  python -m costa_br.cli exemplo > guanabara.json")
    print("  python -m costa_br.cli mares --config guanabara.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
