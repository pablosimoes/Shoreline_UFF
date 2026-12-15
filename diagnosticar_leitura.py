"""Isola a falha 'an integer is required' na leitura dos COGs.

Testa uma cena de cada sensor (Landsat 5, 7 e 8) e, para cada uma, imprime
os assets disponíveis, o perfil do GeoTIFF e o traceback completo de cada
etapa de leitura. O objetivo é descobrir se a falha está no GDAL abrindo o
arquivo, no WarpedVRT reprojetando, ou no código do costa_br.

A pergunta decisiva é se o Landsat 5 lê: ele cobre 1989 a 2011, mais da
metade da série.

    python diagnosticar_leitura.py
"""

from __future__ import annotations

import traceback

import numpy as np

from costa_br import imagery
from costa_br.catalog import get_catalog

BBOX = (-43.20, -22.95, -43.10, -22.87)
ALVOS = [("landsat-5", 2005), ("landsat-7", 2013), ("landsat-8", 2013)]


def uma_cena(catalogo, plataforma, ano):
    cenas = catalogo.search(
        bbox=BBOX,
        start=f"{ano}-01-01",
        end=f"{ano}-12-31",
        max_cloud=90.0,
        platforms=[plataforma],
    )
    return cenas[0] if cenas else None


def etapa(titulo, funcao):
    """Roda uma etapa e imprime o traceback inteiro se falhar."""
    print(f"  {titulo}")
    try:
        resultado = funcao()
    except Exception:  # noqa: BLE001
        print("    FALHOU:")
        for linha in traceback.format_exc().strip().splitlines():
            print(f"      {linha}")
        return None
    print(f"    OK: {resultado}")
    return resultado


def main() -> int:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    print("rasterio", rasterio.__version__, "| GDAL", rasterio.__gdal_version__)
    catalogo = get_catalog("inpe")
    grade = imagery.target_grid(BBOX, resolution=30.0)
    print(f"grade: {grade.crs} {grade.width}x{grade.height}")
    print(f"tipos: width={type(grade.width).__name__} "
          f"height={type(grade.height).__name__} "
          f"transform={type(grade.transform).__name__}")

    for plataforma, ano in ALVOS:
        print("\n" + "=" * 70)
        print(f"{plataforma}  ({ano})")
        print("=" * 70)

        cena = uma_cena(catalogo, plataforma, ano)
        if cena is None:
            print("nenhuma cena encontrada")
            continue
        print(f"item: {cena.item_id}")
        print(f"assets: {sorted(cena.assets)}")

        try:
            href = cena.asset("green")
        except KeyError as exc:
            print(f"ASSET AUSENTE: {exc}")
            continue
        print(f"href green: {href}")

        print("\n-- etapa 1: abrir com rasterio")
        with rasterio.Env(**imagery.GDAL_ENV):
            def abrir():
                with rasterio.open(href) as src:
                    return {
                        "dtype": src.dtypes[0],
                        "nodata": src.nodata,
                        "crs": str(src.crs),
                        "shape": (src.height, src.width),
                        "blocos": src.block_shapes[0],
                        "compressao": src.profile.get("compress"),
                        "overviews": src.overviews(1)[:3],
                    }

            perfil = etapa("rasterio.open + perfil", abrir)

            print("\n-- etapa 2: ler uma janela pequena, sem reprojetar")

            def ler_cru():
                from rasterio.windows import Window

                with rasterio.open(href) as src:
                    arr = src.read(1, window=Window(0, 0, 64, 64))
                    return f"{arr.dtype} min={arr.min()} max={arr.max()}"

            etapa("src.read(janela 64x64)", ler_cru)

            print("\n-- etapa 3: WarpedVRT na grade de destino")

            def via_vrt():
                with rasterio.open(href) as src:
                    with WarpedVRT(
                        src,
                        crs=grade.crs,
                        transform=grade.transform,
                        width=grade.width,
                        height=grade.height,
                        resampling=Resampling.bilinear,
                    ) as vrt:
                        arr = vrt.read(1)
                        return (f"{arr.shape} {arr.dtype} "
                                f"validos={int(np.count_nonzero(arr))}")

            etapa("WarpedVRT + read", via_vrt)

            print("\n-- etapa 4: WarpedVRT sem transform explicito")

            def vrt_simples():
                with rasterio.open(href) as src:
                    with WarpedVRT(src, crs=grade.crs) as vrt:
                        return f"{(vrt.height, vrt.width)} {vrt.transform.a:.1f} m"

            etapa("WarpedVRT(crs) apenas", vrt_simples)

        print("\n-- etapa 5: funcao do costa_br")
        etapa(
            "imagery.load_mndwi",
            lambda: (
                lambda r: f"valido={r.valid_fraction:.1%} "
                          f"mndwi=[{np.nanmin(r.mndwi):.2f},{np.nanmax(r.mndwi):.2f}]"
            )(imagery.load_mndwi(cena, grade)),
        )

    print("\n" + "=" * 70)
    print("Mande a saida inteira. A etapa que falhar primeiro localiza o bug:")
    print("  etapa 1 ou 2  -> problema de GDAL/rede com o arquivo")
    print("  etapa 3 ou 4  -> problema de reprojecao (WarpedVRT)")
    print("  etapa 5       -> problema no codigo do costa_br")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
