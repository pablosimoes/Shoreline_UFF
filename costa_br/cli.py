"""Linha de comando.

    python -m costa_br.cli exemplo > guanabara.json
    python -m costa_br.cli mares --config guanabara.json
    python -m costa_br.cli rodar --config guanabara.json
    python -m costa_br.cli taxas --config guanabara.json --baseline base.gpkg
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import numpy as np
from dataclasses import asdict

from .pipeline import Config, run, run_rates

EXEMPLO = {
    "name": "guanabara",
    "bbox": [-43.30, -22.98, -43.10, -22.80],
    "year_start": 1985,
    "year_end": 2025,
    "backend": "inpe",
    "resolution": 30.0,
    "max_cloud_scene": 80.0,
    "max_cloud_roi": 0.40,
    "tide_model": "FES2022",
    "tide_directory": None,
    "tide_station": None,
    "tide_central_fraction": 0.50,
    "tide_target": 0.0,
    "threshold_method": "otsu",
    "min_waterbody_area": 2250000.0,
    "min_island_area": 810000.0,
    "min_scenes_per_year": 3,
    "output_dir": "saida/guanabara",
}


def _load_baseline(path: str):
    import geopandas as gpd

    return gpd.read_file(path)


def _comando_regime(args) -> int:
    """Diagnóstico de maré de um sítio, sem tocar no catálogo de imagens."""
    import pandas as pd

    from .composite import classify_regime
    from .tides import PyTMDEngine, compare_models

    if args.lon is not None and args.lat is not None:
        lon, lat = float(args.lon), float(args.lat)
        tide_dir = args.tide_dir
    elif args.point:
        lon, lat = (float(v) for v in args.point.replace(" ", "").split(","))
        tide_dir = args.tide_dir
    elif args.config:
        config = Config.from_json(args.config)
        lon, lat = config.centre
        tide_dir = args.tide_dir or config.tide_directory
    else:
        print(
            "informe um sítio de uma destas formas:\n"
            "  --lon -44.3 --lat -2.6          (mais simples com negativos)\n"
            '  --point="-44.3,-2.6"\n'
            "  --config arquivo.json           (usa o centro do bbox)",
            file=sys.stderr,
        )
        return 2

    nomes = [n.strip() for n in args.models.split(",") if n.strip()]
    motores = {n: PyTMDEngine(n, directory=tide_dir) for n in nomes}
    instantes = pd.date_range(
        f"{args.year}-01-01", f"{args.year}-12-31 23:00", freq="1h", tz="UTC"
    ).to_pydatetime()

    print(f"\nsítio: {lon:.4f}, {lat:.4f}   ({args.year}, horário)\n")

    principal = nomes[0]
    alturas = motores[principal].predict(instantes, lon, lat)
    validos = alturas[np.isfinite(alturas)]
    if validos.size == 0:
        print(f"{principal}: nenhuma previsão válida neste sítio")
        return 1
    faixa = float(validos.max() - validos.min())

    regime = classify_regime(faixa)
    print(regime.report())

    print("\n--- máscara do modelo")
    sonda = motores[principal].probe_mask(lon, lat)
    if not sonda["on_land"]:
        print("  o sítio cai em célula de ÁGUA: sem extrapolação")
    else:
        distancia = sonda["distance_km"]
        print(f"  o sítio cai em célula de TERRA no {principal}")
        if np.isnan(distancia):
            print(f"  nenhuma água válida em {sonda['radius_km']:.0f} km: "
                  "este sítio não é representável por este modelo")
        else:
            print(f"  água válida mais próxima a {distancia:.1f} km")
            if distancia > 10.0:
                print("  AVISO: distância grande. A maré usada é a de água "
                      "aberta, sem a amplificação nem o atraso de fase do "
                      "corpo d'água interno. Use constantes locais.")

    if len(nomes) > 1:
        print("\n--- discordância entre modelos (estimativa de incerteza)")
        try:
            comparacao = compare_models(motores, instantes, lon, lat)
        except Exception as exc:  # noqa: BLE001
            print(f"  não foi possível comparar: {exc}")
        else:
            for (a, b), rms in comparacao.pairwise_rms.items():
                print(f"  {a} vs {b}: RMS {rms:.3f} m")
            horizontal = comparacao.horizontal_uncertainty(args.slope)
            print(f"  maior RMS: {comparacao.max_rms:.3f} m vertical "
                  f"= {horizontal:.1f} m horizontais a tan(beta)={args.slope}")
            if horizontal > 30.0:
                print("  AVISO: incerteza de maré acima de um pixel Landsat")
    else:
        print("\n--- discordância entre modelos")
        print("  só um modelo informado. Com dois (ex.: --models EOT20,FES2022)")
        print("  a divergência entre eles vira estimativa de incerteza, sem")
        print("  precisar de marégrafo.")

    print(f"\n--- sugestão para a configuração deste sítio")
    print(f'  "tide_central_fraction": {regime.recommended_central_fraction},')
    if not regime.slope_correction_viable:
        print("  (não use --slope no comando taxas neste regime)")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="costa_br",
        description="Linha de costa a partir de STAC aberto, sem Earth Engine",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="log detalhado"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("exemplo", help="imprime uma configuração de exemplo")

    p_mares = sub.add_parser(
        "mares",
        help="só catálogo e maré: diagnostica amostragem antes de baixar pixel",
    )
    p_mares.add_argument("--config", required=True)

    p_rodar = sub.add_parser("rodar", help="pipeline completo até as linhas")
    p_rodar.add_argument("--config", required=True)

    p_reg = sub.add_parser(
        "regime",
        help="regime de maré, máscara do modelo e discordância entre modelos",
    )
    p_reg.add_argument("--config", help="usa o centro do bbox da configuração")
    p_reg.add_argument(
        "--point",
        help="alternativa ao config: 'lon,lat'. Com coordenada negativa use "
             "a forma com igual: --point=\"-44.3,-2.6\"",
    )
    p_reg.add_argument(
        "--lon", type=float,
        help="longitude, aceita negativo sem aspas: --lon -44.3",
    )
    p_reg.add_argument("--lat", type=float, help="latitude: --lat -2.6")
    p_reg.add_argument(
        "--models", default="EOT20",
        help="modelos separados por vírgula, ex.: EOT20,FES2022",
    )
    p_reg.add_argument("--tide-dir", default=None)
    p_reg.add_argument("--year", type=int, default=2020)
    p_reg.add_argument(
        "--slope", type=float, default=0.05,
        help="tan(beta) para converter a incerteza em metros horizontais",
    )

    p_taxas = sub.add_parser("taxas", help="transectos e taxas de variação")
    p_taxas.add_argument("--config", required=True)
    p_taxas.add_argument("--baseline", required=True, help="vetor de linha base")
    p_taxas.add_argument("--spacing", type=float, default=100.0)
    p_taxas.add_argument("--length", type=float, default=500.0)
    p_taxas.add_argument("--offset", type=float, default=-100.0)
    p_taxas.add_argument("--flip", action="store_true")
    p_taxas.add_argument(
        "--slope", type=float, default=None,
        help="tan(beta) para correção de maré; omita para não corrigir",
    )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "exemplo":
        print(json.dumps(EXEMPLO, indent=2, ensure_ascii=False))
        return 0

    # O regime aceita --point sem configuração, então despacha ANTES de
    # carregar o arquivo: carregar aqui quebrava `regime --point`.
    if args.command == "regime":
        return _comando_regime(args)

    config = Config.from_json(args.config)

    if args.command == "mares":
        result = run(config, dry_run=True)
        if result.tide_stats:
            print(result.tide_stats.report())
        if result.scenes is not None:
            n_in = int(result.scenes["in_window"].sum())
            print(f"{len(result.scenes)} cenas, {n_in} dentro da janela")
            print(
                result.scenes.groupby("year")["in_window"].sum().to_string()
            )
        for warning in result.warnings:
            print(f"AVISO: {warning}", file=sys.stderr)
        return 0

    if args.command == "rodar":
        result = run(config)
        for warning in result.warnings:
            print(f"AVISO: {warning}", file=sys.stderr)
        print(f"anos processados: {len(result.per_year)}")
        return 0 if result.per_year else 1

    if args.command == "taxas":
        result = run(config)
        _, table = run_rates(
            result,
            baseline=_load_baseline(args.baseline),
            spacing=args.spacing,
            length=args.length,
            offset=args.offset,
            flip=args.flip,
            slope=args.slope,
        )
        print(table.describe().to_string())
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
