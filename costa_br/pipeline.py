"""Orquestração: de um ROI e um intervalo de anos às linhas e taxas.

Fluxo:

1. busca as cenas no STAC (:mod:`costa_br.catalog`);
2. prevê a maré no instante de cada uma (:mod:`costa_br.tides`);
3. diagnostica a amostragem de maré, classifica o regime e define a janela
   adaptativa (:mod:`costa_br.composite`);
4. carrega os índices das cenas selecionadas (:mod:`costa_br.imagery`);
5. compõe a mediana anual, separa continente de massa d'água e extrai a
   linha sub-pixel (:mod:`costa_br.waterline`);
6. opcionalmente mede transectos, corrige por maré e ajusta taxas
   (:mod:`costa_br.transects`, :mod:`costa_br.correct`).

Nada aqui depende do Earth Engine.

UM PIPELINE SÓ
--------------

Esta função é a única implementação do fluxo. O notebook interativo **não**
tem uma cópia dela: ele passa um observador (:mod:`costa_br.observador`) que
desenha as figuras conforme os eventos chegam. Antes havia duas cópias, uma
aqui e outra escrita dentro do notebook, que já tinham começado a divergir —
a do notebook tinha a classificação de regime e a galeria por cena, esta
tinha ``selection="best_tide"`` e a janela em nível de redução. As duas
funcionalidades estão aqui agora.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import composite, imagery, waterline
from .catalog import get_catalog
from .observador import Silencioso, notificar
from .tides import HarmonicEngine, PyTMDEngine, TideStation, tag_scenes

logger = logging.getLogger(__name__)


@dataclass
class Config:
    """Configuração de uma rodada."""

    name: str
    bbox: tuple[float, float, float, float]
    year_start: int
    year_end: int

    backend: str = "inpe"
    resolution: float = 30.0
    epsg: int | None = None
    max_cloud_scene: float = 80.0
    max_cloud_roi: float = 0.40
    platforms: tuple[str, ...] | None = None

    tide_model: str = "FES2022"
    tide_directory: str | None = None
    tide_station: dict | None = None
    #: ``None`` usa a fração recomendada para o regime de maré do sítio
    #: (micro 1,00 | meso 0,50 | macro 0,25). Informe um número para fixar.
    tide_central_fraction: float | None = None
    tide_target: float | None = 0.0
    tide_window: tuple[float, float] | None = None
    #: janela em metros sobre o NÍVEL DE REDUÇÃO, convertida usando o z0 da
    #: estação. Usar isto, e não tide_window, ao reaproveitar limiares de
    #: tábua de maré.
    tide_window_nr: tuple[float, float] | None = None

    #: "median" compõe a mediana anual de todas as cenas na janela;
    #: "best_tide" usa UMA cena por ano, a de maré mais próxima do alvo —
    #: reproduz o comportamento do fluxo original em Earth Engine.
    selection: str = "median"

    #: "multiotsu" (padrão), "kmeans" ou "otsu".
    #:
    #: O PADRÃO MUDOU de "otsu" para "multiotsu". Motivo no cabeçalho de
    #: :mod:`costa_br.waterline`: em estuário túrbido o Otsu de duas classes
    #: pula para dentro do corpo d'água quando o continente ocupa menos de
    #: cerca de um quarto da ROI válida, e essa fração varia de ano para ano
    #: com a máscara de nuvem. Para reproduzir o comportamento antigo,
    #: ponha "otsu" explicitamente.
    threshold_method: str = "multiotsu"
    #: número de classes do multi-Otsu ou de agrupamentos do k-médias
    threshold_k: int = 3
    #: z-score dos atributos antes do k-médias. Relevante: sem isso o
    #: atributo de maior variância domina a distância euclidiana.
    padronizar: bool = True
    #: índices a carregar. ("mndwi",) é o mais barato: 3 leituras de COG por
    #: cena. Acrescentar "ndvi" e "ndwi" leva a 5, cerca de +67% de rede, e
    #: só vale a pena com threshold_method="kmeans".
    indices: tuple[str, ...] = ("mndwi",)
    #: LEGADO: só tem efeito em compute_threshold chamado à mão. O
    #: classificador novo decide a partição por rotulagem, não por posição.
    threshold_index: int = 0

    min_waterbody_area: float = 2.25e6
    min_island_area: float = 8.1e5
    min_scenes_per_year: int = 3
    min_pixel_count: int = 2
    #: corte de contraste (MNDWI por 100 m) para descartar linha de borda de
    #: pluma. None = não filtra, apenas mede e grava no atributo "contraste".
    #: Calibre com o notebook de comparação antes de ligar.
    contraste_minimo: float | None = None
    #: guarda o raster de cada cena do ano para o observador desenhar a
    #: galeria. Custa memória (~1,8 MB por cena a 30 m numa ROI de 20 km).
    guardar_rasters: bool = False

    output_dir: str = "saida"

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("bbox", "tide_window", "tide_window_nr", "platforms", "indices"):
            if data.get(key) is not None:
                data[key] = tuple(data[key])
        return cls(**data)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @property
    def centre(self) -> tuple[float, float]:
        west, south, east, north = self.bbox
        return ((west + east) / 2.0, (south + north) / 2.0)

    @property
    def tamanho_km(self) -> tuple[float, float]:
        """Largura e altura da ROI em quilômetros."""
        oeste, sul, leste, norte = self.bbox
        lat = (sul + norte) / 2.0
        return (
            (leste - oeste) * 111.32 * float(np.cos(np.radians(lat))),
            (norte - sul) * 110.57,
        )


@dataclass
class Result:
    """Saída de uma rodada."""

    config: Config
    scenes: object = None
    tide_stats: object = None
    regime: object = None
    shorelines: object = None
    per_year: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def resumo(self):
        """Resumo anual como ``DataFrame``."""
        import pandas as pd

        return pd.DataFrame(self.per_year)

    @property
    def anos_nao_confiaveis(self) -> list[int]:
        """Anos em que a rotulagem caiu na reserva. Não use em regressão."""
        return [a["year"] for a in self.per_year if not a.get("confiavel", True)]


def build_tide_engine(config: Config):
    """Escolhe o motor de maré conforme a configuração."""
    if config.tide_station:
        station = TideStation.from_dict(config.tide_station)
        logger.info("maré por constantes locais: %s", station.name)
        return HarmonicEngine(station), station
    logger.info("maré pelo modelo global %s", config.tide_model)
    return PyTMDEngine(config.tide_model, config.tide_directory), None


def resolve_tide_window(config: Config, station) -> tuple[float, float] | None:
    """Converte a janela de NR para NMM quando necessário."""
    if config.tide_window_nr is not None:
        if station is None or not station.z0:
            raise ValueError(
                "tide_window_nr exige uma estação com z0 (altura do nível "
                "médio sobre o NR); sem isso a janela fica no datum errado"
            )
        low, high = config.tide_window_nr
        return (float(low - station.z0), float(high - station.z0))
    return config.tide_window


def run(config: Config, dry_run: bool = False, observador=None) -> Result:
    """Executa o pipeline.

    ``dry_run`` para apenas catálogo e maré. ``observador`` recebe os eventos
    das etapas (ver :mod:`costa_br.observador`); sem ele, nada é mostrado
    além dos ``logger``.
    """
    import pandas as pd

    obs = observador or Silencioso()
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = Result(config=config)

    def avisar(texto: str) -> None:
        result.warnings.append(texto)
        notificar(obs, "aviso", texto)

    lon, lat = config.centre
    largura, altura = config.tamanho_km
    notificar(obs, "inicio", config, largura, altura)
    if max(largura, altura) > 25:
        avisar(
            f"área de {largura:.0f} x {altura:.0f} km: a maré é calculada só "
            "no centro; considere dividir a área"
        )

    engine, station = build_tide_engine(config)
    catalog = get_catalog(config.backend)

    logger.info(
        "buscando cenas %d-%d em %s", config.year_start, config.year_end, config.bbox
    )
    try:
        scenes = catalog.search(
            bbox=config.bbox,
            start=f"{config.year_start}-01-01",
            end=f"{config.year_end}-12-31",
            max_cloud=config.max_cloud_scene,
            platforms=config.platforms,
        )
    except Exception as exc:  # noqa: BLE001 - rede/DNS/catálogo fora do ar
        raise RuntimeError(
            f"não foi possível acessar o catálogo {config.backend!r}: "
            f"{str(exc)[:150]}\nVerifique a internet ou troque o backend "
            "('mpc' <-> 'inpe')."
        ) from None
    if not scenes:
        avisar("nenhuma cena encontrada para o ROI e período")
        return result
    logger.info("%d cenas encontradas", len(scenes))
    notificar(obs, "catalogo", scenes)

    estimated = sum(1 for s in scenes if s.time_source == "estimated")
    if estimated:
        avisar(
            f"{estimated} cenas com hora de aquisição estimada pela órbita "
            "(MTL inacessível); erro de maré da ordem de 1-2 cm"
        )

    # --- maré e regime -------------------------------------------------
    tagged = tag_scenes(scenes, engine, lon, lat)
    stats = composite.tide_statistics(tagged, engine, lon, lat)
    regime = composite.classify_regime(stats.modelled_range)
    result.tide_stats, result.regime = stats, regime
    logger.info("maré: %s", stats.report())

    fracao = config.tide_central_fraction
    if fracao is None:
        fracao = regime.recommended_central_fraction
        logger.info(
            "fração da janela não informada; usando %.2f do regime %s",
            fracao, regime.regime,
        )
    notificar(obs, "mare", tagged, stats, regime)

    if abs(stats.tide_bias) > 0.10:
        avisar(
            f"viés de amostragem de maré de {stats.tide_bias:+.2f} m: a órbita "
            "visita este sítio preferencialmente em uma fase da maré"
        )
    if not regime.slope_correction_viable:
        avisar(
            "macromaré: o modelo global extrapolado pode não bastar; valide "
            "contra marégrafo e prefira constantes locais"
        )

    window = resolve_tide_window(config, station)
    tagged = composite.select_scenes(
        tagged,
        tide_window=window,
        central_fraction=fracao,
        target=config.tide_target,
        min_per_year=config.min_scenes_per_year,
    )
    window = tagged.attrs["tide_window"]
    logger.info("janela de maré: %.2f a %.2f m (NMM)", *window)
    tagged.to_csv(out / f"{config.name}_cenas.csv", index=False)
    result.scenes = tagged
    notificar(obs, "janela", tagged, window)

    if dry_run:
        return result

    # --- grade ----------------------------------------------------------
    grid = imagery.target_grid(
        config.bbox, resolution=config.resolution, epsg=config.epsg
    )
    logger.info(
        "grade: %s %dx%d a %.0f m", grid.crs, grid.width, grid.height, grid.resolution
    )
    notificar(obs, "grade", grid)

    by_id = {s.item_id: s for s in scenes}
    all_lines = []
    ultima_composicao = None

    if config.selection not in ("median", "best_tide"):
        raise ValueError(
            f"selection={config.selection!r} desconhecido; use 'median' ou 'best_tide'"
        )

    alvo = config.tide_target if config.tide_target is not None else 0.0
    if config.selection == "best_tide":
        # Sem janela: ordena TODAS as cenas do ano pela distância da maré
        # ao alvo e usa a primeira que sobreviver ao filtro de nuvem da ROI.
        candidatas = tagged[tagged["tide_msl"].notna()].copy()
        candidatas["dist_mare"] = (candidatas["tide_msl"] - alvo).abs()
        candidatas = candidatas.sort_values(["year", "dist_mare"])
        logger.info("seleção por melhor maré: uma cena por ano, alvo %.2f m", alvo)
    else:
        candidatas = tagged[tagged["in_window"]]

    indices = tuple(config.indices or ("mndwi",))
    if config.threshold_method == "kmeans" and indices == ("mndwi",):
        logger.warning(
            "kmeans com um atributo só equivale ao multi-Otsu e é mais lento; "
            "acrescente 'ndvi' a config.indices ou use threshold_method='multiotsu'"
        )

    # --- laço de anos ----------------------------------------------------
    for year, group in candidatas.groupby("year"):
        notificar(obs, "ano_inicio", int(year), len(group))
        rasters, kept_tides, infos, por_id = [], [], [], {}

        for _, row in group.iterrows():
            scene = by_id[row["item_id"]]
            try:
                # Com só o MNDWI, chama load_mndwi em vez de load_indices.
                # São a mesma coisa (uma é casca da outra), mas manter esta
                # chamada preserva todo código que substitui load_mndwi —
                # os testes do pipeline e os scripts de validação fazem isso.
                raster = (
                    imagery.load_mndwi(scene, grid)
                    if indices == ("mndwi",)
                    else imagery.load_indices(scene, grid, indices=indices)
                )
            except Exception as exc:  # noqa: BLE001 - rede/COG
                logger.warning("falha ao carregar %s: %s", scene.item_id, exc)
                continue
            inutil = raster.cloud_fraction_roi()
            usada = inutil <= config.max_cloud_roi
            infos.append(
                {
                    "item_id": row["item_id"],
                    "data": row["datetime"],
                    "mare": row["tide_msl"],
                    "inutil": inutil,
                    "usada": usada,
                }
            )
            if config.guardar_rasters:
                por_id[row["item_id"]] = raster
            if not usada:
                logger.debug(
                    "%s descartada: %.0f%% da ROI inutilizável",
                    scene.item_id, 100 * inutil,
                )
                continue
            rasters.append(raster)
            kept_tides.append(row["tide_msl"])
            if config.selection == "best_tide":
                logger.info(
                    "%d: escolhida %s, maré %+.3f m (desvio %.3f m do alvo)",
                    year, row["item_id"], row["tide_msl"],
                    abs(row["tide_msl"] - alvo),
                )
                break

        quadro = pd.DataFrame(infos)
        notificar(obs, "ano_cenas", int(year), quadro, por_id, grid)

        if not rasters:
            avisar(f"{year}: nenhuma cena utilizável após nuvem")
            continue
        if config.selection == "median" and len(rasters) < config.min_scenes_per_year:
            avisar(
                f"{year}: apenas {len(rasters)} cena(s) na janela; a mediana "
                "não é robusta e a linha deste ano deve ser lida com reserva"
            )

        contagem_minima = 1 if config.selection == "best_tide" else config.min_pixel_count
        comp = composite.median_composite(
            rasters, year=int(year), tide_values=kept_tides,
            tide_window=window, min_count=contagem_minima,
        )
        notificar(obs, "ano_mediana", int(year), comp, grid)

        # atributos extras para o k-médias, medianos como o MNDWI
        extras = None
        if config.threshold_method == "kmeans":
            extras = {}
            for nome in ("ndvi", "ndwi"):
                camadas = [getattr(r, nome) for r in rasters]
                if any(c is None for c in camadas):
                    continue
                with np.errstate(invalid="ignore"):
                    extras[nome] = np.nanmedian(np.stack(camadas, axis=0), axis=0)
            extras = extras or None

        lines, agua, thresholds, separability = waterline.extract_waterline(
            comp.mndwi,
            grid,
            method=config.threshold_method,
            index=config.threshold_index,
            min_waterbody_area=config.min_waterbody_area,
            min_island_area=config.min_island_area,
            valid=comp.valid(config.min_pixel_count),
            atributos_extra=extras,
            k=config.threshold_k,
            padronizar=config.padronizar,
            contraste_minimo=config.contraste_minimo,
            attributes={
                "year": int(year),
                "n_scenes": comp.n_scenes,
                "tide_mean": comp.tide_mean,
            },
        )
        cl = thresholds.classificacao
        confiavel = cl.confiavel if cl is not None else True
        notificar(obs, "ano_limiar", int(year), comp, cl or thresholds)
        notificar(obs, "ano_agua", int(year), comp, agua, grid)

        # O limiar e a separabilidade só existem DEPOIS da chamada, então não
        # podem entrar em `attributes` — Python avalia os argumentos antes.
        if len(lines):
            lines["threshold"] = float(thresholds.value)
            lines["separability"] = float(separability)
            lines["metodo"] = thresholds.method
            lines["confiavel"] = bool(confiavel)
        notificar(obs, "ano_linhas", int(year), comp, lines, grid, 0)

        if not confiavel:
            avisar(
                f"{year}: rotulagem não plausível ({cl.motivo}); caiu no Otsu "
                "de 2 classes — a linha existe mas não deve entrar em regressão"
            )
        if separability < 0.5:
            avisar(
                f"{year}: separabilidade {separability:.2f} — histograma pouco "
                "bimodal, o limiar é mal definido neste ano"
            )
        logger.info(
            "%d: %d cenas, %s, limiar %.3f, separabilidade %.2f, %d linhas",
            year, comp.n_scenes, thresholds.method, thresholds.value,
            separability, len(lines),
        )

        contrastes = (
            np.asarray(lines["contraste"], dtype=float)
            if len(lines) and "contraste" in lines
            else np.zeros(0)
        )
        result.per_year.append(
            {
                "year": int(year),
                "n_scenes": comp.n_scenes,
                "metodo": thresholds.method,
                "confiavel": bool(confiavel),
                "motivo": "" if cl is None else cl.motivo,
                "threshold": float(thresholds.value),
                "separability": float(separability),
                "vao": float(cl.vao) if cl is not None else float("nan"),
                "tide_mean": float(comp.tide_mean),
                "tide_offset": float(abs(comp.tide_mean - alvo)),
                "contraste_mediano": (
                    float(np.median(contrastes)) if contrastes.size else float("nan")
                ),
                "items": ";".join(comp.item_ids),
                "line_length_m": float(lines.length.sum()) if len(lines) else 0.0,
            }
        )
        if len(lines):
            all_lines.append(lines)
        ultima_composicao = comp

    # --- saída ------------------------------------------------------------
    if all_lines:
        import geopandas as gpd

        shorelines = gpd.GeoDataFrame(
            pd.concat(all_lines, ignore_index=True), crs=grid.crs
        )
        shorelines.to_file(out / f"{config.name}_linhas.gpkg", driver="GPKG")
        result.shorelines = shorelines
        logger.info("linhas gravadas: %s", out / f"{config.name}_linhas.gpkg")

    if result.per_year:
        pd.DataFrame(result.per_year).to_csv(
            out / f"{config.name}_resumo_anual.csv", index=False
        )
    if result.warnings:
        (out / f"{config.name}_avisos.txt").write_text(
            "\n".join(result.warnings), encoding="utf-8"
        )
    notificar(obs, "final", result, grid, ultima_composicao)
    return result


def run_rates(
    result: Result,
    baseline,
    spacing: float = 100.0,
    length: float = 500.0,
    offset: float = -100.0,
    flip: bool = False,
    slope: float | None = None,
    somente_confiaveis: bool = True,
):
    """Mede transectos e ajusta taxas sobre as linhas anuais de ``result``.

    Com ``slope`` informado, aplica a correção de maré às distâncias usando
    a maré média de cada composição anual.

    ``somente_confiaveis`` descarta os anos em que a rotulagem caiu na
    reserva. É o padrão porque um ano cuja linha nasceu dentro do corpo
    d'água envenena a regressão inteira: ele entra como um salto de centenas
    de metros e a tendência sai significativa sem ser real.
    """
    from . import correct
    from .transects import generate_transects, intersect, rates, transects_to_gdf

    if result.shorelines is None or len(result.shorelines) == 0:
        raise ValueError("o resultado não tem linhas de costa")

    linhas = result.shorelines
    if somente_confiaveis and "confiavel" in linhas.columns:
        descartados = sorted(set(linhas.loc[~linhas["confiavel"], "year"]))
        if descartados:
            logger.warning(
                "anos descartados por rotulagem não confiável: %s", descartados
            )
            linhas = linhas[linhas["confiavel"]].copy()
        if linhas.empty:
            raise ValueError(
                "todos os anos foram marcados como não confiáveis; reveja o "
                "método de limiarização antes de calcular taxas"
            )

    out = Path(result.config.output_dir)
    transects = generate_transects(
        baseline, spacing=spacing, length=length, offset=offset, flip=flip
    )
    transects_to_gdf(transects, linhas.crs).to_file(
        out / f"{result.config.name}_transectos.gpkg", driver="GPKG"
    )

    measured = intersect(transects, linhas, label_field="year")
    if measured.empty:
        raise ValueError(
            "nenhum transecto cruzou as linhas: reveja flip, offset e length"
        )
    tide_by_year = linhas.groupby("year")["tide_mean"].first().to_dict()
    measured["tide_msl"] = measured["year"].map(tide_by_year)

    column = "distance"
    if slope is not None:
        measured = correct.correct_distances(
            measured, slope=slope, z_target=result.config.tide_target or 0.0
        )
        column = "distance_corrected"

    table = rates(measured, time_field="year", column=column)
    measured.to_csv(out / f"{result.config.name}_distancias.csv", index=False)
    table.to_csv(out / f"{result.config.name}_taxas.csv", index=False)

    significant = int(table["significant"].sum())
    logger.info(
        "%d transectos, %d com taxa significativa a 95%%", len(table), significant
    )
    return measured, table
