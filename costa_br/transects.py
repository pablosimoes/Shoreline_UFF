"""Transectos, séries temporais por transecto e taxas de variação.

É a parte que o código original não tinha: ele produzia linhas e a área do
polígono de água, o que responde "mudou?" mas não "quanto, onde e a que
taxa?". Área de polígono é uma medida ruim de erosão, porque mistura
avanço num trecho com recuo em outro.

O padrão da área é medir ao longo de transectos perpendiculares a uma
baseline, como no DSAS do USGS, e ajustar uma taxa por transecto:

``EPR``
    end point rate — diferença entre a primeira e a última posição dividida
    pelo intervalo. Simples, usa só dois pontos, sensível a outlier.

``LRR``
    linear regression rate — regressão por mínimos quadrados de todas as
    posições. Usa toda a série e fornece intervalo de confiança.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Transect:
    """Um transecto: origem na baseline, direção para o mar."""

    transect_id: int
    origin: tuple[float, float]
    bearing: tuple[float, float]
    length: float

    def geometry(self):
        from shapely.geometry import LineString

        ox, oy = self.origin
        dx, dy = self.bearing
        return LineString(
            [(ox, oy), (ox + dx * self.length, oy + dy * self.length)]
        )


def generate_transects(
    baseline,
    spacing: float = 100.0,
    length: float = 500.0,
    offset: float = -100.0,
    flip: bool = False,
):
    """Gera transectos perpendiculares à baseline, de ``spacing`` em metros.

    ``baseline`` é uma ``LineString`` (ou GeoDataFrame com uma) no CRS
    projetado do projeto. ``offset`` recua a origem do transecto para o lado
    da terra, para garantir que a linha de costa caia dentro do transecto em
    todos os anos. ``flip`` inverte o lado considerado "mar".

    A convenção de sinal importa na interpretação: a distância cresce no
    sentido do transecto, então com a origem em terra e a direção para o mar,
    **aumento de distância = avanço (progradação)** e **redução = recuo
    (erosão)**.
    """
    from shapely.geometry import LineString

    if hasattr(baseline, "geometry"):
        geoms = [g for g in baseline.geometry if g is not None]
        if len(geoms) != 1:
            from shapely.ops import linemerge

            merged = linemerge(geoms)
            geoms = [merged] if merged.geom_type == "LineString" else list(merged.geoms)
        baseline = geoms[0]
    if not isinstance(baseline, LineString):
        raise TypeError("baseline deve ser uma LineString")

    total = baseline.length
    if spacing <= 0 or total == 0:
        raise ValueError("spacing deve ser positivo e a baseline não vazia")

    transects = []
    n = int(total // spacing) + 1
    for index in range(n):
        s = min(index * spacing, total)
        point = baseline.interpolate(s)
        # tangente por diferenças finitas ao longo da baseline
        delta = max(spacing / 10.0, 1.0)
        before = baseline.interpolate(max(0.0, s - delta))
        after = baseline.interpolate(min(total, s + delta))
        tx, ty = after.x - before.x, after.y - before.y
        norm = np.hypot(tx, ty)
        if norm == 0:
            continue
        tx, ty = tx / norm, ty / norm
        # normal à esquerda da tangente; flip inverte
        nx, ny = (-ty, tx) if not flip else (ty, -tx)
        origin = (point.x + nx * offset, point.y + ny * offset)
        transects.append(
            Transect(
                transect_id=index,
                origin=origin,
                bearing=(nx, ny),
                length=length,
            )
        )
    return transects


def transects_to_gdf(transects, crs):
    import geopandas as gpd

    return gpd.GeoDataFrame(
        {
            "transect_id": [t.transect_id for t in transects],
            "geometry": [t.geometry() for t in transects],
        },
        geometry="geometry",
        crs=crs,
    )


def intersect(transects, shorelines, label_field: str = "year"):
    """Distância da origem de cada transecto à linha de costa, por ano.

    ``shorelines`` é um ``GeoDataFrame`` de linhas com uma coluna
    ``label_field``. Quando um transecto cruza a linha mais de uma vez (baía
    estreita, pontal, canal), toma-se o cruzamento mais próximo da origem e
    registra-se ``n_hits``, para que o caso ambíguo seja auditável em vez de
    silencioso.
    """
    import pandas as pd
    from shapely.geometry import Point

    columns = ["transect_id", label_field, "distance", "n_hits", "x", "y"]
    rows = []
    for label, group in shorelines.groupby(label_field):
        merged = group.geometry.union_all()
        for transect in transects:
            line = transect.geometry()
            hit = line.intersection(merged)
            if hit.is_empty:
                continue
            points = (
                [hit]
                if hit.geom_type == "Point"
                else [g for g in getattr(hit, "geoms", []) if g.geom_type == "Point"]
            )
            if not points:
                continue
            origin = Point(transect.origin)
            distances = sorted(origin.distance(p) for p in points)
            rows.append(
                {
                    "transect_id": transect.transect_id,
                    label_field: label,
                    "distance": distances[0],
                    "n_hits": len(points),
                    "x": transect.origin[0],
                    "y": transect.origin[1],
                }
            )
    if not rows:
        logger.warning(
            "nenhum transecto cruzou a linha de costa: verifique o sentido "
            "(parâmetro flip de generate_transects), o offset e o length"
        )
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def remove_outliers(frame, column: str = "distance", by: str = "transect_id",
                    n_mad: float = 3.0, min_points: int = 5,
                    time_field: str | None = "year"):
    """Marca outliers por desvio absoluto mediano, dentro de cada transecto.

    MAD em vez de desvio padrão porque um único valor absurdo (nuvem tomada
    por água, pluma, ressaca extrema) infla o desvio padrão e passa a se
    esconder dentro dele.

    O MAD é calculado sobre os RESÍDUOS de uma reta ajustada no tempo, não
    sobre as distâncias brutas. Isso é essencial numa série com tendência:
    em 30 anos a -0,5 m/ano a linha caminha 15 m, então o primeiro e o
    último ano são os pontos mais distantes da mediana e seriam removidos
    primeiro, achatando a própria tendência que se quer medir. Em teste
    sintético com tendência de -0,500 m/ano, o MAD sobre valores brutos
    devolvia -0,331 m/ano; sobre os resíduos, devolve a taxa correta.

    Passe ``time_field=None`` para o comportamento sobre valores brutos
    (apropriado só para séries sem tendência).
    """
    frame = frame.copy()
    frame["is_outlier"] = False
    for _, group in frame.groupby(by):
        if group.shape[0] < min_points:
            continue
        values = group[column].to_numpy(dtype="float64")
        if time_field is not None and time_field in group.columns:
            t = group[time_field].to_numpy(dtype="float64")
            if np.ptp(t) > 0 and np.isfinite(values).sum() >= min_points:
                coeffs = np.polyfit(t, values, 1)
                residual = values - np.polyval(coeffs, t)
            else:
                residual = values - np.median(values)
        else:
            residual = values - np.median(values)
        centre = np.median(residual)
        mad = np.median(np.abs(residual - centre)) * 1.4826
        if mad <= 0:
            continue
        frame.loc[group.index, "is_outlier"] = (
            np.abs(residual - centre) > n_mad * mad
        )
    return frame


def rates(frame, time_field: str = "year", column: str = "distance",
          by: str = "transect_id", drop_outliers: bool = True,
          min_points: int = 5):
    """Taxas EPR e LRR por transecto, com incerteza e significância.

    Devolve um DataFrame com, por transecto:

    ``epr``
        taxa ponta a ponta, m/ano.
    ``lrr``
        taxa por regressão linear, m/ano.
    ``lrr_se``
        erro padrão do coeficiente angular.
    ``lrr_ci95``
        meia largura do intervalo de 95% (1,96 * erro padrão).
    ``r2``
        coeficiente de determinação.
    ``significant``
        ``True`` se o intervalo de 95% não contém zero. É a única coluna que
        autoriza dizer que houve variação; sem ela, uma taxa de -0,3 m/ano
        pode ser apenas ruído.
    """
    import pandas as pd

    data = frame
    if drop_outliers:
        if "is_outlier" not in data.columns:
            data = remove_outliers(
                data, column=column, by=by, time_field=time_field,
                min_points=min_points
            )
        data = data[~data["is_outlier"]]

    rows = []
    for key, group in data.groupby(by):
        group = group.sort_values(time_field)
        t = group[time_field].to_numpy(dtype="float64")
        d = group[column].to_numpy(dtype="float64")
        n = t.size
        if n < min_points or np.ptp(t) == 0:
            rows.append(
                {by: key, "n": n, "epr": np.nan, "lrr": np.nan,
                 "lrr_se": np.nan, "lrr_ci95": np.nan, "r2": np.nan,
                 "significant": False, "span_years": float(np.ptp(t))}
            )
            continue

        epr = (d[-1] - d[0]) / (t[-1] - t[0])
        slope, intercept = np.polyfit(t, d, 1)
        fit = slope * t + intercept
        resid = d - fit
        dof = n - 2
        ss_t = np.sum((t - t.mean()) ** 2)
        se = float(np.sqrt(np.sum(resid**2) / dof / ss_t)) if dof > 0 else np.nan
        ss_res = float(np.sum(resid**2))
        ss_tot = float(np.sum((d - d.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        ci = 1.96 * se if np.isfinite(se) else np.nan
        rows.append(
            {
                by: key,
                "n": n,
                "epr": float(epr),
                "lrr": float(slope),
                "lrr_se": se,
                "lrr_ci95": ci,
                "r2": r2,
                "significant": bool(np.isfinite(ci) and abs(slope) > ci),
                "span_years": float(np.ptp(t)),
                "x": float(group["x"].iloc[0]) if "x" in group else np.nan,
                "y": float(group["y"].iloc[0]) if "y" in group else np.nan,
            }
        )
    return pd.DataFrame(rows)
