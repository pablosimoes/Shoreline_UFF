"""Correção de maré por declividade e estimativa da declividade.

A linha d'água instantânea não é a linha de costa: ela é onde a água estava
naquele minuto. Para um nível de água ``z`` e uma face de praia de
declividade ``tan(beta)``, a linha d'água está deslocada na horizontal em::

    dx = (z - z_alvo) / tan(beta)

Corrigir esse deslocamento permite usar TODAS as cenas e referi-las a um
mesmo nível (tipicamente 0 m, o nível médio do mar), em vez de descartar as
que caem fora de uma janela. Em simulação (ver ``validation/``), isso reduz a
incerteza da tendência de cerca de 0,26 m/ano para 0,08 m/ano em 30 anos.

LIMITES, explicitamente:

- a correção supõe perfil linear na faixa de varrido da maré. Em praia com
  berma, degrau ou terraço de maré baixa isso falha nas marés extremas;
- ela corrige a maré ASTRONÔMICA. Maré meteorológica e espraiamento não
  entram no modelo de maré e permanecem no resíduo (ver ``runup_offset``);
- declividade errada vira erro proporcional à maré: com beta 20% errado e
  maré de 0,5 m, o erro é de 2 m.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def tidal_offset(tide, slope: float, z_target: float = 0.0) -> np.ndarray:
    """Deslocamento horizontal a SUBTRAIR da distância observada, em metros.

    Positivo quando a maré está acima do alvo (linha d'água empurrada para
    terra; ao corrigir, a linha volta para o mar).
    """
    if slope <= 0:
        raise ValueError("a declividade (tan beta) deve ser positiva")
    return (np.asarray(tide, dtype="float64") - float(z_target)) / float(slope)


def correct_distances(
    frame,
    slope,
    z_target: float = 0.0,
    tide_field: str = "tide_msl",
    distance_field: str = "distance",
    by: str = "transect_id",
):
    """Aplica a correção de maré às distâncias por transecto.

    ``slope`` pode ser um escalar (mesma declividade em toda a área) ou um
    mapeamento ``{transect_id: tan_beta}``. A coluna ``distance_corrected``
    é criada; ``distance`` é preservada para comparação.

    A convenção segue :func:`costa_br.transects.generate_transects`, com a
    origem em terra e a direção para o mar: maré alta faz a linha d'água
    recuar, logo distância MENOR, e a correção soma de volta.
    """
    frame = frame.copy()
    tide = frame[tide_field].to_numpy(dtype="float64")
    if np.isscalar(slope):
        slopes = np.full(tide.shape, float(slope))
    else:
        slopes = frame[by].map(slope).to_numpy(dtype="float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        offset = (tide - z_target) / slopes
    frame["tide_offset"] = offset
    frame["slope_used"] = slopes
    frame["distance_corrected"] = frame[distance_field].to_numpy(
        dtype="float64"
    ) + offset
    return frame


def estimate_slope(
    tide,
    distance,
    slope_grid=None,
    min_points: int = 15,
    min_tide_range: float = 0.4,
):
    """Estima tan(beta) minimizando a variância da posição corrigida.

    Ideia (Vos et al., 2019/2020): a excursão horizontal da linha d'água é
    modulada pela declividade. Varrendo valores candidatos de tan(beta) e
    corrigindo a série, a declividade correta é a que remove a correlação
    entre maré e posição, isto é, a que deixa a série corrigida com a menor
    dispersão.

    Devolve ``(tan_beta, diagnostico)``. ``tan_beta`` é ``nan`` quando a
    série é curta ou a faixa de maré amostrada é pequena demais para
    distinguir declividades — caso em que é mais honesto não estimar do que
    entregar um número sem sustentação.
    """
    tide = np.asarray(tide, dtype="float64")
    distance = np.asarray(distance, dtype="float64")
    ok = np.isfinite(tide) & np.isfinite(distance)
    tide, distance = tide[ok], distance[ok]

    diagnostics = {
        "n": int(tide.size),
        "tide_range": float(np.ptp(tide)) if tide.size else 0.0,
    }
    if tide.size < min_points or diagnostics["tide_range"] < min_tide_range:
        diagnostics["reason"] = (
            f"série curta (n={tide.size}) ou faixa de maré pequena "
            f"({diagnostics['tide_range']:.2f} m)"
        )
        return float("nan"), diagnostics

    # remove a tendência de longo prazo antes de estimar, senão a erosão
    # entra na variância e puxa a estimativa
    index = np.arange(tide.size, dtype="float64")
    trend = np.polyfit(index, distance, 1)
    detrended = distance - np.polyval(trend, index)

    if slope_grid is None:
        slope_grid = np.arange(0.005, 0.305, 0.0025)
    slope_grid = np.asarray(slope_grid, dtype="float64")

    variances = np.array(
        [float(np.var(detrended + tide / s)) for s in slope_grid]
    )
    best = int(np.argmin(variances))
    tan_beta = float(slope_grid[best])

    diagnostics.update(
        {
            "variance_raw": float(np.var(detrended)),
            "variance_corrected": float(variances[best]),
            "variance_reduction": float(
                1.0 - variances[best] / np.var(detrended)
            )
            if np.var(detrended) > 0
            else np.nan,
            "at_grid_edge": best in (0, slope_grid.size - 1),
        }
    )
    if diagnostics["at_grid_edge"]:
        diagnostics["reason"] = (
            "mínimo na borda da grade de busca: declividade não identificada"
        )
        return float("nan"), diagnostics
    if diagnostics["variance_reduction"] < 0.05:
        diagnostics["reason"] = (
            "correção reduz a variância em menos de 5%: sinal de maré fraco "
            "na série, declividade não identificada"
        )
        return float("nan"), diagnostics
    return tan_beta, diagnostics


def runup_offset(hs, slope: float, coefficient: float = 0.35) -> np.ndarray:
    """Deslocamento devido ao espraiamento, em metros (para TERRA).

    Aproximação linear ``R = coefficient * Hs``, convertida em horizontal
    pela declividade. Serve para estimar a ordem de grandeza do viés quando
    há série de altura significativa de onda (ERA5, WAVERYS, boia do PNBOIA)
    — não substitui uma formulação completa como Stockdon et al. (2006), que
    depende também do período e da declividade.

    Este termo é um VIÉS, não ruído: o espraiamento empurra a linha d'água
    sempre no mesmo sentido. A mediana anual NÃO o remove. Ele não contamina
    a tendência enquanto o clima de ondas for estacionário; se houver
    mudança no clima de ondas ao longo da série, contamina.
    """
    hs = np.asarray(hs, dtype="float64")
    if slope <= 0:
        raise ValueError("a declividade (tan beta) deve ser positiva")
    return -(coefficient * hs) / float(slope)
