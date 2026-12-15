"""Janela de maré adaptativa e composição anual do MNDWI.

Este módulo responde à pergunta central do projeto: o que fazer com a maré.

O código original fixava uma janela absoluta (0,51 a 0,96 m) e ficava com a
PRIMEIRA cena do ano que caísse nela — tipicamente uma imagem por ano. Isso
não generaliza para a costa brasileira, onde a amplitude de maré varia de
cerca de meio metro (RJ, SC) a mais de seis metros (MA, AP): uma janela de
0,51 a 0,96 m não seleciona nada em São Luís e seleciona quase tudo em
Cabo Frio.

A alternativa implementada aqui, na linha do DEA Coastlines, é:

1. prever a maré no instante de cada cena (:mod:`costa_br.tides`);
2. medir a faixa de maré efetivamente AMOSTRADA pelo satélite naquele local;
3. manter as cenas dentro de um percentil central dessa faixa, em torno de
   um nível-alvo — janela relativa, calculada por sítio, sem constante
   mágica;
4. compor a mediana anual do MNDWI das cenas mantidas.

A mediana é o ponto importante. Ela é o que torna o produto robusto a
ressaca, pluma turva e erro de limiar de uma cena individual: para deslocar
a mediana é preciso que MAIS DA METADE das cenas do ano estejam enviesadas
no mesmo sentido. Uma cena ruim não desloca nada.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TideStats:
    """Diagnóstico da amostragem de maré em um sítio."""

    n_total: int
    tide_min: float
    tide_max: float
    tide_mean: float
    tide_median: float
    #: faixa amostrada pelo satélite
    observed_range: float
    #: faixa do modelo no mesmo período, em grade horária
    modelled_range: float
    #: fração da faixa do modelo que o satélite enxerga
    range_coverage: float
    #: diferença entre a maré média vista pelo satélite e a maré média
    #: do modelo. Diferente de zero indica aliasing entre a órbita e o
    #: ciclo de maré: o satélite visita o sítio preferencialmente em certa
    #: fase da maré.
    tide_bias: float
    extra: dict = field(default_factory=dict)

    def report(self) -> str:
        return (
            f"n={self.n_total} cenas | maré observada {self.tide_min:+.2f} a "
            f"{self.tide_max:+.2f} m (faixa {self.observed_range:.2f} m, "
            f"{self.range_coverage:.0%} da faixa modelada) | "
            f"viés de amostragem {self.tide_bias:+.3f} m"
        )


def tide_statistics(
    tagged,
    engine,
    longitude: float,
    latitude: float,
    start: str | None = None,
    end: str | None = None,
    freq: str = "1h",
) -> TideStats:
    """Compara a maré vista pelo satélite com a maré real do período.

    O Landsat revisita o mesmo ponto a cada 16 dias, e 16 dias é quase um
    múltiplo inteiro de vários ciclos de maré. Em alguns sítios isso faz o
    satélite amostrar preferencialmente uma fase da maré — o produto final
    fica sistematicamente deslocado, e nenhum filtro de nuvem revela isso.
    Esta função quantifica o efeito antes de rodar o pipeline inteiro.
    """
    import pandas as pd

    tides = np.asarray(tagged["tide_msl"], dtype="float64")
    tides = tides[np.isfinite(tides)]
    if tides.size == 0:
        raise ValueError("nenhuma maré válida nas cenas fornecidas")

    stamps = pd.to_datetime(tagged["datetime"], utc=True)
    start = start or stamps.min().strftime("%Y-%m-%d")
    end = end or stamps.max().strftime("%Y-%m-%d")
    dense = pd.date_range(start, end, freq=freq, tz="UTC")
    modelled = np.asarray(
        engine.predict(dense.to_pydatetime(), longitude, latitude),
        dtype="float64",
    )
    modelled = modelled[np.isfinite(modelled)]

    observed_range = float(tides.max() - tides.min())
    modelled_range = (
        float(modelled.max() - modelled.min()) if modelled.size else float("nan")
    )
    return TideStats(
        n_total=int(tides.size),
        tide_min=float(tides.min()),
        tide_max=float(tides.max()),
        tide_mean=float(tides.mean()),
        tide_median=float(np.median(tides)),
        observed_range=observed_range,
        modelled_range=modelled_range,
        range_coverage=(
            observed_range / modelled_range if modelled_range else float("nan")
        ),
        tide_bias=(
            float(tides.mean() - modelled.mean()) if modelled.size else float("nan")
        ),
    )


def adaptive_tide_window(
    tides,
    central_fraction: float = 0.50,
    target: float | None = 0.0,
) -> tuple[float, float]:
    """Janela de maré relativa à faixa observada localmente.

    ``central_fraction=0.50`` mantém a metade central da faixa observada,
    centrada em ``target`` (padrão 0 m, o nível médio do mar) — a mesma
    regra do DEA Coastlines. Com ``target=None`` a janela é centrada na
    mediana das marés observadas, útil onde a órbita não amostra o nível
    médio.

    Devolve ``(minimo, maximo)`` em metros sobre o NMM.
    """
    values = np.asarray(tides, dtype="float64")
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("nenhuma maré válida")
    if not 0 < central_fraction <= 1:
        raise ValueError("central_fraction deve estar em (0, 1]")

    low, high = float(values.min()), float(values.max())
    centre = float(np.median(values)) if target is None else float(target)
    half = (high - low) * central_fraction / 2.0
    return centre - half, centre + half


def select_scenes(
    tagged,
    tide_window: tuple[float, float] | None = None,
    central_fraction: float = 0.50,
    target: float | None = 0.0,
    max_cloud: float | None = None,
    min_per_year: int = 3,
):
    """Marca quais cenas entram na composição.

    Acrescenta as colunas ``in_window`` e ``n_year`` ao DataFrame. Anos com
    menos de ``min_per_year`` cenas na janela são sinalizados em
    ``year_ok=False``: eles ainda podem ser processados, mas a mediana de
    duas cenas não é robusta e o relatório precisa dizer isso.
    """
    frame = tagged.copy()
    if tide_window is None:
        tide_window = adaptive_tide_window(
            frame["tide_msl"], central_fraction=central_fraction, target=target
        )
    low, high = tide_window

    ok = frame["tide_msl"].between(low, high) & frame["tide_msl"].notna()
    if max_cloud is not None:
        ok &= frame["cloud_cover"] <= max_cloud
    frame["in_window"] = ok
    counts = frame.loc[ok].groupby("year").size()
    frame["n_year"] = frame["year"].map(counts).fillna(0).astype(int)
    frame["year_ok"] = frame["n_year"] >= min_per_year
    frame.attrs["tide_window"] = (float(low), float(high))
    return frame


@dataclass
class AnnualComposite:
    """Mediana anual do MNDWI."""

    year: int
    mndwi: np.ndarray
    #: número de observações válidas por pixel
    count: np.ndarray
    #: dispersão entre observações (MAD), em unidades de MNDWI
    spread: np.ndarray
    grid: object
    item_ids: list[str]
    tide_mean: float
    tide_window: tuple[float, float]

    @property
    def n_scenes(self) -> int:
        return len(self.item_ids)

    def valid(self, min_count: int = 2) -> np.ndarray:
        return self.count >= min_count


def median_composite(
    rasters,
    year: int,
    tide_values,
    tide_window: tuple[float, float],
    min_count: int = 2,
) -> AnnualComposite:
    """Mediana por pixel do MNDWI de várias cenas do mesmo ano.

    Pixels com menos de ``min_count`` observações válidas saem como NaN, em
    vez de carregar a mediana de uma única cena. Isso evita o pior artefato
    desse tipo de produto: um trecho de linha de costa definido por um único
    dia de imagem, visualmente indistinguível do resto.
    """
    if not rasters:
        raise ValueError(f"nenhum raster para o ano {year}")

    grid = rasters[0].grid
    stack = np.stack([r.mndwi for r in rasters], axis=0)
    count = np.sum(np.isfinite(stack), axis=0).astype("int16")

    with np.errstate(invalid="ignore"):
        median = np.nanmedian(stack, axis=0)
        deviation = np.abs(stack - median[None, :, :])
        spread = np.nanmedian(deviation, axis=0) * 1.4826  # MAD -> sigma

    thin = count < min_count
    median = np.where(thin, np.nan, median).astype("float32")
    spread = np.where(thin, np.nan, spread).astype("float32")

    tides = np.asarray(tide_values, dtype="float64")
    return AnnualComposite(
        year=int(year),
        mndwi=median,
        count=count,
        spread=spread,
        grid=grid,
        item_ids=[r.item_id for r in rasters],
        tide_mean=float(np.nanmean(tides)) if tides.size else float("nan"),
        tide_window=(float(tide_window[0]), float(tide_window[1])),
    )


# ---------------------------------------------------------------------------
# Regime de maré
# ---------------------------------------------------------------------------

#: Limites da classificação de Davies, em metros de faixa de maré.
LIMITE_MICRO_MESO = 2.0
LIMITE_MESO_MACRO = 4.0

#: Declividades típicas de face intertidal, para converter metros verticais
#: em metros horizontais quando a declividade local não é conhecida.
DECLIVIDADES_TIPICAS = {
    "praia refletiva": 0.10,
    "praia arenosa": 0.05,
    "praia dissipativa": 0.02,
    "planície de maré": 0.005,
}


def horizontal_excursion(range_m: float, slope: float) -> float:
    """Deslocamento horizontal da linha d'água para uma faixa de maré."""
    if slope <= 0:
        raise ValueError("a declividade deve ser positiva")
    return float(range_m) / float(slope)


def required_tide_accuracy(target_horizontal_m: float, slope: float) -> float:
    """Acurácia vertical de maré exigida para uma acurácia horizontal alvo.

    É o inverso da excursão, e é o número que deveria governar a escolha do
    modelo de maré em cada trecho: para 10 m de acurácia horizontal, uma
    praia do Rio (tan β 0,05) tolera 50 cm de erro de maré, enquanto uma
    planície do Marajó (tan β 0,002) exige 2 cm — que nenhum modelo global
    entrega.
    """
    if slope <= 0:
        raise ValueError("a declividade deve ser positiva")
    return float(target_horizontal_m) * float(slope)


@dataclass
class TidalRegime:
    """Regime de maré do sítio e a estratégia que ele pede."""

    range_m: float
    regime: str
    excursions: dict[str, float]
    recommended_central_fraction: float
    slope_correction_viable: bool
    tide_is_dominant: bool
    notes: list[str] = field(default_factory=list)

    def report(self) -> str:
        linhas = [
            f"faixa de maré {self.range_m:.2f} m — regime {self.regime}",
            "excursão horizontal da linha d'água:",
        ]
        for nome, valor in self.excursions.items():
            linhas.append(
                f"  {nome:18s} {valor:8.0f} m  ({valor / 30.0:5.1f} pixels)"
            )
        linhas.append(
            f"janela recomendada: {self.recommended_central_fraction:.2f} "
            "da faixa observada"
        )
        linhas.append(
            "correção por declividade: "
            + ("aplicável" if self.slope_correction_viable else "NÃO recomendada")
        )
        linhas.extend(f"  - {nota}" for nota in self.notes)
        return "\n".join(linhas)


def classify_regime(range_m: float) -> TidalRegime:
    """Classifica o regime e recomenda a estratégia de maré do pipeline.

    A classificação é a de Davies: micromaré abaixo de 2 m, mesomaré de 2 a
    4 m, macromaré acima de 4 m. O que muda com ela não é só um parâmetro,
    é a estratégia:

    - **micro**: a maré inteira desloca a linha cerca de um pixel numa praia
      arenosa. Vale manter todas as cenas e corrigir analiticamente; filtrar
      custa metade da amostra para ganhar menos de um pixel, e a amostra é
      o que combate o erro de limiar, que ali é a fonte dominante.
    - **meso**: maré e limiar têm peso comparável. Janela moderada mais
      correção.
    - **macro**: a maré domina tudo. A janela tem de ser estreita, e a
      correção por declividade perde sentido, porque o perfil deixa de ser
      linear ao longo de centenas ou milhares de metros de planície. Aqui
      modelo global extrapolado não basta e constantes locais deixam de ser
      refinamento para virar requisito.
    """
    faixa = float(range_m)
    if not np.isfinite(faixa) or faixa <= 0:
        raise ValueError(f"faixa de maré inválida: {range_m}")

    excursoes = {
        nome: horizontal_excursion(faixa, declive)
        for nome, declive in DECLIVIDADES_TIPICAS.items()
    }

    if faixa < LIMITE_MICRO_MESO:
        regime, fracao, correcao, dominante = "micro", 1.0, True, False
        notas = [
            "a maré é fonte de erro de terceiro escalão: limiar e "
            "espraiamento pesam mais",
            "modelo global extrapolado costuma bastar",
        ]
    elif faixa < LIMITE_MESO_MACRO:
        regime, fracao, correcao, dominante = "meso", 0.50, True, True
        notas = [
            "maré e erro de limiar têm peso comparável",
            "vale validar o modelo contra marégrafo da região",
        ]
    else:
        regime, fracao, correcao, dominante = "macro", 0.25, False, True
        notas = [
            "a maré domina o orçamento de erro",
            "perfil intertidal largo: a correção linear por declividade "
            "deixa de valer",
            "modelo global extrapolado NÃO basta; use constantes locais "
            "e valide contra marégrafo",
        ]
        if faixa > 6.0:
            notas.append(
                "faixa acima de 6 m: em planície de maré a linha d'água "
                "varre quilômetros, e 'linha de costa' passa a exigir "
                "definição explícita de datum"
            )

    return TidalRegime(
        range_m=faixa,
        regime=regime,
        excursions=excursoes,
        recommended_central_fraction=fracao,
        slope_correction_viable=correcao,
        tide_is_dominant=dominante,
        notes=notas,
    )
