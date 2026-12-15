"""Predição de maré no instante da aquisição das imagens.

Três motores, com a mesma interface :class:`TideEngine`:

``PyTMDEngine``
    Modelos globais (FES2022, EOT20, GOT) via ``pyTMD``. É o caminho
    automatizável para toda a costa: nenhuma tabela, nenhum download manual
    por sítio. Exige baixar os arquivos do modelo uma única vez.

``HarmonicEngine``
    Síntese harmônica a partir de constantes locais (catálogo FEMAR, tábuas
    do CHM/DHN, RMPG/IBGE). Preferível em ambientes semifechados, onde os
    modelos globais degradam.

``TableEngine``
    Interpolação de uma série observada/prevista em planilha. Equivale ao
    comportamento do código original e serve de referência para validar os
    outros dois.

DATUM — ponto crítico
---------------------
As tábuas brasileiras dão altura sobre o **Nível de Redução** (NR). Os
modelos globais dão altura sobre o **nível médio do mar** (NMM). A diferença
é o Z0 da estação (altura do NMM sobre o NR). Trocar a fonte sem converter o
limiar desloca sistematicamente todas as linhas de costa. Use
:func:`nr_to_msl` / :func:`msl_to_nr`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Mapping, Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Argumentos astronômicos (formulação de Doodson/Schureman)
# ---------------------------------------------------------------------------

#: Números de Doodson (tau, s, h, p, N', p1) e deslocamento de fase, em graus.
#: tau = tempo lunar médio = 15*t + h - s.
DOODSON: dict[str, tuple[tuple[int, int, int, int, int, int], float]] = {
    # semidiurnas
    "M2": ((2, 0, 0, 0, 0, 0), 0.0),
    "S2": ((2, 2, -2, 0, 0, 0), 0.0),
    "N2": ((2, -1, 0, 1, 0, 0), 0.0),
    "K2": ((2, 2, 0, 0, 0, 0), 0.0),
    "L2": ((2, 1, 0, -1, 0, 0), 180.0),
    "T2": ((2, 2, -3, 0, 0, 1), 0.0),
    "2N2": ((2, -2, 0, 2, 0, 0), 0.0),
    "MU2": ((2, -2, 2, 0, 0, 0), 0.0),
    "NU2": ((2, -1, 2, -1, 0, 0), 0.0),
    # diurnas
    "K1": ((1, 1, 0, 0, 0, 0), -90.0),
    "O1": ((1, -1, 0, 0, 0, 0), 90.0),
    "P1": ((1, 1, -2, 0, 0, 0), 90.0),
    "Q1": ((1, -2, 0, 1, 0, 0), 90.0),
    "J1": ((1, 2, 0, -1, 0, 0), -90.0),
    "M1": ((1, 0, 0, 0, 0, 0), -90.0),
    # longo período
    "MF": ((0, 2, 0, 0, 0, 0), 0.0),
    "MM": ((0, 1, 0, -1, 0, 0), 0.0),
    "MSF": ((0, 2, -2, 0, 0, 0), 0.0),
    "SA": ((0, 0, 1, 0, 0, 0), 0.0),
    "SSA": ((0, 0, 2, 0, 0, 0), 0.0),
    # rasas (importantes em estuários e baías)
    "M4": ((4, 0, 0, 0, 0, 0), 0.0),
    "MS4": ((4, 2, -2, 0, 0, 0), 0.0),
    "MN4": ((4, -1, 0, 1, 0, 0), 0.0),
    "S4": ((4, 4, -4, 0, 0, 0), 0.0),
    "M6": ((6, 0, 0, 0, 0, 0), 0.0),
    "2MS6": ((6, 2, -2, 0, 0, 0), 0.0),
}

#: Época das séries de Schureman. A referência clássica é "1900 January 0,
#: 12 hours", expressa no dia ASTRONÔMICO (que começava ao meio-dia), o que
#: corresponde a 1900-01-01 00:00 UT no calendário civil. Tomar 1899-12-31
#: 12:00 adianta todas as variáveis em 12 h de movimento, o que desloca `s`
#: em +6,6° e inverte as componentes diurnas. Validado contra os valores de
#: J2000.0 em tests/test_tides.py.
_T0 = datetime(1900, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def _to_datetime64(times) -> np.ndarray:
    arr = np.asarray(times)
    if arr.dtype.kind == "M":
        return arr.astype("datetime64[s]")
    if arr.ndim == 0:
        arr = arr.reshape(1)
    out = []
    for value in arr.ravel():
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            out.append(np.datetime64(
                value.astimezone(timezone.utc).replace(tzinfo=None), "s"
            ))
        else:
            out.append(np.datetime64(value, "s"))
    return np.array(out, dtype="datetime64[s]")


def astronomical_variables(times) -> dict[str, np.ndarray]:
    """s, h, p, N', p1 e tau (graus) para cada instante.

    ``T`` é contado em séculos julianos a partir de 1899-12-31 12:00 UT,
    convenção de Schureman.
    """
    stamps = _to_datetime64(times)
    seconds = (stamps - np.datetime64(_T0.replace(tzinfo=None), "s")).astype(
        "float64"
    )
    days = seconds / 86400.0
    T = days / 36525.0

    s = 277.0248 + 481267.8906 * T + 0.0011 * T**2
    h = 280.1895 + 36000.7689 * T + 0.000303 * T**2
    p = 334.3853 + 4069.0340 * T - 0.0103 * T**2
    # N' = -N, de modo que os coeficientes de Doodson fiquem positivos.
    N = 259.1568 - 1934.1420 * T + 0.0021 * T**2
    p1 = 281.2209 + 1.7192 * T + 0.00045 * T**2

    # Ângulo horário do sol médio: horas desde a MEIA-NOITE UT do próprio dia,
    # calculado do timestamp e não a partir da época (que tem offset de 12 h).
    seconds_of_day = np.mod(
        stamps.astype("datetime64[s]").astype("float64"), 86400.0
    )
    hours = seconds_of_day / 3600.0
    tau = 15.0 * hours + h - s

    return {
        "tau": tau % 360.0,
        "s": s % 360.0,
        "h": h % 360.0,
        "p": p % 360.0,
        "N": (-N) % 360.0,
        "p1": p1 % 360.0,
    }


def equilibrium_argument(name: str, times) -> np.ndarray:
    """Argumento de equilíbrio V (graus) de uma componente."""
    try:
        coeffs, offset = DOODSON[name.upper()]
    except KeyError as exc:
        raise KeyError(
            f"componente {name!r} não tabelada; disponíveis: {sorted(DOODSON)}"
        ) from exc
    var = astronomical_variables(times)
    order = ("tau", "s", "h", "p", "N", "p1")
    total = np.zeros_like(var["tau"])
    for coeff, key in zip(coeffs, order):
        if coeff:
            total = total + coeff * var[key]
    return (total + offset) % 360.0


def constituent_speed(name: str) -> float:
    """Velocidade angular (graus por hora solar média) da componente."""
    coeffs, _ = DOODSON[name.upper()]
    ds = 481267.8906 / (36525.0 * 24.0)
    dh = 36000.7689 / (36525.0 * 24.0)
    dp = 4069.0340 / (36525.0 * 24.0)
    dN = -(-1934.1420) / (36525.0 * 24.0)
    dp1 = 1.7192 / (36525.0 * 24.0)
    dtau = 15.0 - ds + dh
    rates = (dtau, ds, dh, dp, dN, dp1)
    return float(sum(c * r for c, r in zip(coeffs, rates)))


def nodal_corrections(names: Sequence[str], times):
    """Fatores nodais ``f`` e correções ``u`` (graus).

    Delega ao ``pyTMD`` quando disponível. Sem ele devolve ``f=1``, ``u=0``,
    o que introduz erro de amplitude de até cerca de 4% em M2 ao longo do
    ciclo nodal de 18,6 anos — para uma amplitude de M2 de 0,40 m isso são
    ~1,6 cm, bem abaixo do erro do próprio modelo de maré.
    """
    stamps = _to_datetime64(times)
    n = stamps.size
    try:
        import pyTMD.arguments  # noqa: PLC0415

        mjd = (
            stamps - np.datetime64("1858-11-17T00:00:00", "s")
        ).astype("float64") / 86400.0
        pu, pf, _ = pyTMD.arguments.arguments(
            mjd, list(names), corrections="FES"
        )
        return np.asarray(pf), np.degrees(np.asarray(pu))
    except Exception as exc:  # noqa: BLE001 - pyTMD opcional / API variável
        logger.debug("correções nodais indisponíveis (%s); usando f=1, u=0", exc)
        return np.ones((n, len(names))), np.zeros((n, len(names)))


# ---------------------------------------------------------------------------
# Datum
# ---------------------------------------------------------------------------


def nr_to_msl(z_nr: float | np.ndarray, z0: float):
    """Converte altura sobre o Nível de Redução para altura sobre o NMM."""
    return np.asarray(z_nr, dtype="float64") - z0


def msl_to_nr(z_msl: float | np.ndarray, z0: float):
    """Converte altura sobre o NMM para altura sobre o Nível de Redução."""
    return np.asarray(z_msl, dtype="float64") + z0


# ---------------------------------------------------------------------------
# Estações
# ---------------------------------------------------------------------------


@dataclass
class TideStation:
    """Estação maregráfica com constantes harmônicas locais.

    ``constituents`` mapeia o nome da componente para ``(amplitude_m,
    fase_graus)``. A fase deve ser o atraso em relação a Greenwich (kappa).
    ``z0`` é a altura do nível médio sobre o NR, em metros.
    """

    name: str
    longitude: float
    latitude: float
    z0: float = 0.0
    constituents: dict[str, tuple[float, float]] = field(default_factory=dict)
    source: str = ""

    @classmethod
    def from_dict(cls, data: Mapping) -> "TideStation":
        return cls(
            name=data["name"],
            longitude=float(data["longitude"]),
            latitude=float(data["latitude"]),
            z0=float(data.get("z0", 0.0)),
            constituents={
                key.upper(): (float(val[0]), float(val[1]))
                for key, val in data.get("constituents", {}).items()
            },
            source=data.get("source", ""),
        )


# ---------------------------------------------------------------------------
# Motores
# ---------------------------------------------------------------------------


class TideEngine(Protocol):
    """Interface comum: altura em metros sobre o NMM."""

    def predict(
        self, times, longitude: float, latitude: float
    ) -> np.ndarray: ...


class HarmonicEngine:
    """Síntese harmônica a partir de constantes locais."""

    def __init__(self, station: TideStation, apply_nodal: bool = True):
        if not station.constituents:
            raise ValueError(
                f"estação {station.name!r} não possui constantes harmônicas"
            )
        self.station = station
        self.apply_nodal = apply_nodal

    @property
    def name(self) -> str:
        return f"harmonic:{self.station.name}"

    def predict(self, times, longitude=None, latitude=None) -> np.ndarray:
        del longitude, latitude  # a estação já fixa a posição
        names = list(self.station.constituents)
        stamps = _to_datetime64(times)
        f, u = (
            nodal_corrections(names, stamps)
            if self.apply_nodal
            else (np.ones((stamps.size, len(names))), np.zeros((stamps.size, len(names))))
        )
        total = np.zeros(stamps.size, dtype="float64")
        for idx, name in enumerate(names):
            amp, phase = self.station.constituents[name]
            V = equilibrium_argument(name, stamps)
            arg = np.radians(V + u[:, idx] - phase)
            total += f[:, idx] * amp * np.cos(arg)
        return total


class PyTMDEngine:
    """Modelo global de maré via ``pyTMD`` (FES2022, EOT20, GOT...)."""

    def __init__(
        self,
        model: str = "FES2022",
        directory: str | None = None,
        crop: bool = True,
        buffer: float = 1.0,
        extrapolate: bool = True,
        cutoff: float = 25.0,
    ):
        """``buffer`` em graus, usado para recortar a grade do modelo.

        O recorte acelera muito a previsão (o EOT20 global tem 17 arquivos
        de 126 MB), mas exige uma caixa VÁLIDA. Como aqui todos os pontos
        têm a mesma coordenada — é um sítio só, avaliado em vários
        instantes —, deixar o pyTMD derivar a caixa dos pontos produz uma
        caixa de largura zero, e o recorte devolve uma grade vazia::

            IndexError: index 1 is out of bounds for axis 0 with size 0

        Por isso a caixa é sempre construída explicitamente, com folga de
        ``buffer`` graus em torno do ponto. Um grau são cerca de 111 km, o
        que dá 16 células de folga numa grade de 0,125° como a do EOT20.

        ``extrapolate`` e ``cutoff`` (em km) tratam o problema oposto, e
        mais importante para este projeto: os modelos globais têm máscara
        de terra grosseira. O EOT20 tem células de 0,125°, cerca de 14 km,
        e uma baía como a de Guanabara ocupa poucas células — o ponto de
        interesse quase sempre cai numa célula marcada como TERRA. Com o
        padrão do pyTMD (``extrapolate=False``) isso devolve NaN para todas
        as cenas, e o pipeline não tem maré nenhuma com que trabalhar.

        Com extrapolação, a maré vem da célula oceânica válida mais próxima
        dentro de ``cutoff`` km. É prática corrente em sensoriamento remoto
        costeiro, mas tem consequência: **em baía ou estuário, a maré
        passa a ser a da costa aberta ali perto**, sem a amplificação, o
        atraso de fase e a assimetria que a geometria interna impõe. É
        aceitável em costa aberta e nas proximidades da entrada da baía;
        para o interior de ambientes semifechados, prefira
        :class:`HarmonicEngine` com constantes locais.
        """
        self.model = model
        self.directory = directory
        self.crop = crop
        self.buffer = float(buffer)
        self.extrapolate = bool(extrapolate)
        self.cutoff = float(cutoff)

    @property
    def name(self) -> str:
        return f"pytmd:{self.model}"

    def predict(self, times, longitude: float, latitude: float) -> np.ndarray:
        stamps = _to_datetime64(times)
        n = stamps.size
        return self._predict_points(
            stamps,
            np.full(n, float(longitude)),
            np.full(n, float(latitude)),
            centre=(float(longitude), float(latitude)),
        )

    def _predict_points(
        self,
        stamps,
        lon,
        lat,
        centre: tuple[float, float] | None = None,
        extrapolate: bool | None = None,
    ) -> np.ndarray:
        """Previsão em pontos arbitrários, um instante por ponto."""
        import inspect

        try:
            import pyTMD.compute  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "instale pyTMD (pip install pyTMD) e baixe os arquivos do "
                f"modelo {self.model}; veja o README"
            ) from exc

        stamps = _to_datetime64(stamps)
        lon = np.asarray(lon, dtype="float64")
        lat = np.asarray(lat, dtype="float64")
        if centre is None:
            centre = (float(np.mean(lon)), float(np.mean(lat)))
        if extrapolate is None:
            extrapolate = self.extrapolate

        params = inspect.signature(pyTMD.compute.tide_elevations).parameters
        if "directory" in params:
            # pyTMD >= 2.2: argumentos em minúsculas, sem EPSG nem TIME.
            # standard='datetime' aceita datetime64 em UTC direto, o que
            # dispensa aritmética de época.
            kwargs = {
                "directory": self.directory,
                "model": self.model,
                "crs": 4326,
                "type": "trajectory",
                "standard": "datetime",
                "method": "linear",
                "crop": self.crop,
                "extrapolate": bool(extrapolate),
                "cutoff": self.cutoff,
            }
            if self.crop:
                kwargs["bounds"] = self.crop_bounds(*centre)
            delta_time = stamps.astype("datetime64[s]")
        else:  # pragma: no cover - pyTMD antigo
            kwargs = {
                "DIRECTORY": self.directory,
                "MODEL": self.model,
                "EPSG": 4326,
                "TYPE": "drift",
                "TIME": "datetime",
                "METHOD": "linear",
                "CROP": self.crop,
            }
            delta_time = stamps.astype("datetime64[s]")

        heights = pyTMD.compute.tide_elevations(lon, lat, delta_time, **kwargs)
        values = np.asarray(getattr(heights, "values", heights), dtype="float64")
        return np.ma.filled(values, np.nan).squeeze()

    def probe_mask(
        self,
        longitude: float,
        latitude: float,
        when=None,
        radius_km: float = 30.0,
        step_km: float = 2.0,
    ) -> dict:
        """Mede se o sítio cai em terra no modelo, e a que distância há água.

        Por que isto importa num produto nacional: o modelo global tem
        máscara grosseira (~14 km no EOT20), então baía, estuário e canal
        aparecem como terra. Com extrapolação ligada o pipeline continua
        funcionando — mas passa a usar a maré da água aberta mais próxima,
        SEM a amplificação e o atraso de fase que a geometria interna
        impõe. Em micromaré isso custa metros; num estuário em funil como o
        de São Marcos, custa centenas.

        A distância até a água válida é o sintoma mensurável disso. Poucos
        quilômetros: provavelmente inócuo. Dezenas de quilômetros: o modelo
        não resolve este corpo d'água e o resultado precisa de constantes
        locais ou de ressalva explícita.

        Devolve ``on_land``, ``distance_km`` (``nan`` se não achou água no
        raio), ``n_valid``, ``n_probed`` e ``radius_km``.
        """
        import datetime as _dt

        if when is None:
            when = _dt.datetime(2020, 1, 1, 12, 0, tzinfo=timezone.utc)

        passo_graus_lat = step_km / 111.32
        cos_lat = max(0.05, float(np.cos(np.radians(latitude))))
        passo_graus_lon = step_km / (111.32 * cos_lat)
        n = int(radius_km / step_km)

        deslocamentos = np.arange(-n, n + 1)
        malha_lon, malha_lat = np.meshgrid(
            longitude + deslocamentos * passo_graus_lon,
            latitude + deslocamentos * passo_graus_lat,
        )
        lons = np.concatenate([[longitude], malha_lon.ravel()])
        lats = np.concatenate([[latitude], malha_lat.ravel()])
        quando = _to_datetime64([when] * lons.size)

        alturas = self._predict_points(
            quando, lons, lats, centre=(longitude, latitude), extrapolate=False
        )
        validos = np.isfinite(alturas)

        no_seco = not bool(validos[0])
        distancia = float("nan")
        if validos[1:].any():
            dx = (lons[1:] - longitude) * 111.32 * cos_lat
            dy = (lats[1:] - latitude) * 111.32
            distancias = np.hypot(dx, dy)[validos[1:]]
            distancia = 0.0 if not no_seco else float(distancias.min())

        return {
            "on_land": no_seco,
            "distance_km": distancia,
            "n_valid": int(validos.sum()),
            "n_probed": int(validos.size),
            "radius_km": float(radius_km),
        }

    def crop_bounds(self, longitude: float, latitude: float) -> list[float]:
        """Caixa ``[xmin, xmax, ymin, ymax]`` em torno do sítio, com folga.

        A latitude é limitada a [-90, 90]. A longitude NÃO trata a passagem
        pelo antimeridiano: para um sítio a menos de ``buffer`` graus de
        ±180° use ``crop=False``. Não é caso da costa brasileira.
        """
        lon, lat, folga = float(longitude), float(latitude), self.buffer
        return [
            lon - folga,
            lon + folga,
            max(-90.0, lat - folga),
            min(90.0, lat + folga),
        ]

    @staticmethod
    def expected_path(model: str, directory) -> str:
        """Caminho do primeiro arquivo que o pyTMD INSTALADO espera.

        A estrutura de pastas muda entre versões do pyTMD, e a documentação
        de terceiros frequentemente mostra o layout de outra versão. Esta
        função pergunta à biblioteca instalada em vez de confiar em
        documentação.

        Sobre a extensão: o pyTMD 3.1 aceita tanto `.nc` quanto `.nc.gz` e
        detecta qual está presente. Quando a pasta está VAZIA, a mensagem de
        erro nomeia a variante `.nc.gz` apenas porque é a última que ele
        tenta — o que é fácil de ler como exigência, e não é. O que importa
        é a pasta: `EOT20/ocean_tides`, `fes2022b/ocean_tide_20241025`.
        """
        import pathlib

        import pyTMD

        try:
            m = pyTMD.io.model(directory=pathlib.Path(directory)).from_database(
                model
            )
        except FileNotFoundError as exc:
            return str(exc)
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"
        return f"OK: {getattr(m, 'model_directory', directory)}"


class TableEngine:
    """Interpolação de uma série tabulada (comportamento do código antigo).

    ``times`` e ``values`` devem estar no mesmo datum que se deseja na saída.
    Se a planilha estiver em metros sobre o NR, passe ``z0`` para converter
    para NMM.
    """

    def __init__(self, times, values, z0: float = 0.0, max_gap_hours: float = 3.0):
        order = np.argsort(_to_datetime64(times))
        self._t = _to_datetime64(times)[order].astype("float64")
        self._v = np.asarray(values, dtype="float64")[order]
        self.z0 = z0
        self.max_gap = max_gap_hours * 3600.0

    @property
    def name(self) -> str:
        return "table"

    def predict(self, times, longitude=None, latitude=None) -> np.ndarray:
        del longitude, latitude
        query = _to_datetime64(times).astype("float64")
        out = np.interp(query, self._t, self._v, left=np.nan, right=np.nan)
        nearest = np.abs(
            self._t[np.clip(np.searchsorted(self._t, query), 0, self._t.size - 1)]
            - query
        )
        out = np.where(nearest > self.max_gap, np.nan, out)
        return out - self.z0


# ---------------------------------------------------------------------------
# Atribuição de maré às cenas
# ---------------------------------------------------------------------------


def tag_scenes(scenes, engine: TideEngine, longitude: float, latitude: float):
    """Devolve um DataFrame com uma linha por cena e a maré do instante.

    É o equivalente direto do ``merge_asof`` com a planilha do código
    original, sem planilha: a maré é avaliada exatamente no instante de
    aquisição de cada cena.
    """
    import pandas as pd

    if not scenes:
        return pd.DataFrame(
            columns=[
                "item_id",
                "datetime",
                "platform",
                "cloud_cover",
                "wrs_path",
                "wrs_row",
                "time_source",
                "tide_msl",
            ]
        )

    times = [scene.datetime for scene in scenes]
    heights = np.asarray(engine.predict(times, longitude, latitude), dtype="float64")

    validos = int(np.isfinite(heights).sum())
    if validos == 0:
        raise ValueError(
            f"o modelo de maré não devolveu nenhum valor válido em "
            f"({longitude:.4f}, {latitude:.4f}). A causa usual é o ponto "
            "cair numa célula de TERRA na máscara do modelo global — as "
            "células têm ~14 km no EOT20, então baías e estuários somem. "
            "Soluções: aumentar o 'cutoff' do PyTMDEngine, deslocar a ROI "
            "para que o centro caia em água aberta, ou usar constantes "
            "harmônicas locais (tide_station na configuração), que é o "
            "indicado para o interior de ambientes semifechados."
        )
    if validos < heights.size:
        logger.warning(
            "%d de %d cenas sem maré válida; serão descartadas",
            heights.size - validos,
            heights.size,
        )
    frame = pd.DataFrame(
        {
            "item_id": [s.item_id for s in scenes],
            "datetime": pd.to_datetime(times, utc=True),
            "platform": [s.platform for s in scenes],
            "cloud_cover": [s.cloud_cover for s in scenes],
            "wrs_path": [s.wrs_path for s in scenes],
            "wrs_row": [s.wrs_row for s in scenes],
            "time_source": [s.time_source for s in scenes],
            "tide_msl": heights,
        }
    )
    frame["year"] = frame["datetime"].dt.year
    return frame


# ---------------------------------------------------------------------------
# Incerteza: discordância entre modelos
# ---------------------------------------------------------------------------


@dataclass
class ModelComparison:
    """Discordância entre modelos de maré em um sítio.

    A ideia central para um produto de escala nacional: onde dois modelos
    globais independentes concordam, a maré é confiável; onde divergem, há
    problema — e a divergência é uma estimativa de incerteza que não exige
    marégrafo e escala para a costa inteira.

    Não é prova de acurácia. Dois modelos podem errar juntos, e erram, em
    estuário raso mal amostrado por altimetria. Mas discordância grande é
    sinal confiável de que ALGO está errado ali.
    """

    longitude: float
    latitude: float
    models: list[str]
    #: altura prevista por modelo, mesma grade de tempos
    predictions: dict[str, np.ndarray]
    #: diferença RMS entre cada par de modelos
    pairwise_rms: dict[tuple[str, str], float]
    #: faixa (max - min) prevista por cada modelo
    ranges: dict[str, float]
    #: maior diferença RMS entre pares — o número que resume a incerteza
    max_rms: float
    #: maior diferença instantânea entre quaisquer dois modelos
    max_abs: float
    n_times: int

    def report(self) -> str:
        partes = [f"{len(self.models)} modelos em "
                  f"({self.longitude:.3f}, {self.latitude:.3f})"]
        for nome in self.models:
            partes.append(f"{nome}: faixa {self.ranges[nome]:.2f} m")
        partes.append(f"discordância RMS máxima {self.max_rms:.3f} m")
        partes.append(f"diferença instantânea máxima {self.max_abs:.3f} m")
        return " | ".join(partes)

    def horizontal_uncertainty(self, slope: float) -> float:
        """Converte a discordância em metros horizontais de linha de costa.

        É assim que a incerteza de maré deve ser comunicada: o mesmo erro
        de 10 cm custa 2 m numa praia íngreme do Rio e 100 m numa planície
        do Marajó.
        """
        if slope <= 0:
            raise ValueError("a declividade deve ser positiva")
        return self.max_rms / float(slope)


def compare_models(
    engines: Mapping[str, "TideEngine"],
    times,
    longitude: float,
    latitude: float,
) -> ModelComparison:
    """Avalia vários motores de maré nos mesmos instantes e sítio.

    ``engines`` mapeia um rótulo para um :class:`TideEngine` — podem ser
    dois modelos globais, ou um global contra constantes harmônicas locais,
    que é a comparação mais informativa onde há estação maregráfica.

    Instantes em que algum modelo devolve NaN são descartados da
    comparação, para que as estatísticas sejam sobre o mesmo conjunto.
    """
    if len(engines) < 2:
        raise ValueError("são necessários ao menos dois modelos para comparar")

    stamps = _to_datetime64(times)
    brutos = {
        nome: np.asarray(
            motor.predict(stamps, longitude, latitude), dtype="float64"
        )
        for nome, motor in engines.items()
    }

    comum = np.ones(stamps.size, dtype=bool)
    for valores in brutos.values():
        comum &= np.isfinite(valores)
    if not comum.any():
        raise ValueError(
            "nenhum instante tem previsão válida em todos os modelos; "
            "verifique se o sítio está dentro do domínio de cada um"
        )

    previsoes = {nome: v[comum] for nome, v in brutos.items()}
    nomes = list(previsoes)

    pares: dict[tuple[str, str], float] = {}
    maior_abs = 0.0
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            diferenca = previsoes[a] - previsoes[b]
            pares[(a, b)] = float(np.sqrt(np.mean(diferenca**2)))
            maior_abs = max(maior_abs, float(np.max(np.abs(diferenca))))

    return ModelComparison(
        longitude=float(longitude),
        latitude=float(latitude),
        models=nomes,
        predictions=previsoes,
        pairwise_rms=pares,
        ranges={n: float(np.ptp(v)) for n, v in previsoes.items()},
        max_rms=float(max(pares.values())),
        max_abs=maior_abs,
        n_times=int(comum.sum()),
    )
