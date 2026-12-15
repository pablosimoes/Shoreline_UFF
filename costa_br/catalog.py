"""Descoberta de cenas Landsat em catálogos STAC abertos.

Dois backends:

``inpe``
    ``https://data.inpe.br/bdc/stac/v1/``, coleção ``landsat-2``. Arquivo
    brasileiro do Landsat Collection 2 Level-2 (L4/L5 TM, L7 ETM+, L8/L9
    OLI-TIRS), cenas individuais WRS-2, COGs públicos sem token.

    ATENÇÃO: os itens desta coleção expõem ``datetime`` como meia-noite
    (``2020-12-27T00:00:00Z``) e não publicam ``platform`` nem
    ``landsat:wrs_path``/``landsat:wrs_row``. Como a maré é calculada no
    instante da aquisição, usar a meia-noite produz erro de até meio ciclo
    de maré. Este módulo resolve o instante real a partir do asset
    ``mtl.json`` (``SCENE_CENTER_TIME``) e deriva plataforma/path/row do
    identificador do produto.

``mpc``
    Microsoft Planetary Computer, coleção ``landsat-c2-l2``. Publica o
    ``datetime`` completo (``2020-03-30T12:51:42Z``) e a extensão
    ``landsat``. Exige assinatura dos assets (pacote ``planetary-computer``).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)

INPE_STAC = "https://data.inpe.br/bdc/stac/v1/"
MPC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"

#: Nomes STAC "common name" usados por ambos os catálogos. Com eles não é
#: preciso despachar por sensor (SR_B2 vs SR_B3 etc.) como no código GEE.
BANDS = {
    "blue": "blue",
    "green": "green",
    "red": "red",
    "nir": "nir08",
    "swir1": "swir16",
    "swir2": "swir22",
    "qa_pixel": "qa_pixel",
    "qa_radsat": "qa_radsat",
}

#: Hora solar local média no nó descendente, por plataforma (horas).
#: Usada apenas como ultimo recurso, quando o MTL não pode ser lido.
_DESCENDING_NODE_LST = {
    "landsat-4": 9.75,
    "landsat-5": 9.75,
    "landsat-7": 10.0,
    "landsat-8": 10.0,
    "landsat-9": 10.0,
}

_SENSOR_TO_PLATFORM = {
    "LT04": "landsat-4",
    "LT05": "landsat-5",
    "LE07": "landsat-7",
    "LC08": "landsat-8",
    "LC09": "landsat-9",
}

_PRODUCT_ID_RE = re.compile(
    r"^(?P<sensor>L[TEC]\d{2})_(?P<proc>L\w{3})_"
    r"(?P<path>\d{3})(?P<row>\d{3})_(?P<acq>\d{8})"
)


@dataclass
class Scene:
    """Uma cena Landsat pronta para leitura."""

    item_id: str
    datetime: datetime
    platform: str
    wrs_path: int
    wrs_row: int
    cloud_cover: float
    assets: dict[str, str]
    bbox: tuple[float, float, float, float]
    backend: str
    #: ``stac`` (hora publicada pelo catálogo), ``mtl`` (lida do
    #: ``SCENE_CENTER_TIME``) ou ``estimated`` (nó descendente).
    time_source: str = "stac"
    extra: dict = field(default_factory=dict)

    @property
    def year(self) -> int:
        return self.datetime.year

    @property
    def is_tm_era(self) -> bool:
        return self.platform in ("landsat-4", "landsat-5")

    def asset(self, band: str) -> str:
        """Href do asset pelo apelido interno (ver :data:`BANDS`)."""
        key = BANDS.get(band, band)
        try:
            return self.assets[key]
        except KeyError as exc:  # pragma: no cover - depende do catálogo
            raise KeyError(
                f"cena {self.item_id} não possui o asset {key!r}; "
                f"disponíveis: {sorted(self.assets)}"
            ) from exc

    def __repr__(self) -> str:  # pragma: no cover - conveniência
        return (
            f"Scene({self.item_id}, {self.datetime:%Y-%m-%d %H:%M}Z, "
            f"{self.platform}, nuvem={self.cloud_cover:.0f}%, "
            f"hora={self.time_source})"
        )


def parse_product_id(item_id: str) -> dict:
    """Extrai sensor, plataforma, path, row e data do Landsat Product ID.

    >>> info = parse_product_id("LT05_L2SP_217076_19951223_20200911_02_T1")
    >>> info["platform"], info["wrs_path"], info["wrs_row"]
    ('landsat-5', 217, 76)
    """
    match = _PRODUCT_ID_RE.match(item_id)
    if match is None:
        raise ValueError(f"identificador Landsat não reconhecido: {item_id!r}")
    sensor = match.group("sensor")
    platform = _SENSOR_TO_PLATFORM.get(sensor)
    if platform is None:
        raise ValueError(f"sensor desconhecido {sensor!r} em {item_id!r}")
    return {
        "sensor": sensor,
        "platform": platform,
        "wrs_path": int(match.group("path")),
        "wrs_row": int(match.group("row")),
        "acquired": datetime.strptime(match.group("acq"), "%Y%m%d").replace(
            tzinfo=timezone.utc
        ),
    }


def estimate_overpass_utc(
    date: datetime, longitude: float, platform: str
) -> datetime:
    """Estima o instante UTC da passagem a partir do nó descendente.

    O Landsat cruza o equador sempre no mesmo horário solar local, então a
    hora UTC da passagem depende essencialmente da longitude. A estimativa
    erra tipicamente poucos minutos, o que para maré semidiurna equivale a
    1-2 cm. Só é usada quando o ``SCENE_CENTER_TIME`` não pode ser lido.
    """
    lst = _DESCENDING_NODE_LST.get(platform, 10.0)
    utc_hours = lst - longitude / 15.0
    base = date.astimezone(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return base + timedelta(hours=utc_hours)


def _is_midnight(value: datetime) -> bool:
    return (
        value.hour == 0
        and value.minute == 0
        and value.second == 0
        and value.microsecond == 0
    )


class MtlTimeCache:
    """Cache em disco dos ``SCENE_CENTER_TIME`` já consultados."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self._data: dict[str, str] = {}
        if self.path and self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError):
                logger.warning("cache de horários ilegível: %s", self.path)

    def get(self, item_id: str) -> datetime | None:
        raw = self._data.get(item_id)
        if raw is None:
            return None
        return datetime.fromisoformat(raw)

    def set(self, item_id: str, value: datetime) -> None:
        self._data[item_id] = value.isoformat()

    def flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=0, sort_keys=True))


def scene_center_time_from_mtl(mtl: dict) -> datetime:
    """Lê ``DATE_ACQUIRED`` + ``SCENE_CENTER_TIME`` de um MTL em JSON."""
    root = mtl.get("LANDSAT_METADATA_FILE", mtl)
    attrs = root["IMAGE_ATTRIBUTES"]
    date_part = attrs["DATE_ACQUIRED"]
    time_part = attrs["SCENE_CENTER_TIME"].strip().rstrip("Zz")
    # SCENE_CENTER_TIME traz 7 dígitos de fração; datetime aceita 6.
    if "." in time_part:
        head, frac = time_part.split(".", 1)
        time_part = f"{head}.{frac[:6]}"
    stamp = datetime.fromisoformat(f"{date_part}T{time_part}")
    return stamp.replace(tzinfo=timezone.utc)


def _fetch_json(url: str, timeout: float = 30.0) -> dict:
    import urllib.request

    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


class StacCatalog:
    """Base dos backends de catálogo."""

    name = "base"
    url = ""
    collection = ""

    def __init__(
        self,
        url: str | None = None,
        collection: str | None = None,
        time_cache: MtlTimeCache | None = None,
    ):
        self.url = url or self.url
        self.collection = collection or self.collection
        self.time_cache = time_cache or MtlTimeCache()
        self._client = None

    # -- conexão ---------------------------------------------------------
    @property
    def client(self):
        if self._client is None:
            from pystac_client import Client

            self._client = Client.open(self.url)
        return self._client

    # -- busca -----------------------------------------------------------
    def search(
        self,
        bbox: Sequence[float],
        start: str | datetime,
        end: str | datetime,
        max_cloud: float = 100.0,
        paths_rows: Iterable[tuple[int, int]] | None = None,
        platforms: Iterable[str] | None = None,
        limit: int = 500,
    ) -> list[Scene]:
        """Busca cenas que intersectam ``bbox`` no intervalo informado.

        ``max_cloud`` filtra por ``eo:cloud_cover`` da cena inteira. O filtro
        de nuvem sobre a ROI (como no código original) é feito depois, com os
        pixels já carregados, porque o metadado é por cena.
        """
        search = self.client.search(
            collections=[self.collection],
            bbox=list(bbox),
            datetime=self._datetime_arg(start, end),
            limit=limit,
        )
        scenes: list[Scene] = []
        wanted_pr = set(paths_rows) if paths_rows else None
        wanted_pl = set(platforms) if platforms else None

        for item in search.items():
            try:
                scene = self._to_scene(item, bbox=bbox)
            except ValueError as exc:
                logger.debug("item ignorado (%s): %s", item.id, exc)
                continue
            if scene.cloud_cover > max_cloud:
                continue
            if wanted_pr and (scene.wrs_path, scene.wrs_row) not in wanted_pr:
                continue
            if wanted_pl and scene.platform not in wanted_pl:
                continue
            scenes.append(scene)

        scenes.sort(key=lambda s: s.datetime)
        self.time_cache.flush()
        return scenes

    @staticmethod
    def _datetime_arg(start, end) -> str:
        def fmt(value):
            if isinstance(value, datetime):
                return value.strftime("%Y-%m-%dT%H:%M:%SZ")
            return str(value)

        return f"{fmt(start)}/{fmt(end)}"

    # -- conversão -------------------------------------------------------
    def _to_scene(self, item, bbox) -> Scene:
        raise NotImplementedError

    def _resolve_time(self, item, info, bbox) -> tuple[datetime, str]:
        """Garante um instante de aquisição utilizável para maré."""
        stac_dt = item.datetime
        if stac_dt is not None and not _is_midnight(stac_dt):
            return stac_dt.astimezone(timezone.utc), "stac"

        cached = self.time_cache.get(item.id)
        if cached is not None:
            return cached, "mtl"

        mtl_href = None
        for key in ("mtl.json", "MTL.json", "mtl_json"):
            asset = item.assets.get(key)
            if asset is not None:
                mtl_href = asset.href
                break
        if mtl_href:
            try:
                stamp = scene_center_time_from_mtl(_fetch_json(mtl_href))
            except Exception as exc:  # noqa: BLE001 - rede/metadado variável
                logger.warning(
                    "falha ao ler %s para %s (%s); usando estimativa de órbita",
                    mtl_href,
                    item.id,
                    exc,
                )
            else:
                self.time_cache.set(item.id, stamp)
                return stamp, "mtl"

        lon = (bbox[0] + bbox[2]) / 2.0
        estimated = estimate_overpass_utc(info["acquired"], lon, info["platform"])
        return estimated, "estimated"


class InpeCatalog(StacCatalog):
    """Catálogo do INPE (Brazil Data Cube / data.inpe.br)."""

    name = "inpe"
    url = INPE_STAC
    collection = "landsat-2"

    def _to_scene(self, item, bbox) -> Scene:
        info = parse_product_id(item.id)
        stamp, source = self._resolve_time(item, info, bbox)
        props = item.properties
        return Scene(
            item_id=item.id,
            datetime=stamp,
            platform=info["platform"],
            wrs_path=info["wrs_path"],
            wrs_row=info["wrs_row"],
            cloud_cover=float(props.get("eo:cloud_cover", 100.0)),
            assets={key: asset.href for key, asset in item.assets.items()},
            bbox=tuple(item.bbox) if item.bbox else tuple(bbox),
            backend=self.name,
            time_source=source,
            extra={"bdc:tiles": props.get("bdc:tiles")},
        )


class MpcCatalog(StacCatalog):
    """Catálogo do Microsoft Planetary Computer."""

    name = "mpc"
    url = MPC_STAC
    collection = "landsat-c2-l2"

    def __init__(self, *args, sign: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.sign = sign

    def _to_scene(self, item, bbox) -> Scene:
        props = item.properties
        if self.sign:
            item = self._sign(item)
        try:
            info = parse_product_id(item.id)
        except ValueError:
            info = {
                "platform": props.get("platform", "unknown"),
                "wrs_path": int(props.get("landsat:wrs_path", -1)),
                "wrs_row": int(props.get("landsat:wrs_row", -1)),
                "acquired": item.datetime,
            }
        stamp, source = self._resolve_time(item, info, bbox)
        return Scene(
            item_id=item.id,
            datetime=stamp,
            platform=props.get("platform", info["platform"]),
            wrs_path=int(props.get("landsat:wrs_path", info["wrs_path"])),
            wrs_row=int(props.get("landsat:wrs_row", info["wrs_row"])),
            cloud_cover=float(props.get("eo:cloud_cover", 100.0)),
            assets={key: asset.href for key, asset in item.assets.items()},
            bbox=tuple(item.bbox) if item.bbox else tuple(bbox),
            backend=self.name,
            time_source=source,
            extra={"sun_elevation": props.get("view:sun_elevation")},
        )

    @staticmethod
    def _sign(item):
        try:
            import planetary_computer
        except ImportError as exc:  # pragma: no cover - dependência opcional
            raise ImportError(
                "o backend 'mpc' exige o pacote planetary-computer "
                "(pip install planetary-computer)"
            ) from exc
        return planetary_computer.sign(item)


CATALOGS = {"inpe": InpeCatalog, "mpc": MpcCatalog}


def get_catalog(name: str, **kwargs) -> StacCatalog:
    """Fábrica dos backends: ``get_catalog("inpe")``."""
    try:
        cls = CATALOGS[name]
    except KeyError as exc:
        raise ValueError(
            f"backend {name!r} desconhecido; use um de {sorted(CATALOGS)}"
        ) from exc
    return cls(**kwargs)
