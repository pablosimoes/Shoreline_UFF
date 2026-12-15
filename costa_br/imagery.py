"""Leitura dos COGs, máscara de nuvem e cálculo dos índices espectrais.

Substitui a leitura preguiçosa do Earth Engine por leitura direta dos
Cloud Optimized GeoTIFFs via GDAL/``/vsicurl``: só o recorte da ROI
atravessa a rede.

Todas as cenas de um projeto são reamostradas para a MESMA grade
(:func:`target_grid`), o que é pré-requisito para compor medianas anuais e
para comparar linhas de costa entre anos.

Índices disponíveis
-------------------

====== ================================ ===================================
índice fórmula                          para que serve
====== ================================ ===================================
MNDWI  (verde − SWIR1)/(verde + SWIR1)  água contra continente. É o índice
                                        de trabalho; a água absorve SWIR1
                                        muito mais que verde.
NDVI   (NIR − vermelho)/(NIR + vermelho) vegetação. Separa mangue de lama
                                        de forma que o MNDWI não separa:
                                        mangue 0,6 a 0,8, lama perto de 0.
NDWI   (verde − NIR)/(verde + NIR)      água, versão de McFeeters. É MAIS
                                        sensível a sedimento em suspensão
                                        que o MNDWI, e foi por isso que o
                                        Xu propôs o MNDWI em 2006. Aqui
                                        isso não é defeito: ele ajuda o
                                        agrupador a isolar a classe turva,
                                        que depois é fundida com a água.
====== ================================ ===================================

Custo: o MNDWI sozinho precisa de verde, SWIR1 e QA — três leituras por
cena. Acrescentar NDVI e NDWI leva a cinco, cerca de 67% mais tempo de rede.
Por isso o padrão continua sendo só MNDWI; os outros se pedem explicitamente.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

#: Fator de escala e offset da reflectância de superfície do Landsat
#: Collection 2 Level-2. O código original deixava isto comentado e
#: calculava o MNDWI sobre os DN crus; como o offset não se cancela numa
#: razão normalizada, os limiares obtidos não eram comparáveis à literatura.
C2_SR_SCALE = 0.0000275
C2_SR_OFFSET = -0.2

#: Bits do QA_PIXEL do Collection 2 que indicam pixel inutilizável.
#: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow.
QA_BITS_DEFAULT = (0, 1, 2, 3, 4, 5)

#: Bandas necessárias por índice, pelo apelido interno de
#: :data:`costa_br.catalog.BANDS`.
BANDAS_POR_INDICE = {
    "mndwi": ("green", "swir1"),
    "ndvi": ("red", "nir"),
    "ndwi": ("green", "nir"),
}

#: Opções de GDAL para leitura eficiente de COG por HTTP.
#:
#: GDAL_CACHEMAX tem de ser INT, não string: o rasterio trata essa chave de
#: forma especial (ela vira uma chamada a GDALSetCacheMax) e a conversão em
#: Cython falha com "TypeError: an integer is required" se vier string. As
#: outras chaves aceitam string normalmente. Passar "256" aqui derrubava a
#: leitura de TODAS as cenas, de todos os sensores, antes de abrir qualquer
#: arquivo — ver tests/test_imagery.py.
#:
#: SOBRE OS ERROS 503 do Planetary Computer
#: ----------------------------------------
#: O Azure Blob, que serve os COGs do MPC, devolve 503 sob carga. Não há o
#: que fazer quanto à taxa de falha de cada requisição — é limitação do lado
#: deles. O que dá para reduzir é o NÚMERO de requisições, e com isso a
#: exposição:
#:
#: - ``CPL_VSIL_CURL_CHUNK_SIZE`` é o tamanho do pedaço que o GDAL busca por
#:   vez. O padrão é 16 KB, o que transforma a leitura de uma banda em
#:   dezenas de requisições de intervalo. Com 1 MB, caem para poucas. Em
#:   troca, baixa-se um pouco mais de dado do que o estritamente necessário —
#:   num recorte pequeno de um COG grande, a conta fecha a favor.
#: - ``GDAL_HTTP_MULTIPLEX`` com HTTP/2 deixa várias requisições viajarem na
#:   mesma conexão, em vez de abrir uma por pedaço.
#: - mais tentativas e espera maior entre elas: o 503 do Azure costuma passar
#:   em poucos segundos.
#:
#: Mesmo assim o 503 vai aparecer no log de vez em quando. Isso é normal e
#: NÃO é falha: o GDAL repete e segue. Só vire preocupação quando aparecer
#: "falha ao carregar <cena>" no log do pipeline, que é quando as tentativas
#: acabaram e a cena foi perdida de verdade.
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".TIF,.tif,.tiff",
    "GDAL_HTTP_MAX_RETRY": "6",
    "GDAL_HTTP_RETRY_DELAY": "3",
    # 429 e 5xx são transitórios; o padrão do GDAL já cobre, mas explicitar
    # evita depender da versão
    "GDAL_HTTP_RETRY_CODES": "429,500,502,503,504",
    "CPL_VSIL_CURL_CHUNK_SIZE": "1048576",      # 1 MB em vez de 16 KB
    "CPL_VSIL_CURL_CACHE_SIZE": "67108864",     # 64 MB, para caber os pedaços
    "GDAL_HTTP_VERSION": "2",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "VSI_CACHE": "TRUE",
    "GDAL_CACHEMAX": 256,
}


def silenciar_avisos_de_rede(nivel: int = logging.ERROR) -> None:
    """Abaixa o ruído dos 503 que o GDAL já resolveu sozinho.

    O ``rasterio`` repassa todo aviso do GDAL, inclusive os "Retrying again
    in 2.0 secs" que terminam em sucesso. Numa rodada de muitos anos isso
    enche a tela e esconde o que importa.

    ISTO NÃO ESCONDE FALHA DE VERDADE: quando as tentativas se esgotam, quem
    reporta é o próprio pipeline, com "falha ao carregar <cena>", por um
    logger diferente. Chame no começo do notebook se o barulho incomodar::

        from costa_br import imagery
        imagery.silenciar_avisos_de_rede()
    """
    for nome in ("rasterio._env", "rasterio._err", "rasterio"):
        logging.getLogger(nome).setLevel(nivel)


@dataclass
class Grid:
    """Grade de destino comum a todas as cenas."""

    crs: str
    transform: object
    width: int
    height: int
    resolution: float

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def pixel_area(self) -> float:
        return float(self.resolution) ** 2


@dataclass
class SceneRaster:
    """Índices espectrais de uma cena, já na grade de destino."""

    item_id: str
    mndwi: np.ndarray
    valid: np.ndarray
    grid: Grid
    #: só preenchidos quando pedidos a :func:`load_indices`
    ndvi: np.ndarray | None = None
    ndwi: np.ndarray | None = None

    @property
    def valid_fraction(self) -> float:
        return float(self.valid.mean())

    def cloud_fraction_roi(self) -> float:
        """Fração da ROI inutilizável — o análogo do ``cloud_coverage_roi``.

        No código original isso era calculado no servidor a partir do
        QA_PIXEL; aqui sai de graça da máscara já carregada.
        """
        return 1.0 - self.valid_fraction

    def atributos(self) -> dict[str, np.ndarray]:
        """Dicionário pronto para :func:`costa_br.waterline.classificar`."""
        saida = {"mndwi": self.mndwi}
        if self.ndvi is not None:
            saida["ndvi"] = self.ndvi
        if self.ndwi is not None:
            saida["ndwi"] = self.ndwi
        return saida


def utm_epsg_for(longitude: float, latitude: float) -> int:
    """EPSG do fuso UTM que contém o ponto (WGS84)."""
    zone = int((longitude + 180.0) // 6.0) + 1
    return (32600 if latitude >= 0 else 32700) + zone


def target_grid(
    bbox: tuple[float, float, float, float],
    resolution: float = 30.0,
    epsg: int | None = None,
) -> Grid:
    """Monta a grade de destino a partir de um bbox em graus.

    ``resolution`` em metros. Reduzir para 15 m reamostra o Landsat e deixa
    o contorno mais suave (era o papel do ``expresm`` no código original),
    sem criar informação nova.
    """
    from pyproj import Transformer
    from rasterio.transform import from_origin

    west, south, east, north = bbox
    if epsg is None:
        epsg = utm_epsg_for((west + east) / 2.0, (south + north) / 2.0)
    crs = f"EPSG:{epsg}"
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = transformer.transform(
        [west, east, west, east], [south, south, north, north]
    )
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    # alinha a origem a múltiplos da resolução, para as grades de ROIs
    # vizinhas encaixarem sem meio pixel de deslocamento
    minx = np.floor(minx / resolution) * resolution
    maxy = np.ceil(maxy / resolution) * resolution
    width = int(np.ceil((maxx - minx) / resolution))
    height = int(np.ceil((maxy - miny) / resolution))
    return Grid(
        crs=crs,
        transform=from_origin(minx, maxy, resolution, resolution),
        width=width,
        height=height,
        resolution=float(resolution),
    )


def qa_mask(qa: np.ndarray, bits=QA_BITS_DEFAULT) -> np.ndarray:
    """``True`` onde o pixel é utilizável."""
    flags = np.zeros_like(qa, dtype=bool)
    for bit in bits:
        flags |= (qa & (1 << bit)) != 0
    return ~flags


def _read_to_grid(href: str, grid: Grid, resampling: str = "bilinear"):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    method = getattr(Resampling, resampling)
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href) as src:
            with WarpedVRT(
                src,
                crs=grid.crs,
                transform=grid.transform,
                width=grid.width,
                height=grid.height,
                resampling=method,
            ) as vrt:
                return vrt.read(1)


def _normalizado(a: np.ndarray, b: np.ndarray):
    """(a − b)/(a + b), com a máscara de onde a conta faz sentido."""
    denom = a + b
    with np.errstate(invalid="ignore", divide="ignore"):
        indice = (a - b) / denom
    ok = np.isfinite(indice) & (np.abs(denom) > 1e-6)
    return indice, ok


def load_indices(
    scene,
    grid: Grid,
    indices=("mndwi",),
    qa_bits=QA_BITS_DEFAULT,
    apply_scale: bool = True,
) -> SceneRaster:
    """Carrega as bandas necessárias e devolve os índices pedidos, mascarados.

    ``indices`` é qualquer subconjunto de ``("mndwi", "ndvi", "ndwi")``;
    ``"mndwi"`` é sempre incluído, porque é nele que a classificação ordena
    os agrupamentos. Só as bandas realmente necessárias são lidas, então
    pedir só o MNDWI custa exatamente o que custava antes.

    Os nomes de banda vêm do ``common name`` do STAC (``green``, ``swir16``,
    ``red``, ``nir08``), iguais para TM, ETM+ e OLI — o despacho por sensor
    do código original deixa de ser necessário.
    """
    pedidos = {"mndwi", *(indices or ())}
    desconhecidos = pedidos - set(BANDAS_POR_INDICE)
    if desconhecidos:
        raise ValueError(
            f"índice(s) desconhecido(s): {sorted(desconhecidos)}; "
            f"use {sorted(BANDAS_POR_INDICE)}"
        )

    precisa = sorted({b for i in pedidos for b in BANDAS_POR_INDICE[i]})
    bandas = {
        nome: _read_to_grid(scene.asset(nome), grid).astype("float32")
        for nome in precisa
    }
    qa = _read_to_grid(scene.asset("qa_pixel"), grid, resampling="nearest").astype(
        "uint16"
    )

    usable = qa_mask(qa, qa_bits)
    # DN 0 é preenchimento em todas as bandas
    for valores in bandas.values():
        usable &= valores > 0

    if apply_scale:
        bandas = {n: v * C2_SR_SCALE + C2_SR_OFFSET for n, v in bandas.items()}
        # Reflectância de superfície fora de [-0.2, 1.6] indica artefato.
        # A checagem só vale em unidade de reflectância: aplicada sobre DN
        # crus (ordem de 10 mil) ela mascararia a cena inteira.
        for valores in bandas.values():
            usable &= (valores > -0.2) & (valores < 1.6)

    calculados = {}
    for nome in ("mndwi", "ndvi", "ndwi"):
        if nome not in pedidos:
            continue
        a, b = BANDAS_POR_INDICE[nome]
        # a ordem da fórmula: MNDWI verde−SWIR1, NDVI NIR−vermelho,
        # NDWI verde−NIR. BANDAS_POR_INDICE guarda em ordem alfabética,
        # então o sinal é fixado aqui explicitamente.
        if nome == "mndwi":
            indice, ok = _normalizado(bandas["green"], bandas["swir1"])
        elif nome == "ndvi":
            indice, ok = _normalizado(bandas["nir"], bandas["red"])
        else:
            indice, ok = _normalizado(bandas["green"], bandas["nir"])
        calculados[nome] = indice
        usable &= ok

    saida = {
        nome: np.where(usable, np.clip(v, -1.0, 1.0), np.nan).astype("float32")
        for nome, v in calculados.items()
    }
    return SceneRaster(
        item_id=scene.item_id,
        mndwi=saida["mndwi"],
        valid=usable,
        grid=grid,
        ndvi=saida.get("ndvi"),
        ndwi=saida.get("ndwi"),
    )


def load_mndwi(
    scene,
    grid: Grid,
    qa_bits=QA_BITS_DEFAULT,
    apply_scale: bool = True,
) -> SceneRaster:
    """Carrega verde e SWIR1 e devolve o MNDWI mascarado.

    Casca fina sobre :func:`load_indices`. Mantida com a assinatura original
    porque o CLI, os testes e os scripts de validação a chamam.
    """
    return load_indices(
        scene, grid, indices=("mndwi",), qa_bits=qa_bits, apply_scale=apply_scale
    )
