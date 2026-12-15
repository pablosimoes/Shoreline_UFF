"""Separação continente / massa d'água, limpeza e extração sub-pixel da linha.

Duas diferenças centrais em relação ao código original.

A primeira: a linha não sai da vetorização do raster binário (que trava a
precisão em um pixel), e sim do contorno do MNDWI contínuo no valor do
limiar, por marching squares. A posição é interpolada entre pixels, o que
reduz o erro de quantização de ±15 m (meio pixel de 30 m) para poucos metros.

A segunda, e é a que motivou esta reescrita: **o limiar de Otsu de duas
classes não é estável em estuário túrbido.** Com sedimento em suspensão o
histograma do MNDWI tem três modas — continente, água turva, água limpa — e
o Otsu de duas classes parte onde a variância entre classes for maior, que
nem sempre é o contato com o continente. Quando o continente ocupa menos de
cerca de um quarto da ROI válida, a maior bimodalidade passa a ser turva
contra limpa e o limiar **pula para dentro do corpo d'água**:

====================  ==============  ===============
continente na ROI     Otsu 2 classes  onde o limiar caiu
====================  ==============  ===============
30%                   -0,003          contato
20%                    0,140          DENTRO DA ÁGUA
12%                    0,216          DENTRO DA ÁGUA
5%                     0,256          DENTRO DA ÁGUA
====================  ==============  ===============

O resultado é uma linha traçada no meio da baía, acompanhando a borda de
uma pluma de sedimento, muitas vezes fechando anel em água aberta. Pior: a
fração de continente na ROI válida **não é constante entre anos**, mesmo com
o mesmo retângulo — máscara de nuvem, maré e número de cenas na mediana
mudam a área válida. Basta a composição cruzar aquele limite e a linha salta
centenas de metros, sem que nada tenha mudado no terreno.

A resposta é :func:`classificar`: agrupar em três ou mais classes e depois
**rotular os agrupamentos**, decidindo quais são continente e quais são
massa d'água, em vez de confiar que a partição de maior variância caia no
lugar certo. A definição adotada é a do projeto: a linha de costa é o
contato da massa d'água com algo sólido, e lama, água turva e sedimento em
suspensão são massa d'água, porque não são continente.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constantes da rotulagem
# ---------------------------------------------------------------------------

#: Valor de MNDWI que separa, fisicamente, continente de massa d'água. Não é
#: constante mágica: o MNDWI é (verde − SWIR1)/(verde + SWIR1), e a água
#: absorve SWIR1 muito mais que verde, enquanto superfície seca reflete SWIR1
#: igual ou mais que verde. O zero é o ponto de inversão. Usa-se -0,05 e não
#: 0,00 porque água muito turva chega a ficar ligeiramente negativa.
#:
#: ATENÇÃO: isto NÃO é usado como limiar. É usado só para verificar se a
#: partição encontrada pelo agrupador é fisicamente plausível. O limiar sai
#: sempre dos dados.
MNDWI_PIVO = -0.05

#: NDVI acima disto indica cobertura vegetal, portanto continente, qualquer
#: que seja o MNDWI. Resolve o mangue denso em maré alta, onde a copa fica
#: escura e o MNDWI sobe.
NDVI_VEGETACAO = 0.25

#: Ocupação mínima de um agrupamento para ele contar na rotulagem. Abaixo
#: disto o agrupamento é ruído e seu centroide não é confiável.
OCUPACAO_MINIMA = 0.01


@dataclass
class Thresholds:
    """Resultado da limiarização."""

    method: str
    #: limiar usado para separar água de terra
    value: float
    #: todos os limiares, quando multi-Otsu
    all_values: tuple[float, ...] = ()
    #: número de amostras válidas usadas
    n_samples: int = 0
    #: rotulagem completa, quando o limiar veio de :func:`classificar`
    classificacao: "Classificacao | None" = None

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"Thresholds({self.method}, valor={self.value:.4f}, "
            f"todos={tuple(round(v, 4) for v in self.all_values)}, "
            f"n={self.n_samples})"
        )


@dataclass
class Classificacao:
    """Separação continente / massa d'água, com o porquê da separação.

    O campo que mais importa no dia a dia é :attr:`confiavel`. Quando ele é
    ``False``, a rotulagem não encontrou uma partição fisicamente plausível
    e caiu no Otsu de duas classes: a linha daquele ano existe, mas não deve
    entrar numa regressão de taxa sem alguém olhar.
    """

    #: máscara booleana: ``True`` onde é massa d'água (inclui lama e turva)
    agua: np.ndarray
    metodo: str
    #: limiar efetivo em MNDWI, usado pelo contorno sub-pixel
    limiar: float
    #: centroides dos agrupamentos em MNDWI, em ordem crescente
    centroides_mndwi: tuple[float, ...] = ()
    #: fração da amostra em cada agrupamento, na mesma ordem
    ocupacao: tuple[float, ...] = ()
    #: índices (na ordem acima) dos agrupamentos rotulados como massa d'água
    grupos_agua: tuple[int, ...] = ()
    #: separabilidade das duas classes finais, ver :func:`bimodality`
    separabilidade: float = float("nan")
    #: tamanho do vão de MNDWI onde a partição foi feita
    vao: float = float("nan")
    confiavel: bool = True
    motivo: str = ""
    atributos: tuple[str, ...] = ("mndwi",)
    extra: dict = field(default_factory=dict)

    def relatorio(self) -> str:
        cent = ", ".join(f"{c:+.3f}" for c in self.centroides_mndwi)
        ocup = ", ".join(f"{o:.0%}" for o in self.ocupacao)
        linhas = [
            f"{self.metodo} sobre [{', '.join(self.atributos)}]",
            f"  centroides MNDWI: {cent}",
            f"  ocupação:         {ocup}",
            f"  água = grupos {self.grupos_agua} | limiar efetivo "
            f"{self.limiar:+.3f} (vão {self.vao:.3f})",
            f"  separabilidade:   {self.separabilidade:.2f}",
        ]
        if not self.confiavel:
            linhas.append(f"  NÃO CONFIÁVEL: {self.motivo}")
        return "\n".join(linhas)


# ---------------------------------------------------------------------------
# Limiares de uma dimensão (comportamento original, preservado)
# ---------------------------------------------------------------------------


def boundary_buffer(
    water: np.ndarray, pixel_size: float, buffer_m: float = 300.0
) -> np.ndarray:
    """Faixa de ``buffer_m`` metros em torno da fronteira água/terra.

    ATENÇÃO: não use isto com um binário obtido do próprio Otsu da cena para
    depois recalcular o Otsu. Essa auto-inicialização amplifica o erro — se a
    primeira passagem prende a fronteira na borda de uma pluma turva, a faixa
    se fecha em torno do lugar errado. Em teste sintético com pluma, mata e
    mancha urbana o erro mediano foi de 22 m (passagem única) para 821 m
    (faixa auto-inicializada).

    Use :func:`reference_buffer`, com uma linha de referência externa.
    """
    from scipy.ndimage import binary_dilation

    water = np.asarray(water, dtype=bool)
    if not water.any() or water.all():
        return np.ones_like(water, dtype=bool)
    radius = max(1, int(round(buffer_m / pixel_size)))
    grown_water = binary_dilation(water, iterations=radius)
    grown_land = binary_dilation(~water, iterations=radius)
    return grown_water & grown_land


def reference_buffer(reference, grid, buffer_m: float = 300.0) -> np.ndarray:
    """Faixa em torno de uma linha de costa de referência EXTERNA.

    ``reference`` é um ``GeoDataFrame``/``GeoSeries`` de linhas (ou qualquer
    geometria shapely) no CRS da grade — tipicamente a linha do ano anterior,
    uma linha de referência cartográfica, ou a mediana da série. Restringir o
    histograma a essa faixa equilibra as classes e tira do cálculo mata,
    mancha urbana e lagoas interiores.
    """
    from rasterio.features import rasterize
    from shapely.geometry import base as shapely_base

    if isinstance(reference, shapely_base.BaseGeometry):
        geoms = [reference]
    else:
        geoms = [g for g in getattr(reference, "geometry", reference) if g is not None]
    geoms = [g.buffer(buffer_m) for g in geoms if not g.is_empty]
    if not geoms:
        return np.ones(grid.shape, dtype=bool)
    mask = rasterize(
        [(g, 1) for g in geoms],
        out_shape=grid.shape,
        transform=grid.transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )
    return mask.astype(bool)


def compute_threshold(
    mndwi: np.ndarray,
    method: str = "otsu",
    index: int = 0,
    nbins: int = 256,
    max_samples: int = 2_000_000,
    fallback: float | None = 0.0,
    mask: np.ndarray | None = None,
) -> Thresholds:
    """Limiar de água/terra pelo método de Otsu.

    ``method='otsu'`` devolve um limiar (duas classes). ``method='multiotsu'``
    devolve dois limiares (três classes) e usa ``index`` para escolher qual
    deles separa continente de massa d'água.

    ORDEM DOS LIMIARES: ``threshold_multiotsu`` devolve em ordem CRESCENTE, e
    em MNDWI a ordem física é continente (negativo) < lama e água turva
    (perto de zero) < água limpa (positivo). Portanto:

    - ``index=0`` é o limiar **continente / lama**;
    - ``index=1`` é o limiar **lama / água limpa**.

    (A versão anterior deste docstring dizia o contrário. O padrão
    ``index=0`` sempre esteve certo; a descrição é que estava invertida.)

    Pela definição de linha de costa do projeto — contato da massa d'água com
    algo sólido, sendo lama e água turva parte da massa d'água — o limiar que
    interessa é o ``index=0``. Prefira, porém, :func:`classificar`, que
    escolhe a partição em vez de confiar numa posição fixa.

    ``mask`` restringe a estatística a um subconjunto de pixels, tipicamente
    uma faixa em torno da costa. ISTO IMPORTA: o limiar de Otsu é ótimo para
    as proporções de classe da amostra, então calcular sobre a ROI inteira
    enviesa o limiar na direção da classe menor.
    """
    from skimage.filters import threshold_multiotsu, threshold_otsu

    sample = mndwi if mask is None else np.where(mask, mndwi, np.nan)
    values = sample[np.isfinite(sample)].ravel()
    n = values.size
    if n < 1000:
        if fallback is None:
            raise ValueError(f"apenas {n} pixels válidos: insuficiente para Otsu")
        logger.warning("apenas %d pixels válidos; usando limiar fixo %.3f", n, fallback)
        return Thresholds("fallback", float(fallback), (float(fallback),), n)

    if n > max_samples:
        rng = np.random.default_rng(42)
        values = rng.choice(values, size=max_samples, replace=False)

    if method == "otsu":
        thr = float(threshold_otsu(values, nbins=nbins))
        return Thresholds("otsu", thr, (thr,), n)

    if method == "multiotsu":
        thrs = tuple(
            float(v) for v in threshold_multiotsu(values, classes=3, nbins=nbins)
        )
        if not 0 <= index < len(thrs):
            raise ValueError(f"index={index} fora do intervalo: há {len(thrs)} limiares")
        return Thresholds("multiotsu", thrs[index], thrs, n)

    raise ValueError(f"método {method!r} desconhecido: use 'otsu' ou 'multiotsu'")


#: Razão variância-entre/variância-total que uma distribuição NORMAL ÚNICA
#: produz quando partida no ponto de Otsu. A partição cai na média, e os
#: dois lados têm médias em ±sigma*sqrt(2/pi), o que dá entre = (2/pi)*sigma².
#: É o PISO da métrica bruta: dado unimodal não dá 0, dá 0,637.
UNIMODAL_FLOOR = 2.0 / np.pi


def bimodality(mndwi: np.ndarray, threshold: float, raw: bool = False) -> float:
    """Separabilidade das classes continente/água, reescalada.

    A razão bruta variância-entre/variância-total NÃO serve direto como
    diagnóstico: uma distribuição unimodal partida pelo Otsu já devolve
    0,637 (:data:`UNIMODAL_FLOOR`), de modo que a faixa útil seria 0,64 a
    1,00 e um valor de 0,6 pareceria "médio" quando na verdade significa
    "sem nenhuma bimodalidade".

    Esta função reescala pelo piso, devolvendo aproximadamente:

    - **0** para uma cena homogênea (só água, ou só terra, ou só nuvem) —
      o limiar ali é arbitrário e a linha extraída não significa nada;
    - **próximo de 1** para água e terra bem separadas.

    AVISO para três classes: a métrica compara DUAS classes, partidas em
    ``threshold``. Numa cena de três modas ela mede continente contra
    (lama + água), que é exatamente a partição que interessa pela definição
    do projeto — mas a reescala pelo piso unimodal foi deduzida para duas
    gaussianas, então leia o número como ordinal, não como probabilidade.

    Use ``raw=True`` para a razão original, sem reescala.
    """
    values = mndwi[np.isfinite(mndwi)]
    if values.size < 100:
        return float("nan")
    water = values[values > threshold]
    land = values[values <= threshold]
    if water.size == 0 or land.size == 0:
        return 0.0
    total_var = float(values.var())
    if total_var <= 0:
        return 0.0
    w0, w1 = land.size / values.size, water.size / values.size
    between = w0 * w1 * (float(land.mean()) - float(water.mean())) ** 2
    eta = float(between / total_var)
    if raw:
        return eta
    scaled = (eta - UNIMODAL_FLOOR) / (1.0 - UNIMODAL_FLOOR)
    return float(np.clip(scaled, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Classificação com rotulagem
# ---------------------------------------------------------------------------


def _amostrar(atributos: dict, max_amostras: int, semente: int):
    """Empilha os atributos em (n, d), só onde TODOS são finitos."""
    nomes = list(atributos)
    pilha = np.stack([np.asarray(atributos[n], dtype="float64") for n in nomes], axis=-1)
    bom = np.isfinite(pilha).all(axis=-1)
    amostra = pilha[bom]
    if amostra.shape[0] > max_amostras:
        rng = np.random.default_rng(semente)
        idx = rng.choice(amostra.shape[0], size=max_amostras, replace=False)
        amostra = amostra[idx]
    return nomes, pilha, bom, amostra


def _rotular(centroides_mndwi, ocupacao, centroides_ndvi=None):
    """Decide onde cortar a sequência de agrupamentos ordenada por MNDWI.

    Devolve ``(corte, vao, motivo)``. ``corte`` é o índice do último
    agrupamento do lado continente, de modo que água = ``corte+1 ...``.
    ``corte = None`` significa que nenhuma partição plausível existe.

    A regra é: entre todos os cortes possíveis, escolher o de **maior vão**
    em MNDWI, desde que o corte seja fisicamente plausível — isto é, que ele
    atravesse :data:`MNDWI_PIVO`, com todo agrupamento do lado continente
    abaixo do pivô e todo agrupamento do lado água acima.

    Por que maior vão, e não simplesmente o limiar mais baixo: numa costa com
    mangue E areia seca, os dois primeiros agrupamentos são ambos continente
    (mangue -0,35, areia -0,15, água +0,45). Cortar no mais baixo colocaria a
    areia na água. O maior vão acerta: 0,20 contra 0,60, corta no segundo.

    Por que a checagem do pivô: sem ela, numa ROI quase toda d'água os três
    agrupamentos caem dentro da água (centroides 0,39 / 0,45 / 0,52) e o maior
    vão parte o corpo d'água ao meio — que é precisamente o artefato que esta
    função existe para evitar.
    """
    k = len(centroides_mndwi)
    if k < 2:
        return None, float("nan"), "menos de dois agrupamentos"

    # agrupamentos minúsculos não têm centroide confiável
    relevante = [i for i in range(k) if ocupacao[i] >= OCUPACAO_MINIMA]
    if len(relevante) < 2:
        return None, float("nan"), "um único agrupamento com ocupação relevante"

    # NDVI alto força o agrupamento para o lado continente, qualquer MNDWI
    piso_continente = -1
    if centroides_ndvi is not None:
        vegetados = [i for i in range(k) if centroides_ndvi[i] > NDVI_VEGETACAO]
        if vegetados:
            piso_continente = max(vegetados)

    melhor, melhor_vao = None, -np.inf
    for corte in range(k - 1):
        if corte < piso_continente:
            continue  # deixaria vegetação do lado da água
        lado_terra = centroides_mndwi[: corte + 1]
        lado_agua = centroides_mndwi[corte + 1 :]
        if max(lado_terra) >= MNDWI_PIVO or min(lado_agua) <= MNDWI_PIVO:
            continue  # partição não atravessa o pivô: implausível
        vao = centroides_mndwi[corte + 1] - centroides_mndwi[corte]
        if vao > melhor_vao:
            melhor, melhor_vao = corte, vao

    if melhor is None:
        lado = (
            "todos os agrupamentos parecem massa d'água"
            if min(centroides_mndwi) > MNDWI_PIVO
            else "todos os agrupamentos parecem continente"
            if max(centroides_mndwi) < MNDWI_PIVO
            else "nenhuma partição atravessa o pivô de forma limpa"
        )
        return None, float("nan"), lado
    return melhor, float(melhor_vao), ""


def classificar(
    atributos,
    metodo: str = "multiotsu",
    k: int = 3,
    padronizar: bool = True,
    max_amostras: int = 200_000,
    semente: int = 42,
    nbins: int = 256,
) -> Classificacao:
    """Separa continente de massa d'água, rotulando os agrupamentos.

    ``atributos`` é um array de MNDWI, ou um dicionário de arrays — por
    exemplo ``{"mndwi": a, "ndvi": b, "ndwi": c}``. A chave ``mndwi`` é
    obrigatória: é nela que a rotulagem ordena os agrupamentos e é dela que
    sai o limiar efetivo usado pelo contorno sub-pixel.

    Métodos:

    ``"otsu"``
        duas classes, comportamento antigo. Fica disponível como linha de
        base de comparação; não é recomendado em estuário túrbido.
    ``"multiotsu"``
        ``k`` classes pelo multi-Otsu, sobre o MNDWI apenas. Padrão.
    ``"kmeans"``
        ``k`` agrupamentos sobre todos os atributos fornecidos.

    Sobre ``"kmeans"`` com um atributo só: em uma dimensão o k-médias e o
    multi-Otsu otimizam o MESMO critério (variância intraclasse mínima) e dão
    fronteiras que diferem abaixo do ruído. Medido, a diferença fica em torno
    de 0,005 em MNDWI. Nesse caso prefira ``"multiotsu"``: é determinístico e
    mais rápido. O k-médias só ganha com dois ou mais atributos.

    ``padronizar`` aplica z-score por atributo antes do k-médias. É relevante:
    o k-médias usa distância euclidiana, então sem padronizar o atributo de
    maior variância domina o agrupamento por acidente de escala.
    """
    if not isinstance(atributos, dict):
        atributos = {"mndwi": atributos}
    if "mndwi" not in atributos:
        raise ValueError("o atributo 'mndwi' é obrigatório")

    mndwi = np.asarray(atributos["mndwi"], dtype="float64")
    usar = atributos if metodo == "kmeans" else {"mndwi": mndwi}
    nomes, pilha, bom, amostra = _amostrar(usar, max_amostras, semente)
    n_validos = int(bom.sum())

    vazia = np.zeros(mndwi.shape, dtype=bool)
    if n_validos < 1000:
        return Classificacao(
            agua=vazia, metodo="insuficiente", limiar=0.0, confiavel=False,
            motivo=f"apenas {n_validos} pixels válidos", atributos=tuple(nomes),
        )

    # --- agrupa -------------------------------------------------------
    if metodo == "otsu":
        base = compute_threshold(mndwi, method="otsu", nbins=nbins)
        agua = np.isfinite(mndwi) & (mndwi > base.value)
        return Classificacao(
            agua=agua, metodo="otsu", limiar=float(base.value),
            centroides_mndwi=(
                float(np.nanmean(mndwi[np.isfinite(mndwi) & ~agua])),
                float(np.nanmean(mndwi[agua])) if agua.any() else float("nan"),
            ),
            ocupacao=(1.0 - agua.sum() / n_validos, agua.sum() / n_validos),
            grupos_agua=(1,),
            separabilidade=bimodality(mndwi, base.value),
            vao=float("nan"), confiavel=True, atributos=("mndwi",),
        )

    if metodo == "multiotsu":
        from skimage.filters import threshold_multiotsu

        valores = amostra[:, 0]
        try:
            cortes = np.asarray(
                threshold_multiotsu(valores, classes=k, nbins=nbins), dtype="float64"
            )
        except ValueError as exc:
            logger.warning("multi-Otsu com k=%d falhou (%s); caindo no Otsu", k, exc)
            return _fallback_otsu(mndwi, f"multi-Otsu k={k} falhou", tuple(nomes))
        rotulos_pix = np.digitize(np.where(bom, mndwi, np.nan), cortes)
        rotulos_am = np.digitize(valores, cortes)
    elif metodo == "kmeans":
        try:
            from sklearn.cluster import KMeans
        except ImportError as exc:  # dependência opcional, de propósito
            raise ImportError(
                "o método 'kmeans' precisa do scikit-learn, que é dependência "
                "OPCIONAL deste pacote:\n"
                "    pip install scikit-learn\n"
                "ou, a partir da raiz do projeto:\n"
                "    pip install -e .[kmeans]\n"
                "O método padrão, 'multiotsu', não precisa dele."
            ) from exc

        dados = amostra
        if padronizar:
            media, desvio = dados.mean(axis=0), dados.std(axis=0)
            desvio = np.where(desvio > 0, desvio, 1.0)
            dados = (dados - media) / desvio
        modelo = KMeans(n_clusters=k, n_init=10, random_state=semente).fit(dados)
        # reordena os agrupamentos pelo centroide em MNDWI, crescente
        cent_mndwi_bruto = np.array(
            [amostra[modelo.labels_ == j, 0].mean() for j in range(k)]
        )
        ordem = np.argsort(cent_mndwi_bruto)
        remapa = np.empty(k, dtype=int)
        remapa[ordem] = np.arange(k)
        rotulos_am = remapa[modelo.labels_]
        # aplica a toda a imagem
        todos = pilha[bom]
        if padronizar:
            todos = (todos - media) / desvio
        rotulos_pix = np.full(mndwi.shape, -1, dtype=int)
        rotulos_pix[bom] = remapa[modelo.predict(todos)]
    else:
        raise ValueError(
            f"método {metodo!r} desconhecido: use 'otsu', 'multiotsu' ou 'kmeans'"
        )

    # --- centroides e ocupação ----------------------------------------
    centroides, ocupacao, cent_ndvi = [], [], []
    idx_ndvi = nomes.index("ndvi") if "ndvi" in nomes else None
    for j in range(k):
        sel = rotulos_am == j
        if not sel.any():
            centroides.append(np.nan)
            ocupacao.append(0.0)
            cent_ndvi.append(np.nan)
            continue
        centroides.append(float(amostra[sel, 0].mean()))
        ocupacao.append(float(sel.mean()))
        cent_ndvi.append(
            float(amostra[sel, idx_ndvi].mean()) if idx_ndvi is not None else np.nan
        )
    ordem = np.argsort(np.nan_to_num(centroides, nan=np.inf))
    centroides = [centroides[j] for j in ordem]
    ocupacao = [ocupacao[j] for j in ordem]
    cent_ndvi = [cent_ndvi[j] for j in ordem]
    reordenado = np.full(k, -1, dtype=int)
    for novo, antigo in enumerate(ordem):
        reordenado[antigo] = novo
    rot_pix = np.where(rotulos_pix >= 0, reordenado[np.clip(rotulos_pix, 0, k - 1)], -1)

    # --- rotula --------------------------------------------------------
    corte, vao, motivo = _rotular(
        centroides, ocupacao, cent_ndvi if idx_ndvi is not None else None
    )
    if corte is None:
        resultado = _fallback_otsu(mndwi, motivo, tuple(nomes))
        resultado.centroides_mndwi = tuple(centroides)
        resultado.ocupacao = tuple(ocupacao)
        return resultado

    agua = (rot_pix > corte) & bom
    limiar = float((centroides[corte] + centroides[corte + 1]) / 2.0)
    return Classificacao(
        agua=agua,
        metodo=f"{metodo}-k{k}" + ("-z" if (metodo == "kmeans" and padronizar) else ""),
        limiar=limiar,
        centroides_mndwi=tuple(centroides),
        ocupacao=tuple(ocupacao),
        grupos_agua=tuple(range(corte + 1, k)),
        separabilidade=bimodality(mndwi, limiar),
        vao=vao,
        confiavel=True,
        atributos=tuple(nomes),
    )


def _fallback_otsu(mndwi, motivo: str, nomes: tuple[str, ...]) -> Classificacao:
    """Rotulagem impossível: cai no Otsu de duas classes, mas marca o ano."""
    logger.warning("rotulagem não plausível (%s); caindo no Otsu de 2 classes", motivo)
    base = compute_threshold(mndwi, method="otsu")
    agua = np.isfinite(mndwi) & (mndwi > base.value)
    return Classificacao(
        agua=agua,
        metodo="otsu (reserva)",
        limiar=float(base.value),
        grupos_agua=(1,),
        separabilidade=bimodality(mndwi, base.value),
        confiavel=False,
        motivo=motivo,
        atributos=nomes,
    )


# ---------------------------------------------------------------------------
# Limpeza, contorno e contraste
# ---------------------------------------------------------------------------


def clean_binary(
    water: np.ndarray,
    pixel_area: float,
    min_waterbody_area: float = 2.25e6,
    min_island_area: float = 8.1e5,
) -> np.ndarray:
    """Remove corpos hídricos interiores e ilhas/ruído pequenos.

    Equivale ao ``removerfalhas`` do código original, que usava
    ``reduceConnectedComponents``. Aqui os limites são informados em metros
    quadrados, não em contagem de pixels, de modo que trocar a resolução não
    muda o comportamento.
    """
    import inspect

    from skimage.morphology import remove_small_holes, remove_small_objects

    water = np.asarray(water, dtype=bool)
    min_water_px = max(1, int(round(min_waterbody_area / pixel_area)))
    min_land_px = max(1, int(round(min_island_area / pixel_area)))

    # scikit-image 0.26 renomeou min_size/area_threshold para max_size e
    # passou a remover objetos MENORES OU IGUAIS ao limite. Para manter o
    # mesmo comportamento nas duas APIs, usa-se limite-1 na nova.
    def _objects(mask, size):
        params = inspect.signature(remove_small_objects).parameters
        if "max_size" in params:
            return remove_small_objects(mask, max_size=size - 1)
        return remove_small_objects(mask, min_size=size)

    def _holes(mask, size):
        params = inspect.signature(remove_small_holes).parameters
        if "max_size" in params:
            return remove_small_holes(mask, max_size=size - 1)
        return remove_small_holes(mask, area_threshold=size)

    cleaned = _objects(water, min_water_px)
    cleaned = _holes(cleaned, min_land_px)
    return cleaned


def _valid_polygon(valid: np.ndarray, transform, erode_px: int = 1):
    """Polígono da área com dado utilizável, para recortar os contornos."""
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union

    mask = np.asarray(valid, dtype=bool)
    if erode_px > 0:
        from scipy.ndimage import binary_erosion

        mask = binary_erosion(mask, iterations=erode_px, border_value=0)
    if not mask.any():
        return None
    geoms = [
        shape(geom)
        for geom, value in shapes(mask.astype("uint8"), mask=mask, transform=transform)
        if value == 1
    ]
    if not geoms:
        return None
    return unary_union(geoms)


def subpixel_contours(
    mndwi: np.ndarray,
    threshold: float,
    transform,
    crs: str,
    valid: np.ndarray | None = None,
    min_vertices: int = 10,
    attributes: dict | None = None,
):
    """Extrai a linha d'água como contorno sub-pixel do MNDWI.

    Devolve um ``GeoDataFrame`` de ``LineString``. Os buracos de nuvem são
    preenchidos apenas para o algoritmo de contorno conseguir caminhar, e os
    trechos que caem fora da área com dado válido são removidos depois — de
    modo que nenhuma linha é inventada sobre nuvem.
    """
    import geopandas as gpd
    from rasterio.transform import xy
    from shapely.geometry import LineString
    from skimage.measure import find_contours

    array = np.asarray(mndwi, dtype="float64")
    gaps = ~np.isfinite(array)
    if gaps.all():
        return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=crs)
    if gaps.any():
        # preenche com o valor do limiar: não cria cruzamento onde não há dado
        array = np.where(gaps, threshold, array)

    lines = []
    for contour in find_contours(array, level=threshold):
        if contour.shape[0] < min_vertices:
            continue
        rows, cols = contour[:, 0], contour[:, 1]
        x, y = xy(transform, rows, cols, offset="center")
        lines.append(LineString(np.column_stack([x, y])))

    if not lines:
        return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=crs)

    frame = gpd.GeoDataFrame({"geometry": lines}, geometry="geometry", crs=crs)

    if valid is not None:
        poly = _valid_polygon(valid, transform)
        if poly is not None and not poly.is_empty:
            frame = frame.clip(poly)
            frame = frame[~frame.geometry.is_empty & frame.geometry.notna()]
            frame = frame.explode(index_parts=False, ignore_index=True)
            frame = frame[frame.geometry.geom_type == "LineString"]

    frame = frame[frame.geometry.length > 0].reset_index(drop=True)
    if attributes:
        for key, value in attributes.items():
            frame[key] = value
    return frame


def contraste_das_linhas(linhas, mndwi: np.ndarray, grid, suavizar: float = 1.0):
    """Degrau de MNDWI atravessando cada linha, em unidades por 100 m.

    Margem de verdade é um degrau: o MNDWI varia de cerca de -0,35 a +0,45 em
    um ou dois pixels, o que dá algo entre 1 e 2 por 100 m. Borda de pluma de
    sedimento é suave: a mesma variação se espalha por centenas de metros e o
    número cai uma ou duas ordens de grandeza.

    É por isso que esta medida discrimina os dois casos **sem depender do
    limiar**, e é a defesa mais direta contra a linha que nasce no meio da
    baía. Devolve um array com um valor por linha.

    O valor vai como atributo ``contraste`` no GPKG de saída, SEMPRE. O corte
    fica por sua conta (ver ``contraste_minimo``), porque margem de mangue
    tem contraste naturalmente mais baixo que praia arenosa, e um corte
    agressivo apagaria linha boa. Meça primeiro, filtre depois.
    """
    from scipy.ndimage import gaussian_filter
    from rasterio.transform import rowcol

    campo = np.asarray(mndwi, dtype="float64")
    buraco = ~np.isfinite(campo)
    if buraco.all() or linhas is None or not len(linhas):
        return np.zeros(0 if linhas is None else len(linhas), dtype="float64")
    preenchido = np.where(buraco, float(np.nanmedian(campo)), campo)
    if suavizar > 0:
        preenchido = gaussian_filter(preenchido, sigma=suavizar)

    gy, gx = np.gradient(preenchido)
    # gradiente em MNDWI por metro -> por 100 m
    magnitude = np.hypot(gx, gy) / float(grid.resolution) * 100.0
    altura, largura = magnitude.shape

    saida = np.zeros(len(linhas), dtype="float64")
    for i, geom in enumerate(linhas.geometry):
        if geom is None or geom.is_empty:
            continue
        coords = np.asarray(geom.coords)
        linha_px, col_px = rowcol(grid.transform, coords[:, 0], coords[:, 1])
        linha_px = np.clip(np.asarray(linha_px, dtype=int), 0, altura - 1)
        col_px = np.clip(np.asarray(col_px, dtype=int), 0, largura - 1)
        amostras = magnitude[linha_px, col_px]
        # mediana: imune ao pedaço da linha que corre sobre buraco de nuvem
        saida[i] = float(np.median(amostras)) if amostras.size else 0.0
    return saida


def extract_waterline(
    mndwi: np.ndarray,
    grid,
    method: str = "otsu",
    index: int = 0,
    min_waterbody_area: float = 2.25e6,
    min_island_area: float = 8.1e5,
    valid: np.ndarray | None = None,
    attributes: dict | None = None,
    reference=None,
    buffer_m: float = 300.0,
    atributos_extra: dict | None = None,
    k: int = 3,
    padronizar: bool = True,
    contraste_minimo: float | None = None,
):
    """Classifica, limpa e vetoriza, em um passo.

    ``method`` aceita ``"otsu"`` (duas classes, comportamento histórico),
    ``"multiotsu"`` e ``"kmeans"``. Os dois últimos passam por
    :func:`classificar`, que rotula os agrupamentos em vez de usar uma
    posição fixa de limiar — veja o cabeçalho do módulo para o motivo.

    ``atributos_extra`` são os demais índices para o ``"kmeans"``, por
    exemplo ``{"ndvi": ..., "ndwi": ...}``, vindos de
    :func:`costa_br.imagery.load_indices`.

    ``contraste_minimo``, em MNDWI por 100 m, descarta linhas de contraste
    baixo — tipicamente borda de pluma de sedimento. O padrão ``None`` NÃO
    filtra: o contraste é só medido e gravado no atributo ``contraste``, para
    você calibrar o corte com o seu dado antes de jogar linha fora.

    Se ``reference`` for informado, o limiar é calculado apenas numa faixa de
    ``buffer_m`` metros em torno dela. NÃO HÁ OPÇÃO UNIVERSALMENTE MELHOR: em
    teste sintético com mata, mancha urbana, lagoas e pluma, o erro mediano da
    linha foi de 17 m sem referência e de 28 a 180 m com faixa, porque
    restringir o histograma muda qual classe domina.

    Devolve ``(linhas, binario, limiares, separabilidade)``.
    """
    band = None
    if reference is not None:
        band = reference_buffer(reference, grid, buffer_m) & np.isfinite(mndwi)
        if band.sum() < 1000:
            logger.warning(
                "faixa de referência com %d pixels válidos; usando a ROI inteira",
                int(band.sum()),
            )
            band = None

    if method == "otsu" and atributos_extra is None:
        # caminho histórico, preservado bit a bit
        thresholds = compute_threshold(mndwi, method=method, index=index, mask=band)
        separability = bimodality(mndwi, thresholds.value)
        water = np.isfinite(mndwi) & (mndwi > thresholds.value)
        # Mesmo aqui monta-se uma Classificacao, para que quem consome o
        # resultado — o observador do pipeline, principalmente — receba
        # SEMPRE o mesmo tipo de objeto, com os mesmos nomes de campo.
        # Nada do que foi calculado acima muda: isto só embrulha.
        finito = np.isfinite(mndwi)
        n_validos = int(finito.sum())
        classificacao = Classificacao(
            agua=water,
            metodo="otsu",
            limiar=float(thresholds.value),
            centroides_mndwi=(
                float(np.nanmean(mndwi[finito & ~water])) if (finito & ~water).any()
                else float("nan"),
                float(np.nanmean(mndwi[water])) if water.any() else float("nan"),
            ),
            ocupacao=(
                (1.0 - water.sum() / n_validos, water.sum() / n_validos)
                if n_validos else (float("nan"), float("nan"))
            ),
            grupos_agua=(1,),
            separabilidade=separability,
            vao=float("nan"),   # duas classes: não há vão a medir
            confiavel=True,
            atributos=("mndwi",),
        )
        thresholds.classificacao = classificacao
    else:
        atributos = {"mndwi": mndwi}
        if atributos_extra:
            atributos.update(atributos_extra)
        if band is not None:
            atributos = {
                nome: np.where(band, valores, np.nan)
                for nome, valores in atributos.items()
            }
            atributos["mndwi"] = np.where(band, mndwi, np.nan)
        classificacao = classificar(
            atributos, metodo=method, k=k, padronizar=padronizar
        )
        if band is not None:
            # a classificação saiu da faixa; aplica o limiar à ROI inteira
            classificacao.agua = np.isfinite(mndwi) & (mndwi > classificacao.limiar)
        water = classificacao.agua
        separability = classificacao.separabilidade
        thresholds = Thresholds(
            method=classificacao.metodo,
            value=classificacao.limiar,
            all_values=tuple(classificacao.centroides_mndwi),
            n_samples=int(np.isfinite(mndwi).sum()),
            classificacao=classificacao,
        )

    water = clean_binary(
        water,
        pixel_area=grid.pixel_area,
        min_waterbody_area=min_waterbody_area,
        min_island_area=min_island_area,
    )

    # A limpeza morfológica altera o binário; para o contorno sub-pixel
    # continuar coerente com ele, o MNDWI é empurrado para o lado certo do
    # limiar onde a limpeza mudou a classe. Isto também é o que reconcilia um
    # agrupamento multi-atributo (cuja fronteira não é um valor de MNDWI) com
    # o contorno, que necessariamente caminha sobre um campo escalar.
    adjusted = np.array(mndwi, dtype="float64", copy=True)
    flipped_to_land = water == False  # noqa: E712
    margin = 0.02
    adjusted = np.where(
        flipped_to_land & np.isfinite(adjusted) & (adjusted > thresholds.value),
        thresholds.value - margin,
        adjusted,
    )
    adjusted = np.where(
        water & np.isfinite(adjusted) & (adjusted <= thresholds.value),
        thresholds.value + margin,
        adjusted,
    )

    lines = subpixel_contours(
        adjusted,
        threshold=thresholds.value,
        transform=grid.transform,
        crs=grid.crs,
        valid=valid,
        attributes=attributes,
    )

    if len(lines):
        lines["contraste"] = contraste_das_linhas(lines, mndwi, grid)
        if contraste_minimo is not None:
            antes = len(lines)
            lines = lines[lines["contraste"] >= contraste_minimo].reset_index(drop=True)
            if len(lines) < antes:
                logger.info(
                    "%d de %d linhas descartadas por contraste abaixo de %.2f",
                    antes - len(lines), antes, contraste_minimo,
                )
    return lines, water, thresholds, separability
