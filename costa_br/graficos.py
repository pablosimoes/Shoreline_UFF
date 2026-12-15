"""Figuras do pipeline.

São funções puras: recebem dado, desenham, não decidem nada e não conhecem o
pipeline. Quem decide o que desenhar é o observador
(:class:`costa_br.interativo.Notebook`). Essa separação é o que permite
testá-las sozinhas e reaproveitá-las em um relatório ou em outro notebook.

Todas aceitam ``ax``; sem ele, criam a própria figura e a exibem.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "CMAP_INDICE",
    "extensao",
    "titulo",
    "plot_cenas_por_ano",
    "plot_mare",
    "plot_galeria",
    "plot_mediana",
    "plot_classificacao",
    "plot_agua",
    "plot_linhas_ano",
    "plot_contraste",
    "plot_todas_as_linhas",
    "mapa_das_linhas",
]


def _cmap(nome: str, bad: str | None = None):
    """``get_cmap`` que funciona nas versões novas e velhas do matplotlib.

    ``bad`` é a cor dos NaN — tipicamente os buracos de nuvem. O matplotlib
    está depreciando ``set_bad`` em favor de ``with_extremes``, então aqui se
    tenta o novo primeiro e cai no antigo quando não existe.
    """
    import matplotlib

    try:
        cmap = matplotlib.colormaps[nome]
    except (AttributeError, KeyError):  # pragma: no cover - matplotlib antigo
        import matplotlib.pyplot as plt

        cmap = plt.get_cmap(nome)
    if bad is None:
        return cmap.copy()
    if hasattr(cmap, "with_extremes"):
        return cmap.with_extremes(bad=bad)
    copia = cmap.copy()  # pragma: no cover - matplotlib antigo
    copia.set_bad(bad)
    return copia


def _mostrar(objeto):
    """``display`` do IPython quando houver; ``print`` quando não houver."""
    try:
        from IPython.display import display
    except ImportError:  # pragma: no cover - fora do notebook
        print(objeto)
    else:
        display(objeto)


#: Azul = água, vermelho = continente, cinza = sem dado. Vale para MNDWI e
#: NDWI; para NDVI o sentido se inverte, e as funções abaixo tratam disso.
CMAP_INDICE = _cmap("RdYlBu", bad="lightgray")


def extensao(grade):
    """``extent`` do matplotlib para uma grade, em coordenadas do CRS."""
    x0, y0 = grade.transform.c, grade.transform.f
    return (
        x0,
        x0 + grade.width * grade.resolution,
        y0 - grade.height * grade.resolution,
        y0,
    )


def titulo(texto: str, escrever=print) -> None:
    escrever("\n" + "=" * 70 + "\n" + texto + "\n" + "=" * 70)


def plot_cenas_por_ano(tagged, mostrar_tabela: bool = True):
    """Cenas encontradas e quantas caíram na janela de maré, por ano."""
    import matplotlib.pyplot as plt

    por_ano = tagged.groupby("year").agg(
        total=("item_id", "size"), na_janela=("in_window", "sum")
    )
    ax = por_ano.plot.bar(figsize=(8, 3), color=["#adb5bd", "#2a9d8f"])
    ax.set_ylabel("cenas")
    ax.set_title("Cenas encontradas e dentro da janela de maré")
    plt.tight_layout()
    plt.show()
    if mostrar_tabela:
        _mostrar(por_ano)
    return por_ano


def plot_mare(tagged, janela):
    """Maré no instante de cada cena, com a janela aceita em destaque."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.2))
    dentro = tagged["in_window"]
    ax.scatter(
        tagged.loc[~dentro, "datetime"], tagged.loc[~dentro, "tide_msl"],
        s=10, c="#adb5bd", label="fora da janela",
    )
    ax.scatter(
        tagged.loc[dentro, "datetime"], tagged.loc[dentro, "tide_msl"],
        s=10, c="#2a9d8f", label="dentro da janela",
    )
    ax.axhspan(*janela, color="#2a9d8f", alpha=0.12)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("maré (m, nível médio)")
    ax.set_title(
        f"Maré no instante de cada cena | janela "
        f"{janela[0]:+.2f} a {janela[1]:+.2f} m"
    )
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_galeria(ano, quadro, rasters_por_id, grade, maximo: int = 12):
    """MNDWI de cada cena do ano, com o motivo do descarte quando houver."""
    import matplotlib.pyplot as plt

    if quadro is None or not len(quadro) or not rasters_por_id:
        return
    registros = quadro.to_dict("records")
    idx = np.unique(
        np.linspace(0, len(registros) - 1, min(maximo, len(registros))).astype(int)
    )
    escolhidas = [registros[i] for i in idx]
    n = len(escolhidas)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.2 * rows), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, info in zip(axs.ravel(), escolhidas):
        raster = rasters_por_id.get(info["item_id"])
        if raster is None:
            continue
        ax.imshow(
            raster.mndwi, cmap=CMAP_INDICE, vmin=-1, vmax=1, extent=extensao(grade)
        )
        cor = "k" if info["usada"] else "#d62828"
        ax.set_title(
            f"{info['data']:%Y-%m-%d}  maré {info['mare']:+.2f}\n"
            f"inutilizável {100 * info['inutil']:.0f}%"
            + ("" if info["usada"] else "  DESCARTADA"),
            fontsize=8, color=cor,
        )
    fig.suptitle(
        f"{ano}: MNDWI por cena (azul = água, vermelho = continente, "
        "cinza = sem dado)", y=1.0,
    )
    plt.tight_layout()
    plt.show()


def plot_mediana(comp, grade):
    """MNDWI mediano do ano e número de observações válidas por pixel."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    im = axs[0].imshow(
        comp.mndwi, cmap=CMAP_INDICE, vmin=-1, vmax=1, extent=extensao(grade)
    )
    axs[0].set_title(f"{comp.year}: MNDWI mediano ({comp.n_scenes} cenas)")
    plt.colorbar(im, ax=axs[0], fraction=0.046)
    im = axs[1].imshow(comp.count, cmap="viridis", extent=extensao(grade))
    axs[1].set_title("observações válidas por pixel")
    plt.colorbar(im, ax=axs[1], fraction=0.046)
    plt.tight_layout()
    plt.show()


def plot_classificacao(comp, classificacao):
    """Histograma do MNDWI com os centroides e a partição escolhida.

    Esta é a figura de diagnóstico mais importante do fluxo novo: ela mostra
    se o corte caiu no contato com o continente ou se escorregou para dentro
    do corpo d'água. As barras verticais são os centroides dos agrupamentos;
    a linha vermelha é o limiar efetivo.
    """
    import matplotlib.pyplot as plt

    valores = comp.mndwi[np.isfinite(comp.mndwi)]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(valores, bins=120, color="#457b9d")
    for i, centro in enumerate(classificacao.centroides_mndwi):
        if not np.isfinite(centro):
            continue
        agua = i in classificacao.grupos_agua
        ax.axvline(
            centro, color="#1d3557" if agua else "#8d6e3a",
            lw=1.2, ls="--",
            label=("água" if agua else "continente") if i < 2 else None,
        )
    ax.axvline(
        classificacao.limiar, color="#d62828", lw=2.2,
        label=f"limiar = {classificacao.limiar:+.3f}",
    )
    ax.set_xlabel("MNDWI")
    ax.set_ylabel("pixels")
    estado = "" if classificacao.confiavel else "  [NÃO CONFIÁVEL]"
    # o Otsu de duas classes não tem vão a medir: fica NaN, e NaN no título fica feio
    vao = (
        f" | vão {classificacao.vao:.3f}"
        if np.isfinite(classificacao.vao) else ""
    )
    ax.set_title(
        f"{comp.year}: {classificacao.metodo} | separabilidade "
        f"{classificacao.separabilidade:.2f}{vao}{estado}",
        color="k" if classificacao.confiavel else "#d62828",
    )
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
    if not classificacao.confiavel:
        print(f"  motivo: {classificacao.motivo}")


def plot_agua(comp, agua, grade):
    """Máscara de massa d'água depois da limpeza morfológica."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    img = np.where(np.isfinite(comp.mndwi), np.asarray(agua, dtype=float), np.nan)
    cmap = _cmap("Blues", bad="lightgray")
    ax.imshow(img, cmap=cmap, vmin=0, vmax=1.4, extent=extensao(grade))
    ax.set_title(
        f"{comp.year}: massa d'água em azul, continente em branco\n"
        "(lama e água turva contam como água)", fontsize=10,
    )
    plt.tight_layout()
    plt.show()


def plot_linhas_ano(comp, linhas, grade):
    """Linha de costa do ano sobre o MNDWI mediano."""
    import matplotlib.pyplot as plt

    ext = extensao(grade)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(comp.mndwi, cmap=CMAP_INDICE, vmin=-1, vmax=1, extent=ext)
    if len(linhas):
        linhas.plot(ax=ax, color="k", linewidth=1.3)
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_title(
        f"{comp.year}: linha de costa ({linhas.length.sum() / 1000:.1f} km)"
        if len(linhas) else f"{comp.year}: nenhuma linha"
    )
    plt.tight_layout()
    plt.show()


def plot_contraste(linhas, corte: float | None = None):
    """Distribuição do contraste das linhas, para calibrar o corte.

    Margem de verdade e borda de pluma de sedimento separam-se por uma ou
    duas ordens de grandeza nesta medida. Se o histograma for claramente
    bimodal, o vale entre as modas é o corte a usar em ``contraste_minimo``.
    """
    import matplotlib.pyplot as plt

    if linhas is None or not len(linhas) or "contraste" not in linhas:
        return
    valores = np.asarray(linhas["contraste"], dtype=float)
    valores = valores[np.isfinite(valores) & (valores > 0)]
    if valores.size < 3:
        return
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.hist(valores, bins=np.logspace(np.log10(valores.min()),
                                      np.log10(valores.max()), 40),
            color="#2a9d8f")
    ax.set_xscale("log")
    if corte is not None:
        ax.axvline(corte, color="#d62828", lw=2, label=f"corte = {corte:.2f}")
        ax.legend(fontsize=8)
    ax.set_xlabel("contraste atravessando a linha (MNDWI por 100 m)")
    ax.set_ylabel("linhas")
    ax.set_title("Contraste das linhas: pluma à esquerda, margem à direita")
    plt.tight_layout()
    plt.show()


def plot_todas_as_linhas(todas, ultima_composicao, grade):
    """Todas as linhas anuais sobre o último MNDWI, uma cor por ano."""
    import matplotlib.pyplot as plt

    ext = extensao(grade)
    anos = sorted(todas["year"].unique())
    cmap = _cmap("viridis")
    fig, ax = plt.subplots(figsize=(7, 6))
    if ultima_composicao is not None:
        ax.imshow(
            ultima_composicao.mndwi, cmap="gray", vmin=-1, vmax=1,
            extent=ext, alpha=0.5,
        )
    for i, ano in enumerate(anos):
        todas[todas["year"] == ano].plot(
            ax=ax, color=cmap(i / max(1, len(anos) - 1)),
            linewidth=1.4, label=str(ano),
        )
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.legend(title="ano", fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_title("Linhas de costa de todos os anos")
    plt.tight_layout()
    plt.show()


def mapa_das_linhas(todas, zoom: int = 13):
    """Mapa interativo (ipyleaflet) com uma camada por ano sobre satélite."""
    import json

    from ipyleaflet import GeoJSON, LayersControl, Map, basemap_to_tiles, basemaps
    from matplotlib.colors import to_hex

    g = todas.to_crs(4326)
    anos = sorted(g["year"].unique())
    cmap = _cmap("viridis")
    cor = {a: to_hex(cmap(i / max(1, len(anos) - 1))) for i, a in enumerate(anos)}
    minx, miny, maxx, maxy = g.total_bounds
    mapa = Map(
        center=((miny + maxy) / 2, (minx + maxx) / 2),
        zoom=zoom, scroll_wheel_zoom=True,
    )
    mapa.add_layer(basemap_to_tiles(basemaps.Esri.WorldImagery))
    colunas = ["year", "geometry"] + (
        ["contraste"] if "contraste" in g.columns else []
    )
    for ano in anos:
        sub = g[g["year"] == ano][colunas]
        mapa.add_layer(
            GeoJSON(
                data=json.loads(sub.to_json()), name=str(ano),
                style={"color": cor[ano], "weight": 2},
            )
        )
    mapa.add_control(LayersControl(position="topright"))
    return mapa
