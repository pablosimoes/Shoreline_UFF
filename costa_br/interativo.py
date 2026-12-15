"""Uso interativo em notebook: desenhar a área, escolher as entradas, rodar.

Substitui o notebook ``costa_br_interativo.ipynb``, que carregava uma cópia
inteira do pipeline dentro das próprias células. Aqui não há cópia: este
módulo só monta a interface e passa um observador para
:func:`costa_br.pipeline.run`.

Uso mais curto possível::

    from costa_br import interativo
    painel = interativo.painel()

Desenhe o retângulo no mapa, ajuste o que quiser nas abas, clique em
**Rodar**. O resultado fica em ``painel.resultado``.

Sem interface, em script ou em sessão sem widget::

    from costa_br import interativo
    r = interativo.rodar(
        bbox=(-38.42, -12.99, -38.30, -12.90),
        ano_inicial=2010, ano_final=2015,
        nome="salvador", saidas="progresso",
    )

``saidas`` controla o que aparece enquanto roda:

==============  =====================================================
``"tudo"``      toda figura de toda etapa, inclusive a galeria por cena
``"mapa"``      só o mapa final e o resumo anual
``"progresso"`` uma linha de texto por etapa, sem figura (padrão)
``"nada"``      silêncio; devolve o resultado e pronto
==============  =====================================================

Também aceita um :class:`Saidas` montado à mão, para ligar só o que
interessa.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

from .observador import Observador, Silencioso, Texto

__all__ = [
    "Saidas",
    "Notebook",
    "Area",
    "Painel",
    "PainelExportar",
    "painel_exportar",
    "encontrar_modelos_mare",
    "seletor_area",
    "painel",
    "rodar",
]

#: Modelos de maré que o formulário oferece. Qualquer nome aceito pelo pyTMD
#: funciona; estes são só os comuns no litoral brasileiro.
MODELOS_MARE = ("EOT20", "FES2022", "GOT4.10", "TPXO9-atlas-v5")


# ---------------------------------------------------------------------------
# O que mostrar
# ---------------------------------------------------------------------------


@dataclass
class Saidas:
    """Liga e desliga cada figura do acompanhamento."""

    texto: bool = True
    cenas: bool = False
    mare: bool = False
    galeria: bool = False
    mediana: bool = False
    classificacao: bool = False
    agua: bool = False
    linhas_ano: bool = False
    contraste: bool = False
    mapa: bool = True
    resumo: bool = True

    @classmethod
    def tudo(cls) -> "Saidas":
        return cls(**{c.name: True for c in fields(cls)})

    @classmethod
    def so_mapa(cls) -> "Saidas":
        return cls(texto=False, mapa=True, resumo=True)

    @classmethod
    def progresso(cls) -> "Saidas":
        return cls(texto=True, mapa=False, resumo=True)

    @classmethod
    def nada(cls) -> "Saidas":
        return cls(**{c.name: False for c in fields(cls)})

    @classmethod
    def de(cls, valor) -> "Saidas":
        """Aceita ``Saidas``, ``dict``, ``None`` ou um dos nomes-atalho."""
        if valor is None:
            return cls.progresso()
        if isinstance(valor, cls):
            return valor
        if isinstance(valor, dict):
            return cls(**valor)
        atalhos = {
            "tudo": cls.tudo,
            "mapa": cls.so_mapa,
            "so_mapa": cls.so_mapa,
            "progresso": cls.progresso,
            "nada": cls.nada,
            "silencio": cls.nada,
        }
        chave = str(valor).strip().lower()
        if chave not in atalhos:
            raise ValueError(
                f"saidas={valor!r} desconhecido; use "
                f"{sorted(atalhos)} ou um objeto Saidas"
            )
        return atalhos[chave]()

    @property
    def alguma_figura(self) -> bool:
        return any(
            getattr(self, c.name)
            for c in fields(self)
            if c.name not in ("texto", "resumo")
        )


class Notebook(Observador):
    """Observador que desenha as figuras conforme os eventos chegam.

    Só mora aqui, e não em :mod:`costa_br.observador`, porque depende de
    matplotlib e de IPython — e o pipeline não deve depender de nenhum dos
    dois para rodar em script.
    """

    def __init__(self, saidas=None, max_galeria: int = 12, escrever=print) -> None:
        self.saidas = Saidas.de(saidas)
        self.max_galeria = max_galeria
        self.escrever = escrever
        self._texto = Texto(escrever=escrever) if self.saidas.texto else Silencioso()
        self.mapa = None

    # -- delega o texto ao observador de texto --------------------------
    def inicio(self, config, largura_km, altura_km):
        from . import graficos

        if self.saidas.texto:
            graficos.titulo(
                f"{config.name}: {largura_km:.1f} x {altura_km:.1f} km | "
                f"{config.year_start}-{config.year_end} | catálogo {config.backend}",
                self.escrever,
            )

    def catalogo(self, cenas):
        self._texto.catalogo(cenas)

    def mare(self, tagged, stats, regime):
        self._texto.mare(tagged, stats, regime)

    def janela(self, tagged, janela):
        # As duas figuras moram aqui, e não no evento 'mare', porque as duas
        # precisam da coluna 'in_window' — e quem a cria é o select_scenes,
        # que roda DEPOIS do diagnóstico de maré. Pendurar o gráfico de cenas
        # no evento anterior dava KeyError: Label(s) ['in_window'] do not exist.
        from . import graficos

        self._texto.janela(tagged, janela)
        if self.saidas.cenas:
            graficos.titulo("Cenas por ano", self.escrever)
            graficos.plot_cenas_por_ano(tagged)
        if self.saidas.mare:
            graficos.titulo("Maré das cenas", self.escrever)
            graficos.plot_mare(tagged, janela)

    def grade(self, grade):
        self._texto.grade(grade)

    def ano_inicio(self, ano, n_cenas):
        self._texto.ano_inicio(ano, n_cenas)

    def ano_cenas(self, ano, quadro, rasters_por_id, grade):
        from . import graficos

        self._texto.ano_cenas(ano, quadro, rasters_por_id, grade)
        if self.saidas.galeria:
            if not rasters_por_id:
                self.escrever(
                    "  (galeria pedida mas os rasters não foram guardados; "
                    "rode com guardar_rasters=True)"
                )
            else:
                graficos.plot_galeria(
                    ano, quadro, rasters_por_id, grade, self.max_galeria
                )

    def ano_mediana(self, ano, comp, grade):
        from . import graficos

        if self.saidas.mediana:
            graficos.plot_mediana(comp, grade)

    def ano_limiar(self, ano, comp, classificacao):
        from . import graficos

        self._texto.ano_limiar(ano, comp, classificacao)
        if self.saidas.classificacao and hasattr(classificacao, "centroides_mndwi"):
            graficos.plot_classificacao(comp, classificacao)

    def ano_agua(self, ano, comp, agua, grade):
        from . import graficos

        if self.saidas.agua:
            graficos.plot_agua(comp, agua, grade)

    def ano_linhas(self, ano, comp, linhas, grade, descartadas):
        from . import graficos

        self._texto.ano_linhas(ano, comp, linhas, grade, descartadas)
        if self.saidas.linhas_ano:
            graficos.plot_linhas_ano(comp, linhas, grade)

    def aviso(self, texto):
        if self.saidas.texto:
            self.escrever(f"  AVISO: {texto}")

    def final(self, resultado, grade, ultima_composicao):
        from . import graficos

        linhas = resultado.shorelines
        if self.saidas.resumo and resultado.per_year:
            graficos.titulo("Resumo anual", self.escrever)
            graficos._mostrar(resultado.resumo)
            ruins = resultado.anos_nao_confiaveis
            if ruins:
                self.escrever(
                    f"\nATENÇÃO: anos com rotulagem não confiável: {ruins}\n"
                    "Esses anos NÃO entram em run_rates por padrão."
                )
        if linhas is None or not len(linhas):
            self.escrever("nenhuma linha gerada; veja os avisos acima")
            return
        if self.saidas.contraste:
            graficos.titulo("Contraste das linhas", self.escrever)
            graficos.plot_contraste(linhas, resultado.config.contraste_minimo)
        if self.saidas.mapa:
            graficos.titulo("Linhas de costa", self.escrever)
            graficos.plot_todas_as_linhas(linhas, ultima_composicao, grade)
            try:
                self.mapa = graficos.mapa_das_linhas(linhas)
                graficos._mostrar(self.mapa)
            except ImportError:
                self.escrever(
                    "(ipyleaflet não instalado; mapa interativo não exibido)"
                )


# ---------------------------------------------------------------------------
# Modelos de maré
# ---------------------------------------------------------------------------


def encontrar_modelos_mare(
    pasta: str | os.PathLike | None = None, modelo: str = "EOT20"
) -> tuple[Path | None, str]:
    """Localiza a pasta dos modelos de maré e confere se o modelo está lá.

    Procura, nesta ordem: o caminho informado, a variável de ambiente
    ``COSTA_BR_TIDE_DIR``, uma pasta ``tide_models`` no diretório atual ou em
    qualquer diretório acima dele, e por fim ao lado do pacote.

    O caminho é resolvido para ABSOLUTO. Isso importa: o notebook antigo
    usava ``"tide_models"`` relativo, que só funciona com o diretório de
    trabalho certo — e como pacote importável, chamado de outro lugar, isso
    quebrava lá dentro do pyTMD com uma mensagem difícil de ler.

    Devolve ``(caminho, recado)``. ``caminho`` é ``None`` quando nada foi
    encontrado; ``recado`` sempre explica o que houve.

    A estrutura esperada é a do pyTMD, com uma pasta por modelo::

        tide_models/
          EOT20/ocean_tides/*.nc
          fes2022b/ocean_tide_20241025/*.nc
    """
    candidatos: list[Path] = []
    if pasta:
        candidatos.append(Path(pasta).expanduser())
    if os.environ.get("COSTA_BR_TIDE_DIR"):
        candidatos.append(Path(os.environ["COSTA_BR_TIDE_DIR"]).expanduser())
    atual = Path.cwd().resolve()
    candidatos.extend(p / "tide_models" for p in [atual, *atual.parents])
    candidatos.append(Path(__file__).resolve().parent.parent / "tide_models")

    for caminho in candidatos:
        if not caminho.is_dir():
            continue
        alvo = modelo.lower().replace("-", "").replace(".", "")
        achou = [
            sub
            for sub in caminho.iterdir()
            if sub.is_dir() and sub.name.lower().replace("-", "").replace(".", "").startswith(alvo[:4])
        ]
        if achou:
            return caminho.resolve(), f"modelos em {caminho.resolve()} ({achou[0].name})"
        return (
            caminho.resolve(),
            f"AVISO: {caminho.resolve()} existe mas não tem subpasta de "
            f"{modelo}; subpastas vistas: "
            f"{sorted(p.name for p in caminho.iterdir() if p.is_dir())[:6]}",
        )

    return None, (
        "pasta de modelos de maré não encontrada. Informe o caminho no campo "
        "'pasta dos modelos', ou defina a variável de ambiente "
        "COSTA_BR_TIDE_DIR apontando para a pasta que contém EOT20/."
    )


# ---------------------------------------------------------------------------
# Seleção da área
# ---------------------------------------------------------------------------


class Area:
    """Mapa com a ferramenta de retângulo; guarda o bbox desenhado."""

    def __init__(self, centro=(-14.0, -39.0), zoom: int = 5, bbox=None) -> None:
        self.bbox = tuple(bbox) if bbox else None
        self.mapa = None
        self._construir(centro, zoom)

    def _construir(self, centro, zoom):
        try:
            from ipyleaflet import DrawControl, Map, basemap_to_tiles, basemaps
        except ImportError:
            return
        self.mapa = Map(center=centro, zoom=zoom, scroll_wheel_zoom=True)
        self.mapa.add_layer(basemap_to_tiles(basemaps.Esri.WorldImagery))
        desenho = DrawControl(
            rectangle={"shapeOptions": {"color": "#e63946", "fillOpacity": 0.1}},
            polygon={}, polyline={}, circle={}, marker={}, circlemarker={},
        )

        def ao_desenhar(target, action, geo_json):
            if action != "created":
                return
            pontos = geo_json["geometry"]["coordinates"][0]
            xs = [p[0] for p in pontos]
            ys = [p[1] for p in pontos]
            self.bbox = (min(xs), min(ys), max(xs), max(ys))
            print(
                "área escolhida (oeste, sul, leste, norte):",
                tuple(round(v, 4) for v in self.bbox),
            )

        desenho.on_draw(ao_desenhar)
        self.mapa.add_control(desenho)

    def _ipython_display_(self):  # pragma: no cover - interface
        from IPython.display import display

        if self.mapa is None:
            print(
                "ipyleaflet não instalado. Informe o bbox à mão:\n"
                "    area.bbox = (oeste, sul, leste, norte)"
            )
            return
        display(self.mapa)


def seletor_area(centro=(-14.0, -39.0), zoom: int = 5, bbox=None) -> Area:
    """Mapa para desenhar a área de trabalho. Use o botão de retângulo.

    Dica: áreas de até uns 20 km de costa. A maré é calculada só no centro
    da área, então um retângulo muito grande mistura regimes diferentes.
    """
    return Area(centro=centro, zoom=zoom, bbox=bbox)


# ---------------------------------------------------------------------------
# Rodar
# ---------------------------------------------------------------------------


def rodar(
    bbox,
    ano_inicial: int,
    ano_final: int,
    nome: str = "area",
    *,
    saidas=None,
    max_galeria: int = 12,
    backend: str = "mpc",
    resolucao: float = 30.0,
    modelo_mare: str = "EOT20",
    pasta_mare=None,
    fracao_mare: float | None = None,
    max_cloud_roi: float = 0.40,
    metodo: str = "multiotsu",
    k: int = 3,
    indices=("mndwi",),
    padronizar: bool = True,
    contraste_minimo: float | None = None,
    selecao: str = "median",
    pasta_saida: str | None = None,
    **extras,
):
    """Monta a :class:`~costa_br.pipeline.Config` e roda, mostrando ``saidas``.

    É a porta de entrada para quem não quer saber de ``Config``. Todo
    parâmetro tem padrão razoável; o único obrigatório é a área e o período.

    Devolve o :class:`~costa_br.pipeline.Result`. Com ``saidas="mapa"`` ou
    ``"tudo"``, o mapa interativo também fica em ``resultado.mapa``.
    """
    from .pipeline import Config, run

    if bbox is None:
        raise ValueError(
            "nenhuma área definida: desenhe o retângulo no mapa de "
            "seletor_area(), ou passe bbox=(oeste, sul, leste, norte)"
        )

    caminho_mare, recado = encontrar_modelos_mare(pasta_mare, modelo_mare)
    saidas_obj = Saidas.de(saidas)
    if saidas_obj.texto:
        print(recado)
    if caminho_mare is None:
        raise FileNotFoundError(recado)

    if metodo == "kmeans":
        indices = tuple(dict.fromkeys(("mndwi", *indices, "ndvi")))

    cfg = Config(
        name=nome,
        bbox=tuple(bbox),
        year_start=int(ano_inicial),
        year_end=int(ano_final),
        backend=backend,
        resolution=float(resolucao),
        tide_model=modelo_mare,
        tide_directory=str(caminho_mare),
        tide_central_fraction=fracao_mare,
        max_cloud_roi=float(max_cloud_roi),
        threshold_method=metodo,
        threshold_k=int(k),
        indices=tuple(indices),
        padronizar=bool(padronizar),
        contraste_minimo=contraste_minimo,
        selection=selecao,
        guardar_rasters=saidas_obj.galeria,
        output_dir=pasta_saida or f"saida/{nome}",
        **extras,
    )

    if saidas_obj.alguma_figura or saidas_obj.texto or saidas_obj.resumo:
        obs = Notebook(saidas_obj, max_galeria=max_galeria)
    else:
        obs = Silencioso()

    resultado = run(cfg, observador=obs)
    resultado.mapa = getattr(obs, "mapa", None)
    return resultado


# ---------------------------------------------------------------------------
# Formulário
# ---------------------------------------------------------------------------


class Painel:
    """Mapa, formulário e botão. ``painel.resultado`` depois de rodar."""

    def __init__(self, **padroes) -> None:
        self.resultado = None
        self.exportador = None
        self.area = seletor_area(bbox=padroes.pop("bbox", None))
        self._padroes = padroes
        self._montar()

    # -- construção -----------------------------------------------------
    def _montar(self):
        try:
            import ipywidgets as W
        except ImportError:
            self.caixa = None
            return
        p = self._padroes
        largura = W.Layout(width="330px")
        estilo = {"description_width": "150px"}

        def num(cls, desc, valor, **kw):
            return cls(value=valor, description=desc, layout=largura,
                       style=estilo, **kw)

        self.w_nome = num(W.Text, "nome da área", p.get("nome", "minha_area"))
        self.w_ini = num(W.BoundedIntText, "ano inicial",
                         p.get("ano_inicial", 2010), min=1984, max=2030)
        self.w_fim = num(W.BoundedIntText, "ano final",
                         p.get("ano_final", 2015), min=1984, max=2030)
        self.w_backend = W.Dropdown(
            options=[("Microsoft Planetary Computer", "mpc"), ("INPE", "inpe")],
            value=p.get("backend", "mpc"), description="catálogo",
            layout=largura, style=estilo,
        )
        self.w_res = W.Dropdown(
            options=[("30 m (nativa)", 30.0), ("15 m (reamostrada)", 15.0)],
            value=p.get("resolucao", 30.0), description="resolução",
            layout=largura, style=estilo,
        )
        self.w_nuvem = W.FloatSlider(
            value=p.get("max_cloud_roi", 0.40), min=0.05, max=0.95, step=0.05,
            description="máx. da ROI inutilizável", layout=largura, style=estilo,
            readout_format=".0%",
        )
        self.w_selecao = W.Dropdown(
            options=[("mediana anual (recomendado)", "median"),
                     ("uma cena por ano, melhor maré", "best_tide")],
            value=p.get("selecao", "median"), description="seleção de cenas",
            layout=largura, style=estilo,
        )

        detectada, recado = encontrar_modelos_mare(
            p.get("pasta_mare"), p.get("modelo_mare", "EOT20")
        )
        self.w_modelo = W.Dropdown(
            options=list(MODELOS_MARE), value=p.get("modelo_mare", "EOT20"),
            description="modelo de maré", layout=largura, style=estilo,
        )
        self.w_pasta = W.Text(
            value=str(detectada) if detectada else "",
            description="pasta dos modelos",
            placeholder="pasta que contém EOT20/",
            layout=W.Layout(width="520px"), style=estilo,
        )
        self.w_recado = W.HTML(f"<small>{recado}</small>")
        self.w_fracao = W.Dropdown(
            options=[("automática (pelo regime do sítio)", None),
                     ("1,00 — toda a faixa", 1.0),
                     ("0,50 — metade central", 0.5),
                     ("0,25 — quarto central", 0.25)],
            value=p.get("fracao_mare"), description="fração da janela",
            layout=largura, style=estilo,
        )

        self.w_metodo = W.Dropdown(
            options=[("multi-Otsu com rotulagem (recomendado)", "multiotsu"),
                     ("k-médias multi-atributo", "kmeans"),
                     ("Otsu 2 classes (histórico)", "otsu")],
            value=p.get("metodo", "multiotsu"), description="classificação",
            layout=largura, style=estilo,
        )
        self.w_k = W.IntSlider(
            value=p.get("k", 3), min=2, max=6, description="classes (k)",
            layout=largura, style=estilo,
        )
        self.w_indices = W.SelectMultiple(
            options=["mndwi", "ndvi", "ndwi"],
            value=tuple(p.get("indices", ("mndwi",))),
            description="índices", layout=W.Layout(width="330px", height="80px"),
            style=estilo,
        )
        self.w_padronizar = W.Checkbox(
            value=p.get("padronizar", True), description="padronizar (z-score)",
            indent=False,
        )
        self.w_contraste = W.FloatText(
            value=p.get("contraste_minimo") or 0.0,
            description="contraste mínimo", layout=largura, style=estilo,
        )
        self.w_contraste_nota = W.HTML(
            "<small>0 = não filtra, só mede e grava no atributo "
            "<code>contraste</code>. Calibre antes de ligar.</small>"
        )

        self.w_saidas = W.Dropdown(
            options=[("tudo — toda figura de toda etapa", "tudo"),
                     ("só o mapa final e o resumo", "mapa"),
                     ("progresso em texto", "progresso"),
                     ("nada", "nada")],
            value=p.get("saidas", "progresso"), description="mostrar",
            layout=largura, style=estilo,
        )
        self.w_galeria = W.IntSlider(
            value=p.get("max_galeria", 12), min=1, max=40,
            description="cenas na galeria", layout=largura, style=estilo,
        )

        self.botao = W.Button(
            description="Rodar", button_style="success",
            icon="play", layout=W.Layout(width="160px"),
        )
        self.botao.on_click(self._ao_clicar)
        self.saida = W.Output()

        abas = W.Tab()
        abas.children = [
            W.VBox([self.w_nome, self.w_ini, self.w_fim, self.w_backend,
                    self.w_res, self.w_nuvem, self.w_selecao]),
            W.VBox([self.w_modelo, self.w_pasta, self.w_recado, self.w_fracao]),
            W.VBox([self.w_metodo, self.w_k, self.w_indices, self.w_padronizar,
                    self.w_contraste, self.w_contraste_nota]),
            W.VBox([self.w_saidas, self.w_galeria]),
        ]
        for i, nome in enumerate(["Área e período", "Maré", "Classificação", "Saídas"]):
            abas.set_title(i, nome)

        self.caixa = W.VBox([
            W.HTML("<b>1.</b> desenhe o retângulo no mapa &nbsp;·&nbsp; "
                   "<b>2.</b> ajuste as abas &nbsp;·&nbsp; <b>3.</b> Rodar"),
            self.area.mapa if self.area.mapa is not None else W.HTML(
                "<i>ipyleaflet não instalado: use "
                "<code>painel.area.bbox = (oeste, sul, leste, norte)</code></i>"
            ),
            abas, self.botao, self.saida,
        ])

    # -- execução --------------------------------------------------------
    def _ao_clicar(self, _botao):
        self.saida.clear_output(wait=True)
        self.botao.disabled = True
        self.botao.description = "rodando..."
        try:
            with self.saida:
                try:
                    self.resultado = self.executar()
                except Exception as exc:  # noqa: BLE001 - mostra ao usuário
                    print(f"ERRO: {type(exc).__name__}: {exc}")
                    raise
                else:
                    self._mostrar_exportador()
        finally:
            self.botao.disabled = False
            self.botao.description = "Rodar"

    def _mostrar_exportador(self):
        """Depois de uma rodada boa, oferece o salvamento ali mesmo."""
        linhas = getattr(self.resultado, "shorelines", None)
        if linhas is None or not len(linhas):
            return
        try:
            from IPython.display import display

            self.exportador = PainelExportar(self.resultado)
            if self.exportador.caixa is not None:
                print()
                display(self.exportador.caixa)
        except Exception as exc:  # noqa: BLE001 - não pode derrubar a rodada
            print(f"(painel de exportação indisponível: {exc})")

    def executar(self):
        """Roda com o que está no formulário. Também serve sem o botão."""
        contraste = float(self.w_contraste.value)
        return rodar(
            bbox=self.area.bbox,
            ano_inicial=self.w_ini.value,
            ano_final=self.w_fim.value,
            nome=self.w_nome.value,
            saidas=self.w_saidas.value,
            max_galeria=self.w_galeria.value,
            backend=self.w_backend.value,
            resolucao=self.w_res.value,
            modelo_mare=self.w_modelo.value,
            pasta_mare=self.w_pasta.value or None,
            fracao_mare=self.w_fracao.value,
            max_cloud_roi=self.w_nuvem.value,
            metodo=self.w_metodo.value,
            k=self.w_k.value,
            indices=tuple(self.w_indices.value) or ("mndwi",),
            padronizar=self.w_padronizar.value,
            contraste_minimo=contraste if contraste > 0 else None,
            selecao=self.w_selecao.value,
        )

    def _ipython_display_(self):  # pragma: no cover - interface
        from IPython.display import display

        if self.caixa is None:
            print(
                "ipywidgets não instalado. Use a função direta:\n"
                "    from costa_br import interativo\n"
                "    r = interativo.rodar(bbox=(...), ano_inicial=2010, "
                "ano_final=2015)"
            )
            return
        display(self.caixa)


class PainelExportar:
    """Botões para salvar o resultado numa pasta escolhida pelo usuário.

    O pipeline já grava em ``saida/<nome>/``, dentro do projeto. Isto é para
    a outra necessidade: levar o resultado para onde ele vai ser usado, no
    formato que o destino pede.
    """

    def __init__(self, resultado, pasta_inicial=None) -> None:
        self.resultado = resultado
        self.ultima_pasta = None
        self.arquivos = []
        inicio = Path(pasta_inicial) if pasta_inicial else _pasta_padrao()
        self._montar(inicio)

    def _montar(self, inicio: Path):
        try:
            import ipywidgets as W
        except ImportError:
            self.caixa = None
            return
        estilo = {"description_width": "110px"}

        self.w_pasta = W.Text(
            value=str(inicio), description="pasta",
            layout=W.Layout(width="560px"), style=estilo,
        )
        self.b_escolher = W.Button(
            description="Escolher pasta...", icon="folder-open",
            layout=W.Layout(width="190px"),
        )
        self.b_escolher.on_click(self._ao_escolher)

        self.w_formatos = W.SelectMultiple(
            options=[("GeoPackage (.gpkg) — recomendado", "gpkg"),
                     ("Shapefile (.shp)", "shp"),
                     ("GeoJSON (.geojson)", "geojson"),
                     ("KML (Google Earth)", "kml"),
                     ("CSV com WKT", "csv")],
            value=("gpkg",), description="formatos",
            layout=W.Layout(width="400px", height="110px"), style=estilo,
        )
        self.w_conteudo = W.SelectMultiple(
            options=[("linhas de costa", "linhas"),
                     ("tabela de cenas", "cenas"),
                     ("resumo anual", "resumo"),
                     ("avisos", "avisos"),
                     ("configuração da rodada", "config"),
                     ("mapa interativo (.html)", "mapa")],
            value=("linhas", "cenas", "resumo", "avisos", "config"),
            description="incluir",
            layout=W.Layout(width="400px", height="130px"), style=estilo,
        )
        self.w_prefixo = W.Text(
            value=getattr(self.resultado.config, "name", "costa_br"),
            description="prefixo", layout=W.Layout(width="330px"), style=estilo,
        )

        self.b_salvar = W.Button(
            description="Salvar", button_style="success",
            icon="download", layout=W.Layout(width="150px"),
        )
        self.b_salvar.on_click(self._ao_salvar)
        self.b_abrir = W.Button(
            description="Abrir pasta", icon="external-link",
            layout=W.Layout(width="150px"), disabled=True,
        )
        self.b_abrir.on_click(self._ao_abrir)
        self.saida = W.Output()

        self.caixa = W.VBox([
            W.HTML("<b>Salvar resultados</b>"),
            W.HBox([self.w_pasta, self.b_escolher]),
            W.HBox([self.w_formatos, self.w_conteudo]),
            self.w_prefixo,
            W.HBox([self.b_salvar, self.b_abrir]),
            self.saida,
        ])

    # -- ações -----------------------------------------------------------
    def _ao_escolher(self, _b):
        from .exportar import escolher_pasta

        with self.saida:
            atual = self.w_pasta.value or str(Path.home())
            escolhida = escolher_pasta(atual)
            if escolhida is None:
                print(
                    "O seletor de pastas não abriu. Isso é esperado em Jupyter "
                    "remoto, ou sem tkinter. Digite o caminho no campo acima."
                )
                return
            self.w_pasta.value = str(escolhida)

    def _ao_salvar(self, _b):
        self.saida.clear_output(wait=True)
        self.b_salvar.disabled = True
        self.b_salvar.description = "salvando..."
        try:
            with self.saida:
                self.arquivos, avisos = self.salvar()
                for caminho in self.arquivos:
                    tamanho = caminho.stat().st_size
                    unidade = f"{tamanho / 1024:.0f} KB" if tamanho >= 1024 else f"{tamanho} B"
                    print(f"  gravado  {caminho.name:38} {unidade:>9}")
                for aviso in avisos:
                    print(f"  AVISO    {aviso}")
                if self.arquivos:
                    print(f"\n{len(self.arquivos)} arquivo(s) em {self.ultima_pasta}")
                    self.b_abrir.disabled = False
                else:
                    print("nada foi gravado; veja os avisos acima")
        except Exception as exc:  # noqa: BLE001 - mostra ao usuário
            with self.saida:
                print(f"ERRO: {type(exc).__name__}: {exc}")
        finally:
            self.b_salvar.disabled = False
            self.b_salvar.description = "Salvar"

    def _ao_abrir(self, _b):
        from .exportar import abrir_pasta

        with self.saida:
            if not abrir_pasta(self.ultima_pasta):
                print(f"não consegui abrir; o caminho é {self.ultima_pasta}")

    def salvar(self):
        """Grava com o que está no formulário. Também serve sem os botões."""
        from .exportar import exportar

        pasta = (self.w_pasta.value or "").strip()
        if not pasta:
            raise ValueError("informe a pasta de destino")
        formatos = tuple(self.w_formatos.value) or ("gpkg",)
        incluir = tuple(self.w_conteudo.value)
        if not incluir:
            raise ValueError("escolha ao menos um item em 'incluir'")
        self.ultima_pasta = Path(pasta).expanduser()
        return exportar(
            self.resultado, self.ultima_pasta,
            formatos=formatos, incluir=incluir,
            prefixo=self.w_prefixo.value or None,
        )

    def _ipython_display_(self):  # pragma: no cover - interface
        from IPython.display import display

        if self.caixa is None:
            print(
                "ipywidgets não instalado. Use a função direta:\n"
                "    from costa_br.exportar import exportar\n"
                "    exportar(resultado, r'C:\\caminho\\da\\pasta')"
            )
            return
        display(self.caixa)


def _pasta_padrao() -> Path:
    """Documentos do usuário, ou a pasta pessoal quando não houver."""
    for nome in ("Documents", "Documentos"):
        candidata = Path.home() / nome
        if candidata.is_dir():
            return candidata
    return Path.home()


def painel_exportar(resultado, pasta_inicial=None) -> PainelExportar:
    """Painel para salvar as linhas e as tabelas numa pasta à sua escolha.

    Uso::

        r = interativo.rodar(...)          # ou painel.resultado
        interativo.painel_exportar(r)
    """
    if resultado is None:
        raise ValueError(
            "nenhum resultado para exportar: rode o pipeline primeiro"
        )
    return PainelExportar(resultado, pasta_inicial=pasta_inicial)


def painel(**padroes) -> Painel:
    """Interface completa: mapa, formulário em abas e botão de rodar.

    Qualquer parâmetro de :func:`rodar` pode vir aqui como valor inicial do
    formulário, por exemplo ``painel(nome="salvador", ano_inicial=2010)``.
    """
    return Painel(**padroes)
