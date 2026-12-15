"""Eventos do pipeline, para quem quiser acompanhar o que ele está fazendo.

Antes desta classe havia duas cópias do pipeline: :func:`costa_br.pipeline.run`
e o ``rodar_interativo`` escrito dentro do notebook. As duas faziam a mesma
coisa e diferiam só no que desenhavam na tela, o que garantia que fossem
divergir no primeiro conserto feito em uma só.

Agora existe um pipeline só. Ele chama os métodos de um observador nos pontos
em que há algo a mostrar, e quem decide o que fazer com isso é o observador:

- :class:`Silencioso` — padrão, não faz nada, custo zero;
- :class:`Texto` — uma linha por etapa, serve para script e para o CLI;
- ``costa_br.interativo.Notebook`` — desenha as figuras (mora lá porque
  depende de matplotlib, e este módulo não deve depender de nada).

Nenhum método é obrigatório: a classe base implementa todos como no-op, e um
observador parcial só precisa sobrescrever o que lhe interessa. Erros dentro
de um observador NÃO derrubam o pipeline — são registrados e engolidos, porque
uma figura que falha não é motivo para perder uma hora de download.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class Observador:
    """Recebe os eventos do pipeline. Todos os métodos são opcionais.

    A ordem dos eventos numa rodada completa é::

        inicio
        catalogo
        mare
        janela
        grade
        ano_inicio      \\
        ano_cenas        |
        ano_mediana      |  repetido por ano
        ano_limiar       |
        ano_agua         |
        ano_linhas      /
        final
        aviso           (a qualquer momento)
    """

    # -- antes do laço de anos ------------------------------------------
    def inicio(self, config, largura_km: float, altura_km: float) -> None:
        """Começo da rodada, com o tamanho da área em quilômetros."""

    def catalogo(self, cenas) -> None:
        """Cenas devolvidas pelo catálogo STAC, antes de qualquer filtro."""

    def mare(self, tagged, stats, regime) -> None:
        """Maré de cada cena, diagnóstico de amostragem e regime do sítio."""

    def janela(self, tagged, janela: tuple[float, float]) -> None:
        """Janela de maré adotada e quantas cenas caíram dentro dela."""

    def grade(self, grade) -> None:
        """Grade de destino comum a todas as cenas."""

    # -- dentro do laço de anos -----------------------------------------
    def ano_inicio(self, ano: int, n_cenas: int) -> None:
        """Início do processamento de um ano."""

    def ano_cenas(self, ano: int, quadro, rasters_por_id, grade) -> None:
        """Cenas carregadas do ano.

        ``quadro`` é um ``DataFrame`` com uma linha por cena e as colunas
        ``item_id``, ``data``, ``mare``, ``inutil`` e ``usada``.
        ``rasters_por_id`` só vem preenchido quando o pipeline roda com
        ``guardar_rasters=True``; caso contrário é um dicionário vazio, porque
        segurar toda cena do ano na memória só se justifica para desenhar a
        galeria.
        """

    def ano_mediana(self, ano: int, comp, grade) -> None:
        """Composição mediana anual do MNDWI."""

    def ano_limiar(self, ano: int, comp, classificacao) -> None:
        """Resultado da separação continente / massa d'água."""

    def ano_agua(self, ano: int, comp, agua, grade) -> None:
        """Máscara de água depois da limpeza morfológica."""

    def ano_linhas(self, ano: int, comp, linhas, grade, descartadas: int) -> None:
        """Linhas do ano, e quantas o filtro de contraste derrubou."""

    # -- fim --------------------------------------------------------------
    def final(self, resultado, grade, ultima_composicao) -> None:
        """Rodada encerrada, com todas as linhas e o resumo anual."""

    def aviso(self, texto: str) -> None:
        """Aviso acrescentado ao resultado."""


class Silencioso(Observador):
    """Não mostra nada. É o padrão do :func:`costa_br.pipeline.run`."""


class Texto(Observador):
    """Uma linha por etapa, em texto puro.

    Serve para rodar em script, no CLI ou em sessão sem interface gráfica —
    e também no notebook, para quem quer acompanhar o progresso sem esperar
    o desenho de dezenas de figuras.
    """

    def __init__(self, escrever=print, detalhado: bool = True) -> None:
        self.escrever = escrever
        self.detalhado = detalhado

    def inicio(self, config, largura_km, altura_km):
        self.escrever(
            f"área {largura_km:.1f} x {altura_km:.1f} km | "
            f"{config.year_start}-{config.year_end} | catálogo {config.backend}"
        )

    def catalogo(self, cenas):
        self.escrever(f"{len(cenas)} cenas encontradas")

    def mare(self, tagged, stats, regime):
        self.escrever(stats.report())
        self.escrever(
            f"regime {regime.regime} (faixa {regime.range_m:.2f} m) | "
            f"fração da janela {regime.recommended_central_fraction:.2f}"
        )

    def janela(self, tagged, janela):
        dentro = int(tagged["in_window"].sum())
        self.escrever(
            f"janela de maré {janela[0]:+.2f} a {janela[1]:+.2f} m | "
            f"{dentro} de {len(tagged)} cenas dentro"
        )

    def grade(self, grade):
        self.escrever(
            f"grade {grade.crs}, {grade.width} x {grade.height} pixels "
            f"de {grade.resolution:.0f} m"
        )

    def ano_inicio(self, ano, n_cenas):
        if self.detalhado:
            self.escrever(f"\n{ano}: {n_cenas} cenas na janela")

    def ano_cenas(self, ano, quadro, rasters_por_id, grade):
        if not self.detalhado or quadro is None or not len(quadro):
            return
        usadas = int(quadro["usada"].sum())
        self.escrever(
            f"  {usadas} usadas, {len(quadro) - usadas} descartadas por nuvem"
        )

    def ano_limiar(self, ano, comp, cl):
        if not self.detalhado:
            return
        marca = "" if cl.confiavel else "  [NÃO CONFIÁVEL: " + cl.motivo + "]"
        self.escrever(
            f"  {cl.metodo}: limiar {cl.limiar:+.3f} | "
            f"separabilidade {cl.separabilidade:.2f}{marca}"
        )

    def ano_linhas(self, ano, comp, linhas, grade, descartadas):
        if not self.detalhado:
            return
        km = linhas.length.sum() / 1000.0 if len(linhas) else 0.0
        extra = f" ({descartadas} descartadas por contraste)" if descartadas else ""
        self.escrever(f"  {len(linhas)} linhas, {km:.1f} km{extra}")

    def final(self, resultado, grade, ultima_composicao):
        n = len(resultado.shorelines) if resultado.shorelines is not None else 0
        self.escrever(f"\nconcluído: {len(resultado.per_year)} anos, {n} linhas")
        if resultado.warnings:
            self.escrever(f"{len(resultado.warnings)} avisos:")
            for a in resultado.warnings:
                self.escrever(f"  - {a}")


def notificar(observador, evento: str, *args, **kwargs) -> None:
    """Chama ``observador.<evento>(...)`` sem deixar o erro subir.

    Uma figura que falha, um widget que morreu ou um observador escrito pela
    metade não podem derrubar uma rodada que já gastou meia hora de rede.
    """
    if observador is None:
        return
    metodo = getattr(observador, evento, None)
    if metodo is None:
        return
    try:
        metodo(*args, **kwargs)
    except Exception:  # noqa: BLE001 - observador não pode quebrar o pipeline
        logger.exception("observador falhou no evento %r; seguindo", evento)
