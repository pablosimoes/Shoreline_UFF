"""Testes do observador e da camada interativa.

O ponto destes testes é garantir que existe UM pipeline só. Antes havia uma
cópia dele escrita dentro do notebook, e as duas já tinham divergido. Se
alguém reintroduzir a cópia, ``test_pipeline_emite_a_sequencia_de_eventos``
continua passando mas a camada interativa deixa de passar pelo pipeline —
por isso :func:`test_rodar_passa_pelo_pipeline` verifica explicitamente que
``interativo.rodar`` chama ``pipeline.run``.
"""

from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pytest
from rasterio.transform import from_origin

from costa_br import imagery, interativo, observador, pipeline
from costa_br.catalog import Scene
from costa_br.imagery import Grid, SceneRaster
from costa_br.observador import Observador, Silencioso, Texto, notificar

UTC = dt.timezone.utc
BBOX = (-43.20, -22.95, -43.10, -22.87)


class CatalogoFalso:
    def __init__(self, anos, por_ano=8):
        self.anos, self.por_ano = anos, por_ano

    def search(self, bbox, start, end, max_cloud=100.0, **kwargs):
        return [
            Scene(
                item_id=f"LC08_L2SP_217076_{ano}{i:02d}",
                datetime=dt.datetime(ano, 1, 1, 12, 51, tzinfo=UTC)
                + dt.timedelta(days=16 * i),
                platform="landsat-8", wrs_path=217, wrs_row=76,
                cloud_cover=10.0, assets={}, bbox=tuple(bbox),
                backend="falso", time_source="mtl",
            )
            for ano in self.anos
            for i in range(self.por_ano)
        ]


class MotorFalso:
    name = "falso"

    def predict(self, times, longitude=None, latitude=None):
        stamps = np.asarray(
            [np.datetime64(t.replace(tzinfo=None), "s") for t in times],
            dtype="datetime64[s]",
        )
        return 0.55 * np.sin(2 * np.pi * (stamps.astype("float64") / 3600.0) / 12.42)


def raster_falso(scene, grid, **kwargs):
    rng = np.random.default_rng(abs(hash(scene.item_id)) % 2**32)
    xs = np.arange(grid.width)
    fracao = np.clip((xs - grid.width * 0.4) + 0.5, 0, 1)
    campo = np.tile(fracao, (grid.height, 1))
    mndwi = campo * 0.40 + (1 - campo) * (-0.35) + rng.normal(0, 0.06, campo.shape)
    return SceneRaster(
        item_id=scene.item_id, mndwi=mndwi.astype("float32"),
        valid=np.ones(campo.shape, dtype=bool), grid=grid,
    )


@pytest.fixture
def ambiente(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pipeline, "get_catalog", lambda nome, **kw: CatalogoFalso([2019, 2020])
    )
    monkeypatch.setattr(pipeline, "build_tide_engine", lambda cfg: (MotorFalso(), None))
    monkeypatch.setattr(imagery, "load_mndwi", raster_falso)
    monkeypatch.setattr(pipeline.imagery, "load_mndwi", raster_falso)
    monkeypatch.setattr(
        pipeline.imagery, "target_grid",
        lambda bbox, resolution=30.0, epsg=None: Grid(
            crs="EPSG:32723",
            transform=from_origin(600000, 7500000, resolution, resolution),
            width=120, height=100, resolution=resolution,
        ),
    )
    return tmp_path


class Espiao(Observador):
    """Anota a ordem dos eventos recebidos."""

    def __init__(self):
        self.eventos = []

    def __getattribute__(self, nome):
        if nome.startswith("_") or nome == "eventos":
            return object.__getattribute__(self, nome)
        def registrar(*args, **kwargs):
            object.__getattribute__(self, "eventos").append(nome)
        return registrar


# ---------------------------------------------------------------------------


def test_pipeline_emite_a_sequencia_de_eventos(ambiente):
    espiao = Espiao()
    cfg = pipeline.Config(
        name="x", bbox=BBOX, year_start=2019, year_end=2020,
        output_dir=str(ambiente / "saida"), min_scenes_per_year=2,
    )
    pipeline.run(cfg, observador=espiao)

    assert espiao.eventos[0] == "inicio"
    assert espiao.eventos[-1] == "final"
    for esperado in (
        "catalogo", "mare", "janela", "grade",
        "ano_inicio", "ano_cenas", "ano_mediana",
        "ano_limiar", "ano_agua", "ano_linhas",
    ):
        assert esperado in espiao.eventos, f"faltou o evento {esperado!r}"
    # dois anos, dois laços
    assert espiao.eventos.count("ano_mediana") == 2


def test_sem_observador_nao_quebra(ambiente):
    cfg = pipeline.Config(
        name="x", bbox=BBOX, year_start=2019, year_end=2020,
        output_dir=str(ambiente / "saida"), min_scenes_per_year=2,
    )
    resultado = pipeline.run(cfg)
    assert resultado.shorelines is not None


def test_observador_que_explode_nao_derruba_a_rodada(ambiente):
    class Explosivo(Observador):
        def ano_mediana(self, *a, **k):
            raise RuntimeError("figura falhou")

    cfg = pipeline.Config(
        name="x", bbox=BBOX, year_start=2019, year_end=2020,
        output_dir=str(ambiente / "saida"), min_scenes_per_year=2,
    )
    resultado = pipeline.run(cfg, observador=Explosivo())
    assert resultado.shorelines is not None, (
        "uma figura que falha não pode perder uma hora de download"
    )


def test_notificar_engole_erro_e_ignora_evento_inexistente():
    class Ruim:
        def oi(self):
            raise ValueError("boom")

    notificar(Ruim(), "oi")
    notificar(Ruim(), "evento_que_nao_existe")
    notificar(None, "oi")


def test_texto_escreve_alguma_coisa(ambiente):
    saida = []
    cfg = pipeline.Config(
        name="x", bbox=BBOX, year_start=2019, year_end=2020,
        output_dir=str(ambiente / "saida"), min_scenes_per_year=2,
    )
    pipeline.run(cfg, observador=Texto(escrever=saida.append))
    texto = "\n".join(saida)
    assert "cenas encontradas" in texto
    assert "janela de maré" in texto
    assert "concluído" in texto


# ---------------------------------------------------------------------------
# O observador de notebook, DE VERDADE
# ---------------------------------------------------------------------------


class CacaErros(logging.Handler):
    """Guarda todo ERROR emitido por costa_br.observador."""

    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.erros = []

    def emit(self, registro):
        self.erros.append(self.format(registro))


@pytest.mark.parametrize("metodo", ["otsu", "multiotsu", "kmeans"])
def test_notebook_desenha_tudo_sem_engolir_erro(ambiente, metodo):
    """Roda o pipeline com o observador REAL, com toda figura ligada.

    Este teste existe por causa de um bug que passou batido: o Espiao acima
    troca todos os metodos por um gravador, entao o codigo de desenho nunca
    rodava contra dado do pipeline. Dois defeitos se esconderam ai:

    1. plot_cenas_por_ano estava no evento 'mare', que acontece ANTES de
       select_scenes criar a coluna 'in_window' -> KeyError;
    2. com method='otsu', o evento 'ano_limiar' recebia um Thresholds em vez
       de um Classificacao, e o observador de texto quebrava em .confiavel.

    Os dois eram invisiveis porque notificar() engole a excecao de proposito
    (uma figura que falha nao pode derrubar uma hora de download). O preco
    dessa protecao e que o erro so aparece no log. Entao o teste olha o log.
    """
    if metodo == "kmeans":
        pytest.importorskip("sklearn")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    caca = CacaErros()
    log = logging.getLogger("costa_br.observador")
    log.addHandler(caca)
    try:
        obs = interativo.Notebook(saidas="tudo", escrever=lambda *a, **k: None)
        cfg = pipeline.Config(
            name="x", bbox=BBOX, year_start=2019, year_end=2020,
            output_dir=str(ambiente / f"saida_{metodo}"), min_scenes_per_year=2,
            threshold_method=metodo, guardar_rasters=True,
        )
        pipeline.run(cfg, observador=obs)
    finally:
        log.removeHandler(caca)
        plt.close("all")

    assert not caca.erros, (
        f"o observador falhou em {len(caca.erros)} evento(s) com "
        f"metodo={metodo}:\n" + "\n".join(caca.erros)
    )


def test_texto_aguenta_os_tres_metodos(ambiente):
    """O observador de texto le campos da Classificacao; todo metodo tem de
    entregar o mesmo tipo de objeto nesse evento."""
    caca = CacaErros()
    log = logging.getLogger("costa_br.observador")
    log.addHandler(caca)
    try:
        for metodo in ("otsu", "multiotsu"):
            cfg = pipeline.Config(
                name="x", bbox=BBOX, year_start=2019, year_end=2020,
                output_dir=str(ambiente / f"txt_{metodo}"),
                min_scenes_per_year=2, threshold_method=metodo,
            )
            pipeline.run(cfg, observador=Texto(escrever=lambda *a, **k: None))
    finally:
        log.removeHandler(caca)
    assert not caca.erros, "\n".join(caca.erros)


def test_classificacao_vem_sempre_preenchida(ambiente):
    """extract_waterline tem de devolver uma Classificacao em todo metodo."""
    import numpy as np
    from costa_br import waterline
    from costa_br.imagery import Grid
    from rasterio.transform import from_origin

    g = Grid("EPSG:32723", from_origin(600000, 7500000, 30, 30), 200, 200, 30.0)
    xs = np.arange(200)
    campo = np.where(xs < 80, -0.35, 0.45)
    mndwi = np.tile(campo, (200, 1)).astype("float32")
    for metodo in ("otsu", "multiotsu"):
        _, _, limiares, _ = waterline.extract_waterline(
            mndwi, g, method=metodo, min_waterbody_area=3e5,
            min_island_area=3e5, valid=np.ones_like(mndwi, dtype=bool),
        )
        cl = limiares.classificacao
        assert cl is not None, f"{metodo} devolveu classificacao None"
        for campo_esperado in ("metodo", "limiar", "separabilidade", "confiavel"):
            assert hasattr(cl, campo_esperado), f"{metodo}: falta {campo_esperado}"


# ---------------------------------------------------------------------------
# Saidas
# ---------------------------------------------------------------------------


def test_saidas_atalhos():
    assert interativo.Saidas.de("tudo").galeria
    assert not interativo.Saidas.de("nada").mapa
    assert interativo.Saidas.de("mapa").mapa
    assert not interativo.Saidas.de("mapa").texto
    assert interativo.Saidas.de("progresso").texto
    assert interativo.Saidas.de(None).texto
    assert interativo.Saidas.de({"mapa": True, "texto": False}).mapa
    assert interativo.Saidas.de(interativo.Saidas.tudo()).mediana


def test_saidas_atalho_invalido():
    with pytest.raises(ValueError, match="desconhecido"):
        interativo.Saidas.de("tudo-mesmo")


def test_alguma_figura():
    assert interativo.Saidas.tudo().alguma_figura
    assert not interativo.Saidas.progresso().alguma_figura
    assert not interativo.Saidas.nada().alguma_figura


# ---------------------------------------------------------------------------
# interativo.rodar
# ---------------------------------------------------------------------------


def test_rodar_passa_pelo_pipeline(ambiente, monkeypatch):
    """A camada interativa não pode ter cópia do pipeline."""
    chamadas = []
    original = pipeline.run

    def espionado(cfg, dry_run=False, observador=None):
        chamadas.append(cfg)
        return original(cfg, dry_run=dry_run, observador=observador)

    monkeypatch.setattr(pipeline, "run", espionado)
    monkeypatch.setattr(
        interativo, "encontrar_modelos_mare",
        lambda pasta=None, modelo="EOT20": (ambiente, "falso"),
    )
    resultado = interativo.rodar(
        bbox=BBOX, ano_inicial=2019, ano_final=2020, nome="x",
        saidas="nada", pasta_saida=str(ambiente / "saida"),
        min_scenes_per_year=2,
    )
    assert len(chamadas) == 1
    assert chamadas[0].threshold_method == "multiotsu"
    assert resultado.shorelines is not None


def test_rodar_sem_bbox_avisa_direito():
    with pytest.raises(ValueError, match="nenhuma área definida"):
        interativo.rodar(bbox=None, ano_inicial=2019, ano_final=2020)


def test_rodar_com_kmeans_garante_o_ndvi(ambiente, monkeypatch):
    """Pedir k-médias sem NDVI seria o mesmo que multi-Otsu, só mais lento."""
    vistos = []
    monkeypatch.setattr(
        interativo, "encontrar_modelos_mare",
        lambda pasta=None, modelo="EOT20": (ambiente, "falso"),
    )
    monkeypatch.setattr(
        pipeline, "run", lambda cfg, **kw: vistos.append(cfg) or pipeline.Result(cfg)
    )
    interativo.rodar(
        bbox=BBOX, ano_inicial=2019, ano_final=2020, metodo="kmeans",
        saidas="nada", pasta_saida=str(ambiente / "saida"),
    )
    assert "ndvi" in vistos[0].indices


# ---------------------------------------------------------------------------
# Pasta dos modelos de maré
# ---------------------------------------------------------------------------


def test_encontrar_modelos_acha_a_pasta(tmp_path):
    (tmp_path / "tide_models" / "EOT20" / "ocean_tides").mkdir(parents=True)
    caminho, recado = interativo.encontrar_modelos_mare(
        tmp_path / "tide_models", "EOT20"
    )
    assert caminho == (tmp_path / "tide_models").resolve()
    assert "EOT20" in recado


def test_encontrar_modelos_avisa_quando_falta_o_modelo(tmp_path):
    (tmp_path / "tide_models" / "OUTRO").mkdir(parents=True)
    _, recado = interativo.encontrar_modelos_mare(tmp_path / "tide_models", "EOT20")
    assert "AVISO" in recado


def test_encontrar_modelos_usa_a_variavel_de_ambiente(tmp_path, monkeypatch):
    alvo = tmp_path / "modelos"
    (alvo / "EOT20").mkdir(parents=True)
    monkeypatch.setenv("COSTA_BR_TIDE_DIR", str(alvo))
    monkeypatch.chdir(tmp_path)
    caminho, _ = interativo.encontrar_modelos_mare(None, "EOT20")
    assert caminho == alvo.resolve()


def test_caminho_e_sempre_absoluto(tmp_path, monkeypatch):
    """O notebook antigo usava 'tide_models' relativo e quebrava fora da pasta."""
    (tmp_path / "tide_models" / "EOT20").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    caminho, _ = interativo.encontrar_modelos_mare("tide_models", "EOT20")
    assert caminho.is_absolute()


def test_silencioso_nao_faz_nada():
    s = Silencioso()
    s.inicio(None, 0, 0)
    s.final(None, None, None)
    assert isinstance(s, observador.Observador)
