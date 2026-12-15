"""Testes do motor de marés.

Os valores de referência são externos e verificáveis: as longitudes médias
em J2000.0 e os períodos tabelados das componentes. Foi assim que se
encontrou o erro de época de 12 h na primeira versão (``s`` adiantado em
6,6°, componentes diurnas invertidas).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from costa_br.tides import (
    HarmonicEngine,
    TableEngine,
    TideStation,
    astronomical_variables,
    constituent_speed,
    equilibrium_argument,
    msl_to_nr,
    nr_to_msl,
)

UTC = dt.timezone.utc


def test_variaveis_astronomicas_em_j2000():
    """Longitudes médias em J2000.0 (Meeus/ELP)."""
    t = [dt.datetime(2000, 1, 1, 12, 0, 0, tzinfo=UTC)]
    var = astronomical_variables(t)
    esperado = {"s": 218.3164477, "h": 280.4664567, "p": 83.3532465}
    for key, ref in esperado.items():
        calculado = float(var[key][0])
        erro = abs((calculado - ref + 180.0) % 360.0 - 180.0)
        assert erro < 0.05, f"{key}: {calculado:.4f} vs {ref:.4f}"
    # N é guardado como N' = -N
    node = (-float(var["N"][0])) % 360.0
    assert abs((node - 125.0445 + 180) % 360 - 180) < 0.05


def test_angulo_horario_conta_da_meia_noite():
    """tau deve usar horas desde 00:00 UT, não desde a época."""
    for hour in (0, 6, 12, 18):
        t = [dt.datetime(2000, 6, 15, hour, tzinfo=UTC)]
        var = astronomical_variables(t)
        esperado = (
            15.0 * hour + float(var["h"][0]) - float(var["s"][0])
        ) % 360.0
        assert abs((float(var["tau"][0]) - esperado + 180) % 360 - 180) < 1e-6


@pytest.mark.parametrize(
    "nome,periodo_h",
    [
        ("M2", 12.420601),
        ("S2", 12.000000),
        ("N2", 12.658348),
        ("K2", 11.967235),
        ("K1", 23.934470),
        ("O1", 25.819342),
        ("P1", 24.065890),
        ("Q1", 26.868357),
        ("M4", 6.210300),
    ],
)
def test_periodos_das_componentes(nome, periodo_h):
    """Períodos tabelados, com tolerância relativa."""
    calculado = 360.0 / constituent_speed(nome)
    assert calculado == pytest.approx(periodo_h, rel=1e-6)


def test_luas_novas_caem_onde_s_igual_h():
    """A lua nova média ocorre quando s - h = 0.

    A diferença em relação à lua nova verdadeira oscila com a
    excentricidade da órbita lunar (até cerca de ±14 h), mas tem média
    próxima de zero. Um deslocamento médio grande denuncia erro de época.
    """
    import pandas as pd

    t = pd.date_range("2015-01-01", "2015-12-31 23:00", freq="1h", tz="UTC")
    var = astronomical_variables(t.to_pydatetime())
    elongacao = (var["s"] - var["h"]) % 360.0
    cruzamentos = np.where(np.diff(elongacao) < -180)[0]

    luas_novas = [
        "2015-01-20 13:14", "2015-02-18 23:47", "2015-03-20 09:36",
        "2015-04-18 18:57", "2015-05-18 04:13", "2015-06-16 14:05",
        "2015-07-16 01:24", "2015-08-14 14:53", "2015-09-13 06:41",
        "2015-10-13 00:06", "2015-11-11 17:47", "2015-12-11 10:29",
    ]
    assert len(cruzamentos) == len(luas_novas)

    erros = []
    for texto in luas_novas:
        alvo = pd.Timestamp(texto, tz="UTC")
        melhor = min(
            cruzamentos, key=lambda i: abs((t[i] - alvo).total_seconds())
        )
        erros.append((t[melhor] - alvo).total_seconds() / 3600.0)
    erros = np.asarray(erros)
    assert abs(erros.mean()) < 3.0, f"deslocamento médio {erros.mean():+.1f} h"
    assert np.abs(erros).max() < 15.0


def test_sintese_recupera_amplitudes():
    """Mínimos quadrados sobre a série sintetizada devolve as amplitudes."""
    import pandas as pd

    verdade = {
        "M2": (0.40, 80.0), "S2": (0.25, 110.0), "N2": (0.09, 60.0),
        "K1": (0.07, 150.0), "O1": (0.11, 190.0),
    }
    estacao = TideStation("TESTE", -43.17, -22.90, 0.65, verdade)
    t = pd.date_range("2015-01-01", "2015-12-31 23:00", freq="1h", tz="UTC")
    z = HarmonicEngine(estacao, apply_nodal=False).predict(t.to_pydatetime())

    horas = (t - t[0]).total_seconds().to_numpy() / 3600.0
    colunas = [np.ones_like(horas)]
    for nome in verdade:
        speed = constituent_speed(nome)
        colunas += [
            np.cos(np.radians(speed * horas)),
            np.sin(np.radians(speed * horas)),
        ]
    design = np.column_stack(colunas)
    beta, *_ = np.linalg.lstsq(design, z, rcond=None)
    for index, nome in enumerate(verdade):
        amplitude = np.hypot(beta[1 + 2 * index], beta[2 + 2 * index])
        assert amplitude == pytest.approx(verdade[nome][0], abs=2e-3)


def test_componentes_diurnas_nao_estao_invertidas():
    """Guarda contra a regressão do erro de 12 h.

    Um deslocamento de 12 h no ângulo horário troca o sinal das diurnas
    (i1 ímpar) e passa despercebido nas semidiurnas (i1 par). Aqui se
    verifica que K1 e O1 avançam na taxa certa a partir de um instante
    conhecido, o que fixa a fase absoluta.
    """
    base = dt.datetime(2015, 3, 1, 0, 0, tzinfo=UTC)
    for nome in ("K1", "O1", "P1", "Q1", "M2", "S2"):
        speed = constituent_speed(nome)
        v0 = float(equilibrium_argument(nome, [base])[0])
        v6 = float(equilibrium_argument(nome, [base + dt.timedelta(hours=6)])[0])
        esperado = (v0 + speed * 6.0) % 360.0
        assert abs((v6 - esperado + 180) % 360 - 180) < 0.01, nome


def test_conversao_de_datum():
    """NR e NMM diferem pelo z0 e a ida e volta é exata."""
    z0 = 0.65
    assert nr_to_msl(1.00, z0) == pytest.approx(0.35)
    assert msl_to_nr(0.35, z0) == pytest.approx(1.00)
    valores = np.array([0.0, 0.51, 0.96, 1.40])
    assert np.allclose(msl_to_nr(nr_to_msl(valores, z0), z0), valores)


def test_janela_do_codigo_original_convertida():
    """A janela 0,51-0,96 m sobre o NR não é 0,51-0,96 sobre o NMM.

    É exatamente o erro que apareceria ao trocar a planilha pelo modelo
    global sem converter o datum.
    """
    z0 = 0.65
    low, high = nr_to_msl(np.array([0.51, 0.96]), z0)
    assert low == pytest.approx(-0.14)
    assert high == pytest.approx(0.31)
    assert not (0.51 <= low <= 0.96)


def test_motor_de_tabela_respeita_lacunas():
    """Interpolar por cima de uma lacuna grande devolve NaN, não um chute."""
    import pandas as pd

    t = pd.date_range("2020-01-01", periods=5, freq="1h", tz="UTC")
    engine = TableEngine(t.to_pydatetime(), [0, 1, 2, 3, 4], max_gap_hours=1.5)
    dentro = engine.predict([dt.datetime(2020, 1, 1, 2, 30, tzinfo=UTC)])
    fora = engine.predict([dt.datetime(2020, 1, 3, 0, 0, tzinfo=UTC)])
    assert dentro[0] == pytest.approx(2.5)
    assert np.isnan(fora[0])


def test_estacao_sem_constantes_falha_cedo():
    with pytest.raises(ValueError):
        HarmonicEngine(TideStation("VAZIA", 0.0, 0.0))


# ---------------------------------------------------------------------------
# Chamada ao pyTMD
# ---------------------------------------------------------------------------


class _CapturaChamada:
    """Substitui pyTMD.compute.tide_elevations e guarda os argumentos."""

    def __init__(self):
        self.args = None
        self.kwargs = None

    def __call__(self, x, y, delta_time, **kwargs):
        self.args = (np.asarray(x), np.asarray(y), np.asarray(delta_time))
        self.kwargs = kwargs
        return np.zeros(np.size(x), dtype="float64")


@pytest.fixture
def captura(monkeypatch):
    """Substitui a função do pyTMD PRESERVANDO sua assinatura.

    Isto importa: o costa_br escolhe entre a API nova (minúscula) e a
    antiga (maiúscula) por `inspect.signature`. Um espião com assinatura
    própria faria o código cair no ramo errado, e o teste passaria a medir
    o espião em vez do comportamento real.
    """
    import inspect

    import pyTMD.compute

    espia = _CapturaChamada()
    espia.__signature__ = inspect.signature(pyTMD.compute.tide_elevations)
    monkeypatch.setattr(pyTMD.compute, "tide_elevations", espia)
    return espia


def test_chamada_ao_pytmd_usa_a_api_minuscula(captura):
    """Regressão: a API antiga era MAIÚSCULA (DIRECTORY, MODEL, EPSG...).

    A versão atual usa minúsculas e não tem EPSG nem TIME; passar os nomes
    antigos faz a previsão falhar na primeira chamada.
    """
    from costa_br.tides import PyTMDEngine

    motor = PyTMDEngine("EOT20", directory="tide_models")
    motor.predict(
        [dt.datetime(2020, 1, 1, 12, 51, tzinfo=UTC)], -43.15, -22.91
    )

    assert "directory" in captura.kwargs
    assert captura.kwargs["model"] == "EOT20"
    assert captura.kwargs["crs"] == 4326
    assert captura.kwargs["standard"] == "datetime"
    assert captura.kwargs["type"] == "trajectory"
    assert captura.kwargs["method"] in ("linear", "nearest")
    for antigo in ("DIRECTORY", "MODEL", "EPSG", "TIME", "TYPE", "METHOD"):
        assert antigo not in captura.kwargs


def test_recorte_tem_caixa_valida_e_nao_degenerada(captura):
    """Regressão do IndexError de grade vazia.

    Com crop=True e bounds=None o pyTMD deriva a caixa dos pontos. Como
    todos os pontos têm a MESMA coordenada, a caixa sai com largura zero e
    o recorte devolve uma grade vazia:
    "IndexError: index 1 is out of bounds for axis 0 with size 0".
    """
    from costa_br.tides import PyTMDEngine

    motor = PyTMDEngine("EOT20", directory="tide_models", crop=True, buffer=1.0)
    motor.predict(
        [dt.datetime(2020, 1, 1, 12, 51, tzinfo=UTC)], -43.15, -22.91
    )

    assert captura.kwargs["crop"] is True
    xmin, xmax, ymin, ymax = captura.kwargs["bounds"]
    assert xmax - xmin == pytest.approx(2.0)
    assert ymax - ymin == pytest.approx(2.0)
    assert xmin < -43.15 < xmax
    assert ymin < -22.91 < ymax


def test_sem_recorte_nao_passa_bounds(captura):
    from costa_br.tides import PyTMDEngine

    motor = PyTMDEngine("EOT20", directory="tide_models", crop=False)
    motor.predict([dt.datetime(2020, 1, 1, tzinfo=UTC)], -43.15, -22.91)
    assert captura.kwargs["crop"] is False
    assert "bounds" not in captura.kwargs


def test_caixa_de_recorte_limita_a_latitude():
    from costa_br.tides import PyTMDEngine

    motor = PyTMDEngine("EOT20", buffer=5.0)
    _, _, ymin, ymax = motor.crop_bounds(0.0, -88.0)
    assert ymin == -90.0
    _, _, ymin, ymax = motor.crop_bounds(0.0, 87.0)
    assert ymax == 90.0


def test_predict_devolve_um_valor_por_instante(captura):
    from costa_br.tides import PyTMDEngine

    instantes = [
        dt.datetime(2020, 1, 1, 12, tzinfo=UTC),
        dt.datetime(2020, 1, 17, 12, tzinfo=UTC),
        dt.datetime(2020, 2, 2, 12, tzinfo=UTC),
    ]
    saida = PyTMDEngine("EOT20").predict(instantes, -43.15, -22.91)
    assert saida.shape == (3,)
    x, y, t = captura.args
    assert x.size == y.size == t.size == 3
    assert np.allclose(x, -43.15) and np.allclose(y, -22.91)


def test_extrapolacao_ligada_por_padrao(captura):
    """Sem extrapolar, ponto em baía cai em célula de terra e vira NaN.

    O EOT20 tem células de ~14 km; a Baía de Guanabara ocupa poucas. O
    padrão do pyTMD é extrapolate=False, o que devolveu NaN para todas as
    71 cenas na primeira execução real.
    """
    from costa_br.tides import PyTMDEngine

    motor = PyTMDEngine("EOT20", directory="tide_models")
    motor.predict([dt.datetime(2020, 1, 1, tzinfo=UTC)], -43.15, -22.91)
    assert captura.kwargs["extrapolate"] is True
    assert captura.kwargs["cutoff"] > 0


def test_tag_scenes_explica_quando_tudo_e_nan():
    """A mensagem tem de dizer a causa provável, não só 'sem maré válida'."""
    from costa_br.catalog import Scene
    from costa_br.tides import tag_scenes

    class SoNaN:
        name = "fake"

        def predict(self, times, longitude, latitude):
            return np.full(len(list(times)), np.nan)

    cena = Scene(
        item_id="X", datetime=dt.datetime(2020, 1, 1, 12, tzinfo=UTC),
        platform="landsat-8", wrs_path=217, wrs_row=76, cloud_cover=0.0,
        assets={}, bbox=(0, 0, 1, 1), backend="teste",
    )
    with pytest.raises(ValueError, match="TERRA"):
        tag_scenes([cena], SoNaN(), -43.15, -22.91)


def test_tag_scenes_avisa_e_segue_com_nan_parcial(caplog):
    from costa_br.catalog import Scene
    from costa_br.tides import tag_scenes

    class MetadeNaN:
        def predict(self, times, longitude, latitude):
            return np.array([1.0, np.nan])

    cenas = [
        Scene(item_id=f"X{i}", datetime=dt.datetime(2020, 1, 1 + i, 12, tzinfo=UTC),
              platform="landsat-8", wrs_path=217, wrs_row=76, cloud_cover=0.0,
              assets={}, bbox=(0, 0, 1, 1), backend="teste")
        for i in range(2)
    ]
    with caplog.at_level("WARNING"):
        frame = tag_scenes(cenas, MetadeNaN(), -43.15, -22.91)
    assert len(frame) == 2
    assert frame["tide_msl"].notna().sum() == 1
    assert "sem maré válida" in caplog.text
