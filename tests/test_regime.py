"""Testes da comparação entre modelos e da classificação de regime.

Tudo offline: os "modelos" são motores harmônicos sintéticos, com
diferença conhecida entre eles, de modo que a estatística de discordância
tem resposta analítica para conferir.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from costa_br.composite import (
    LIMITE_MESO_MACRO,
    LIMITE_MICRO_MESO,
    classify_regime,
    horizontal_excursion,
    required_tide_accuracy,
)
from costa_br.tides import HarmonicEngine, TideStation, compare_models

UTC = dt.timezone.utc


def motor(amplitude_m2: float, fase: float = 80.0) -> HarmonicEngine:
    return HarmonicEngine(
        TideStation("T", -43.15, -22.91, 0.0, {"M2": (amplitude_m2, fase)}),
        apply_nodal=False,
    )


def instantes(n_dias: int = 60):
    return pd.date_range(
        "2020-01-01", periods=n_dias * 24, freq="1h", tz="UTC"
    ).to_pydatetime()


# --- comparação entre modelos ---------------------------------------------


def test_discordancia_entre_dois_modelos_tem_valor_analitico():
    """Dois cossenos de mesma fase: RMS da diferença = |dA| / raiz(2)."""
    a, b = 0.40, 0.30
    comparacao = compare_models(
        {"A": motor(a), "B": motor(b)}, instantes(), -43.15, -22.91
    )
    esperado = abs(a - b) / np.sqrt(2.0)
    assert comparacao.pairwise_rms[("A", "B")] == pytest.approx(
        esperado, rel=0.02
    )
    assert comparacao.max_rms == pytest.approx(esperado, rel=0.02)
    assert comparacao.max_abs == pytest.approx(abs(a - b), rel=0.02)


def test_modelos_identicos_nao_discordam():
    comparacao = compare_models(
        {"A": motor(0.4), "B": motor(0.4)}, instantes(), -43.15, -22.91
    )
    assert comparacao.max_rms == pytest.approx(0.0, abs=1e-9)


def test_comparacao_exige_dois_modelos():
    with pytest.raises(ValueError, match="dois modelos"):
        compare_models({"A": motor(0.4)}, instantes(), -43.15, -22.91)


def test_comparacao_usa_so_instantes_validos_em_todos():
    class ComNaN:
        def predict(self, times, longitude, latitude):
            saida = motor(0.4).predict(times, longitude, latitude)
            saida[::2] = np.nan
            return saida

    comparacao = compare_models(
        {"A": motor(0.4), "B": ComNaN()}, instantes(10), -43.15, -22.91
    )
    assert comparacao.n_times == 10 * 24 // 2
    assert comparacao.max_rms == pytest.approx(0.0, abs=1e-9)


def test_comparacao_falha_claro_sem_instante_comum():
    class SoNaN:
        def predict(self, times, longitude, latitude):
            return np.full(len(list(times)), np.nan)

    with pytest.raises(ValueError, match="nenhum instante"):
        compare_models(
            {"A": motor(0.4), "B": SoNaN()}, instantes(5), -43.15, -22.91
        )


@pytest.mark.parametrize(
    "declive,esperado_m",
    [(0.10, 1.0), (0.05, 2.0), (0.02, 5.0), (0.002, 50.0)],
)
def test_incerteza_vertical_vira_horizontal(declive, esperado_m):
    """0,10 m de discordância custa 1 m numa praia íngreme e 50 m numa
    planície — é assim que a incerteza de maré deve ser comunicada."""
    comparacao = compare_models(
        {"A": motor(0.4), "B": motor(0.4 - 0.10 * np.sqrt(2.0))},
        instantes(),
        -43.15,
        -22.91,
    )
    assert comparacao.horizontal_uncertainty(declive) == pytest.approx(
        esperado_m, rel=0.05
    )


# --- regime ----------------------------------------------------------------


def test_excursao_e_acuracia_sao_inversas():
    assert horizontal_excursion(1.4, 0.05) == pytest.approx(28.0)
    assert required_tide_accuracy(28.0, 0.05) == pytest.approx(1.4)
    assert required_tide_accuracy(10.0, 0.002) == pytest.approx(0.02)


@pytest.mark.parametrize(
    "faixa,regime",
    [(0.5, "micro"), (1.9, "micro"), (2.1, "meso"), (3.9, "meso"),
     (4.1, "macro"), (8.0, "macro")],
)
def test_limites_de_davies(faixa, regime):
    assert classify_regime(faixa).regime == regime


def test_micromare_recomenda_manter_todas_as_cenas():
    """Em micromaré filtrar custa metade da amostra para ganhar < 1 pixel."""
    r = classify_regime(1.39)
    assert r.recommended_central_fraction == 1.0
    assert r.slope_correction_viable
    assert not r.tide_is_dominant


def test_macromare_estreita_a_janela_e_recusa_a_correcao():
    """Em planície larga o perfil não é linear: a correção perde sentido."""
    r = classify_regime(7.0)
    assert r.recommended_central_fraction <= 0.25
    assert not r.slope_correction_viable
    assert r.tide_is_dominant
    assert any("constantes locais" in n for n in r.notes)


def test_janela_estreita_conforme_a_faixa_cresce():
    fracoes = [classify_regime(f).recommended_central_fraction
               for f in (1.0, 3.0, 7.0)]
    assert fracoes == sorted(fracoes, reverse=True)


def test_regime_rejeita_faixa_invalida():
    for ruim in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            classify_regime(ruim)


def test_relatorio_mostra_excursao_em_pixels():
    texto = classify_regime(7.0).report()
    assert "planície de maré" in texto
    assert "pixels" in texto
    assert "macro" in texto


# --- sondagem da máscara ---------------------------------------------------


def test_sonda_detecta_sitio_em_agua(monkeypatch):
    from costa_br.tides import PyTMDEngine

    m = PyTMDEngine("EOT20")
    monkeypatch.setattr(
        m, "_predict_points",
        lambda stamps, lon, lat, **kw: np.zeros(np.size(lon)),
    )
    sonda = m.probe_mask(-43.15, -22.91, radius_km=10, step_km=5)
    assert sonda["on_land"] is False
    assert sonda["distance_km"] == 0.0


def test_sonda_mede_distancia_ate_a_agua(monkeypatch):
    """Simula um estuário: só há água a leste de certa longitude."""
    from costa_br.tides import PyTMDEngine

    limite = -43.00  # água a leste disto
    m = PyTMDEngine("EOT20")

    def falso(stamps, lon, lat, **kw):
        lon = np.asarray(lon, dtype="float64")
        return np.where(lon > limite, 0.0, np.nan)

    monkeypatch.setattr(m, "_predict_points", falso)
    sonda = m.probe_mask(-43.15, -22.91, radius_km=40, step_km=2)

    assert sonda["on_land"] is True
    esperado_km = (limite - (-43.15)) * 111.32 * np.cos(np.radians(-22.91))
    assert sonda["distance_km"] == pytest.approx(esperado_km, rel=0.15)


def test_sonda_informa_quando_nao_ha_agua_no_raio(monkeypatch):
    from costa_br.tides import PyTMDEngine

    m = PyTMDEngine("EOT20")
    monkeypatch.setattr(
        m, "_predict_points",
        lambda stamps, lon, lat, **kw: np.full(np.size(lon), np.nan),
    )
    sonda = m.probe_mask(-43.15, -22.91, radius_km=10, step_km=5)
    assert sonda["on_land"] is True
    assert np.isnan(sonda["distance_km"])
    assert sonda["n_valid"] == 0
