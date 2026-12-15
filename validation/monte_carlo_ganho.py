"""Monte Carlo: uma cena por ano com janela de maré vs. mediana anual.

Quantifica o ganho de abandonar a janela absoluta de maré com uma imagem por
ano e passar a compor a mediana de todas as cenas aproveitáveis, e mostra
como a ressaca (maré meteorológica + espraiamento) se propaga em cada caso.

PREMISSAS (mude-as e rode de novo; o objetivo é ver as ordens de grandeza,
não produzir um número oficial):

- declividade da face de praia tan(beta) = 0,05, isto é 1 m de nível de água
  desloca a linha d'água 20 m na horizontal;
- maré semidiurna com amplitude 0,55 m (faixa de ~1,1 m, compatível com a
  costa do RJ);
- maré meteorológica: em 15% das cenas, evento com média de 0,25 m
  (exponencial); fora deles, ruído de 0,07 m;
- espraiamento R2% = 0,35 * Hs, com Hs lognormal de mediana 1,5 m em
  condição normal e 3,5 m em evento de ressaca; o espraiamento sempre
  empurra a linha para TERRA (sinal negativo);
- erro de limiarização/vetorização por cena: 10 m, aleatório;
- tendência verdadeira: -0,5 m/ano de erosão, 30 anos.

A assimetria do espraiamento é o ponto delicado: ela é um VIÉS, não um ruído,
e a mediana não a remove. Só a correção por declividade com Hs conhecido, ou
o descarte de cenas de alta energia, remove.
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(2024)

TAN_BETA = 0.05
TIDE_AMPLITUDE = 0.55
SURGE_PROB = 0.15
SURGE_MEAN = 0.25
SURGE_NOISE = 0.07
RUNUP_COEF = 0.35
HS_NORMAL = 1.5
HS_STORM = 3.5
HS_SIGMA = 0.35
THRESHOLD_ERROR = 10.0
TRUE_TREND = -0.5
N_YEARS = 30
N_PER_YEAR = 15
N_RUNS = 400


def draw_scenes(n, rng):
    """Sorteia nível de água e Hs de n cenas."""
    # maré: fase aleatória dentro do ciclo
    tide = TIDE_AMPLITUDE * np.sin(rng.uniform(0, 2 * np.pi, n))
    storm = rng.random(n) < SURGE_PROB
    surge = np.where(
        storm,
        rng.exponential(SURGE_MEAN, n),
        rng.normal(0, SURGE_NOISE, n),
    )
    hs = np.where(
        storm,
        rng.lognormal(np.log(HS_STORM), HS_SIGMA, n),
        rng.lognormal(np.log(HS_NORMAL), HS_SIGMA, n),
    )
    return tide, surge, hs, storm


def horizontal_offset(tide, surge, hs, correct_tide=False, z_target=0.0):
    """Deslocamento horizontal da linha d'água, em metros (+ = mar)."""
    water_level = tide + surge
    runup = RUNUP_COEF * hs
    offset = (water_level / TAN_BETA) - (runup / TAN_BETA)
    if correct_tide:
        offset = offset - (tide - z_target) / TAN_BETA
    return offset


def simulate(strategy, rng, hs_screen=None):
    """Posições anuais estimadas da linha de costa, em metros."""
    positions = np.empty(N_YEARS)
    for year in range(N_YEARS):
        truth = TRUE_TREND * year
        if strategy == "janela_1_cena":
            # janela absoluta estreita: sorteia-se até achar 1 cena dentro
            for _ in range(200):
                tide, surge, hs, _ = draw_scenes(1, rng)
                if 0.20 <= tide[0] + 0.0 <= 0.45:  # janela de 0,25 m
                    break
            off = horizontal_offset(tide, surge, hs)
            est = truth + off[0] + rng.normal(0, THRESHOLD_ERROR)
        else:
            tide, surge, hs, _ = draw_scenes(N_PER_YEAR, rng)
            keep = np.ones(tide.size, dtype=bool)
            if strategy in ("mediana_janela", "mediana_corrigida_janela"):
                low, high = np.quantile(tide, [0.25, 0.75])
                keep = (tide >= low) & (tide <= high)
            if hs_screen is not None:
                keep &= hs <= hs_screen
            if keep.sum() == 0:
                keep = np.ones(tide.size, dtype=bool)
            corrected = strategy.startswith("mediana_corrigida")
            off = horizontal_offset(
                tide[keep], surge[keep], hs[keep], correct_tide=corrected
            )
            noise = rng.normal(0, THRESHOLD_ERROR, off.size)
            est = truth + float(np.median(off + noise))
        positions[year] = est
    return positions


def trend(positions):
    years = np.arange(positions.size)
    slope, _ = np.polyfit(years, positions, 1)
    return slope


def main():
    strategies = {
        "1 cena/ano, janela absoluta": dict(strategy="janela_1_cena"),
        "mediana de 15, sem janela": dict(strategy="mediana_simples"),
        "mediana de 15, janela 50%": dict(strategy="mediana_janela"),
        "mediana + correcao de mare": dict(strategy="mediana_corrigida"),
        "mediana + correcao + Hs<2m": dict(
            strategy="mediana_corrigida", hs_screen=2.0
        ),
    }

    print(f"{'estrategia':30s} {'erro pos.':>10s} {'vies pos.':>10s} "
          f"{'erro tend.':>11s} {'deteccao':>9s}")
    print("-" * 75)
    for label, kwargs in strategies.items():
        errs, biases, trends = [], [], []
        for run in range(N_RUNS):
            rng = np.random.default_rng(1000 + run)
            pos = simulate(rng=rng, **kwargs)
            truth = TRUE_TREND * np.arange(N_YEARS)
            resid = pos - truth
            # vies = deslocamento medio; erro = dispersao em torno dele
            biases.append(resid.mean())
            errs.append(resid.std())
            trends.append(trend(pos))
        trends = np.asarray(trends)
        # fracao de realizacoes em que a tendencia estimada tem o sinal
        # correto e magnitude dentro de 50% da verdadeira
        detect = np.mean(
            (trends < 0) & (np.abs(trends - TRUE_TREND) < 0.5 * abs(TRUE_TREND))
        )
        print(
            f"{label:30s} {np.mean(errs):8.1f} m {np.mean(biases):+9.1f} m "
            f"{np.std(trends):8.3f} m/a {detect:8.0%}"
        )

    print()
    print("erro pos. = dispersao da posicao anual em torno da verdade")
    print("vies pos. = deslocamento medio sistematico (a mediana NAO remove)")
    print("erro tend. = desvio padrao da tendencia estimada (verdade "
          f"{TRUE_TREND:+.2f} m/ano)")
    print("deteccao  = fracao de realizacoes que recuperam a tendencia "
          "com sinal certo e erro < 50%")


if __name__ == "__main__":
    main()
