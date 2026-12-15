"""Compara 'uma cena por ano, melhor maré' contra 'mediana anual'.

A pergunta: para uma série temporal de linhas de costa, é melhor escolher
por ano a imagem de maré mais próxima do alvo, ou compor a mediana de todas
as imagens aproveitáveis do ano?

COMO ISTO MEDE QUAL É MELHOR, SEM VERDADE DE CAMPO
--------------------------------------------------
Usa-se o **deslocamento interanual**: a distância mediana entre a linha de
um ano e a do ano seguinte.

A costa muda devagar. Numa praia com tendência de meio metro por ano, o
deslocamento interanual VERDADEIRO é de meio metro. Tudo que for medido
acima disso é ruído do método — erro de limiar, espraiamento, maré
residual, nuvem. Então, entre dois métodos aplicados à MESMA costa e ao
MESMO período, **o que produzir menor deslocamento interanual é o menos
ruidoso**, e não é preciso saber onde a costa realmente estava.

A medida é cega à tendência de longo prazo: se a costa recua de fato, os
dois métodos registram esse recuo igualmente, e a diferença entre eles fica
sendo só o ruído.

CUSTO
-----
O modo 'median' baixa todas as cenas da janela; o 'best_tide' baixa
aproximadamente uma por ano. Comece com um intervalo curto.

    python comparar_selecao.py --config guanabara.json --inicio 2014 --fim 2025
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace

import numpy as np


def deslocamento_interanual(linhas, passo: float = 50.0) -> dict:
    """Distância entre a linha de cada ano e a do ano seguinte, em metros.

    Amostra pontos ao longo da linha de um ano e mede a distância até a
    geometria do ano seguinte. Devolve a mediana por par e o resumo.
    """
    from shapely.geometry import Point
    from shapely.ops import unary_union

    anos = sorted(linhas["year"].unique())
    por_par = {}
    for anterior, seguinte in zip(anos, anos[1:]):
        a = unary_union(list(linhas[linhas["year"] == anterior].geometry))
        b = unary_union(list(linhas[linhas["year"] == seguinte].geometry))
        if a.is_empty or b.is_empty:
            continue
        comprimento = a.length
        n = max(10, int(comprimento // passo))
        distancias = [
            b.distance(Point(a.interpolate(min(i * passo, comprimento))))
            for i in range(n + 1)
        ]
        por_par[(anterior, seguinte)] = float(np.median(distancias))

    valores = np.array(list(por_par.values()), dtype="float64")
    return {
        "por_par": por_par,
        "mediana": float(np.median(valores)) if valores.size else float("nan"),
        "media": float(valores.mean()) if valores.size else float("nan"),
        "maximo": float(valores.max()) if valores.size else float("nan"),
        "n_pares": int(valores.size),
    }


def resumir(resultado, rotulo: str) -> dict:
    import pandas as pd

    anual = pd.DataFrame(resultado.per_year)
    desloc = deslocamento_interanual(resultado.shorelines)
    return {
        "rotulo": rotulo,
        "anos": len(anual),
        "cenas_total": int(anual["n_scenes"].sum()),
        "cenas_por_ano": float(anual["n_scenes"].mean()),
        "limiar_desvio": float(anual["threshold"].std()),
        "separabilidade": float(anual["separability"].mean()),
        "desvio_mare": float(anual["tide_offset"].mean()),
        "deslocamento": desloc["mediana"],
        "deslocamento_max": desloc["maximo"],
        "_desloc": desloc,
        "_anual": anual,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--inicio", type=int, default=None)
    parser.add_argument("--fim", type=int, default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )

    from costa_br.pipeline import Config, run

    base = Config.from_json(args.config)
    if args.inicio:
        base = replace(base, year_start=args.inicio)
    if args.fim:
        base = replace(base, year_end=args.fim)

    print(f"\nperíodo: {base.year_start} a {base.year_end}")
    print(f"ROI: {base.bbox}\n")

    resumos = []
    for modo, rotulo in (
        ("best_tide", "1 cena/ano, melhor maré"),
        ("median", "mediana anual"),
    ):
        print(f"--- rodando: {rotulo}")
        config = replace(
            base,
            selection=modo,
            name=f"{base.name}_{modo}",
            output_dir=f"{base.output_dir}_{modo}",
        )
        resultado = run(config)
        if resultado.shorelines is None or len(resultado.per_year) < 2:
            print(f"    {rotulo}: não produziu série suficiente")
            return 1
        resumos.append(resumir(resultado, rotulo))
        print(f"    {len(resultado.per_year)} anos, "
              f"{resumos[-1]['cenas_total']} cenas usadas\n")

    print("=" * 72)
    print("COMPARAÇÃO")
    print("=" * 72)
    campos = [
        ("anos na série", "anos", "{:.0f}"),
        ("cenas usadas no total", "cenas_total", "{:.0f}"),
        ("cenas por ano", "cenas_por_ano", "{:.1f}"),
        ("desvio médio da maré ao alvo", "desvio_mare", "{:.3f} m"),
        ("desvio-padrão do limiar", "limiar_desvio", "{:.4f}"),
        ("separabilidade média", "separabilidade", "{:.2f}"),
        ("DESLOCAMENTO INTERANUAL (mediana)", "deslocamento", "{:.1f} m"),
        ("deslocamento interanual (máximo)", "deslocamento_max", "{:.1f} m"),
    ]
    print(f"{'':36s} {resumos[0]['rotulo']:>24s} {resumos[1]['rotulo']:>18s}")
    for nome, chave, formato in campos:
        a = formato.format(resumos[0][chave])
        b = formato.format(resumos[1][chave])
        print(f"{nome:36s} {a:>24s} {b:>18s}")

    print()
    melhor_mare = resumos[0]["desvio_mare"] < resumos[1]["desvio_mare"]
    menos_ruido = resumos[1]["deslocamento"] < resumos[0]["deslocamento"]
    razao = resumos[0]["deslocamento"] / max(resumos[1]["deslocamento"], 1e-9)

    print("LEITURA")
    if melhor_mare:
        print("- a seleção por melhor maré ENTREGA o que promete: as marés")
        print("  das cenas escolhidas estão mais próximas do alvo.")
    if menos_ruido:
        print(f"- mas a mediana anual tem deslocamento interanual {razao:.1f}x")
        print("  MENOR, ou seja, a série é menos ruidosa. O ganho de")
        print("  consistência de maré não compensou a perda de amostra.")
    else:
        print("- e também produz a série menos ruidosa neste sítio. Aqui a")
        print("  consistência de maré pesa mais que o tamanho da amostra:")
        print("  é o esperado em regime meso ou macro.")
    print()
    print("O deslocamento interanual é quase todo ruído: a costa não muda")
    print("dezenas de metros por ano. Menor é melhor.")

    print("\n--- deslocamento ano a ano (m)")
    pares = sorted(
        set(resumos[0]["_desloc"]["por_par"]) & set(resumos[1]["_desloc"]["por_par"])
    )
    print(f"{'par':14s} {'melhor maré':>14s} {'mediana':>12s}")
    for par in pares:
        a = resumos[0]["_desloc"]["por_par"][par]
        b = resumos[1]["_desloc"]["por_par"][par]
        marca = "" if b <= a else "   <- mediana pior"
        print(f"{par[0]}-{par[1]:<9d} {a:14.1f} {b:12.1f}{marca}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
