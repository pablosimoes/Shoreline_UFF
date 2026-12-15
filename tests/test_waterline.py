"""Testes da extração da linha d'água, sobre cenas sintéticas."""

from __future__ import annotations

import numpy as np
import pytest
from rasterio.transform import from_origin

from costa_br.imagery import C2_SR_OFFSET, C2_SR_SCALE, Grid, qa_mask, target_grid
from costa_br.waterline import (
    UNIMODAL_FLOOR,
    bimodality,
    clean_binary,
    compute_threshold,
    extract_waterline,
)

RES = 30.0
LADO = 240
LAND, WATER, SL, SW = -0.35, 0.40, 0.12, 0.08


def grade():
    return Grid(
        crs="EPSG:32723",
        transform=from_origin(600000, 7500000, RES, RES),
        width=LADO,
        height=LADO,
        resolution=RES,
    )


def praia_sintetica(fracao_terra=0.30, seed=7, ruido=True):
    """Praia reta com transição de um pixel, posição conhecida."""
    xs = 600000 + (np.arange(LADO) + 0.5) * RES
    x_verdadeiro = 600000 + fracao_terra * LADO * RES + 14.5
    fracao_agua = np.clip((xs - x_verdadeiro) / RES + 0.5, 0, 1)
    campo = np.tile(fracao_agua, (LADO, 1))
    mndwi = campo * WATER + (1 - campo) * LAND
    if ruido:
        rng = np.random.default_rng(seed)
        mndwi = mndwi + rng.normal(0, 1, campo.shape) * (
            campo * SW + (1 - campo) * SL
        )
    return mndwi.astype("float32"), x_verdadeiro


def test_contorno_subpixel_bate_melhor_que_meio_pixel():
    """O ganho central: erro bem abaixo de meio pixel."""
    mndwi, x_verdadeiro = praia_sintetica()
    linhas, _, _, _ = extract_waterline(
        mndwi, grade(), min_waterbody_area=3e5, min_island_area=3e5,
        valid=np.ones_like(mndwi, dtype=bool),
    )
    assert len(linhas) >= 1
    maior = max(linhas.geometry, key=lambda g: g.length)
    x = np.asarray(maior.coords)[:, 0]
    erro = float(np.median(np.abs(x - x_verdadeiro)))
    assert erro < RES / 5.0, f"erro mediano {erro:.1f} m"


@pytest.mark.parametrize("fracao_terra", [0.10, 0.25, 0.50, 0.75, 0.90])
def test_robusto_a_proporcao_agua_terra(fracao_terra):
    """Classes bem separadas: o limiar não migra com a proporção."""
    mndwi, x_verdadeiro = praia_sintetica(fracao_terra=fracao_terra)
    linhas, _, limiares, _ = extract_waterline(
        mndwi, grade(), min_waterbody_area=3e5, min_island_area=3e5,
        valid=np.ones_like(mndwi, dtype=bool),
    )
    ideal = 0.5 * (LAND + WATER)
    assert abs(limiares.value - ideal) < 0.10
    maior = max(linhas.geometry, key=lambda g: g.length)
    x = np.asarray(maior.coords)[:, 0]
    assert float(np.median(np.abs(x - x_verdadeiro))) < RES / 3.0


def test_separabilidade_denuncia_cena_homogenea():
    """Sem água, ou sem terra, o Otsu é arbitrário e isso tem de aparecer."""
    mndwi, _ = praia_sintetica()
    boa = bimodality(mndwi, 0.5 * (LAND + WATER))
    assert boa > 0.8

    rng = np.random.default_rng(1)
    so_agua = (WATER + rng.normal(0, SW, (100, 100))).astype("float32")
    limiares = compute_threshold(so_agua)
    assert bimodality(so_agua, limiares.value) < 0.1


def test_piso_unimodal_da_separabilidade():
    """A razão bruta tem piso 2/pi para dado unimodal; a reescala tira isso.

    Sem a reescala, uma cena de puro ruído devolveria 0,637 e passaria por
    "razoavelmente bimodal" em qualquer limiar ingênuo.
    """
    rng = np.random.default_rng(0)
    unimodal = rng.normal(0.4, 0.08, (200, 200)).astype("float32")
    limiares = compute_threshold(unimodal)
    bruta = bimodality(unimodal, limiares.value, raw=True)
    escalada = bimodality(unimodal, limiares.value)
    assert bruta == pytest.approx(UNIMODAL_FLOOR, abs=0.02)
    assert escalada < 0.05


def test_limpeza_remove_lagoa_e_ilha():
    agua = np.zeros((100, 100), dtype=bool)
    agua[20:80, 50:] = True
    agua[30, 10] = agua[31, 10] = True          # lagoa de 2 px
    agua[40:42, 60:62] = False                   # ilha de 4 px
    limpa = clean_binary(
        agua, pixel_area=RES**2,
        min_waterbody_area=10 * RES**2, min_island_area=10 * RES**2,
    )
    assert not limpa[30, 10]
    assert limpa[40, 60]
    assert limpa[50, 70]


def test_nao_desenha_linha_sobre_nuvem():
    """Onde não há dado, não pode nascer linha."""
    mndwi, _ = praia_sintetica()
    valido = np.ones_like(mndwi, dtype=bool)
    valido[:120, :] = False                       # metade norte sob nuvem
    mndwi = np.where(valido, mndwi, np.nan).astype("float32")

    linhas, _, _, _ = extract_waterline(
        mndwi, grade(), min_waterbody_area=3e5, min_island_area=3e5,
        valid=valido,
    )
    if len(linhas) == 0:
        return
    ys = np.concatenate([np.asarray(g.coords)[:, 1] for g in linhas.geometry])
    limite = 7500000 - 120 * RES
    assert ys.max() <= limite + RES, "linha extrapolou para a área nublada"


def test_poucos_pixels_cai_no_limiar_fixo():
    minusculo = np.full((10, 10), 0.3, dtype="float32")
    limiares = compute_threshold(minusculo, fallback=0.0)
    assert limiares.method == "fallback"
    assert limiares.value == 0.0


def test_mascara_qa_segue_os_bits_do_collection_2():
    qa = np.array([[0, 1 << 3, 1 << 6, (1 << 1) | (1 << 6)]], dtype="uint16")
    usavel = qa_mask(qa)
    assert usavel[0, 0]          # nada marcado
    assert not usavel[0, 1]      # nuvem
    assert usavel[0, 2]          # bit 6 (clear) não é motivo de descarte
    assert not usavel[0, 3]      # dilated cloud


def test_fator_de_escala_do_collection_2():
    """DN 20000 corresponde a ~0,35 de reflectância."""
    assert 20000 * C2_SR_SCALE + C2_SR_OFFSET == pytest.approx(0.35, abs=1e-9)


def test_grade_alinhada_e_em_utm_do_local():
    g = target_grid((-43.30, -22.98, -43.10, -22.80), resolution=30.0)
    assert g.crs == "EPSG:32723"      # fuso 23 sul, costa do RJ
    assert g.width > 0 and g.height > 0
    assert g.transform.c % 30.0 == pytest.approx(0.0)
    assert g.transform.f % 30.0 == pytest.approx(0.0)
