import numpy as np
import pytest

import motor_escoria as m

FASES = m.SlagPhaseModel()
CARRY = np.array([15, 35, 8, 25, 10, 7, 0]) * 5.0  # 500 kg
# Cal, dolomita, espato
COMPS = np.array(
    [[0, 92, 0, 0, 0, 0, 0], [0, 55, 35, 0, 0, 0, 0], [0, 0, 0, 10, 0, 0, 85]]
).T / 100.0
COSTOS = [0.12, 0.15, 0.25]


def base():
    return CARRY + m.desoxidacion(100_000, 450, CARRY, 30, 37.5, 80, 0.5, 0.8)


def resolver(**kw):
    args = dict(b2=2, mgo=8, caf2_max=5, masa=1500, liq_min=60, por_costo=False)
    args.update(kw)
    return m.optimizar_restricciones(FASES, base(), COMPS, COSTOS, **args)


def test_parse_num():
    assert m.parse_num("9,5") == 9.5
    assert m.parse_num("") == 0
    for malo in ("abc", "-1", "nan"):
        with pytest.raises(ValueError, match="Al"):
            m.parse_num(malo, "Al")


def test_desoxidacion_conserva_oxigeno():
    d = m.desoxidacion(100_000, 450, CARRY, 30, 37.5, 80, 0.5, 1.0)
    O = [16 / 71.844, 0, 0, 32 / 60.0843, 48 / 101.961, 16 / 70.937, 0]
    assert np.dot(d, O) == pytest.approx(45, rel=1e-3)  # el O disuelto


def test_viscosidad_en_pa_s_y_continua():
    # Escoria típica de alto horno a 1500 °C: décimas de Pa·s
    bf = {"CaO": 40, "SiO2": 35, "Al2O3": 15, "MgO": 10}
    assert 0.1 < m.urbain_modified(bf, [1500]).mu_Pa_s[0] < 1
    con_mn = m.urbain_modified({**bf, "MnO": 0.01}, [1500]).mu_Pa_s[0]
    assert con_mn == pytest.approx(m.urbain_modified(bf, [1500]).mu_Pa_s[0], rel=0.01)


@pytest.mark.parametrize("caf2_max", [3, 4, 5, 8])
def test_respeta_restricciones(caf2_max):
    s = resolver(caf2_max=caf2_max, liq_min=50)
    kg = base() + COMPS @ s.x
    assert s.pct["CaF2"] <= caf2_max + 0.01
    assert s.pct["MgO"] >= 7.99
    assert s.pct["CaO"] / s.pct["SiO2"] >= 1.99
    assert kg.sum() >= 1499
    assert s.liquido >= 49.9


def test_sin_diagrama_intermedio_de_caf2():
    with pytest.raises(ValueError, match="No hay diagrama"):
        resolver(caf2_max=2)


def test_error_dice_liquido_alcanzable():
    with pytest.raises(ValueError, match="líquido llega a"):
        resolver(liq_min=95)


def test_error_dice_restriccion_incompatible():
    with pytest.raises(ValueError, match="relaja MgO"):
        resolver(mgo=45)


def test_error_sin_fuente_de_caf2():
    with pytest.raises(ValueError, match="no alcanzan 3% de CaF2"):
        m.optimizar_restricciones(
            FASES, base(), COMPS[:, :2], COSTOS[:2], 2, 8, 5, 1500, 60, False
        )


@pytest.mark.parametrize("por_costo", [False, True])
def test_optimo_contra_malla(por_costo):
    """Con líquido activo, ningún punto de una malla fina mejora al solver."""
    comps = np.column_stack([COMPS[:, :2], [0, 0.05, 0, 0.05, 0.85, 0, 0]])  # alúmina
    costos = np.array([0.12, 0.15, 0.6])
    s = m.optimizar_restricciones(
        FASES, base(), comps, costos, 2, 8, 0, 1500, 85, por_costo
    )
    assert s.liquido >= 84.9
    c = costos if por_costo else np.ones(3)
    mejor = np.inf
    b = base()
    for x in np.stack(
        np.meshgrid(np.arange(0, 1001, 25), np.arange(150, 401, 10), np.arange(0, 601, 15)), -1
    ).reshape(-1, 3):
        if c @ x >= min(mejor, c @ s.x):
            continue
        kg = b + comps @ x
        p = m.composicion(b, comps, x)
        if (kg.sum() >= 1500 and p["MgO"] >= 8 and kg[1] >= 2 * kg[3]
                and FASES.predict_liquid(p, "economy") >= 85):
            mejor = c @ x
    assert c @ s.x <= mejor * 1.005


def test_exacto_recupera_mezcla_conocida():
    x0 = np.array([400.0, 250.0, 60.0])
    pct = m.composicion(base(), COMPS, x0)
    s = m.optimizar_exacto(FASES, base(), COMPS, COSTOS, list(pct.values()), 1000, False)
    np.testing.assert_allclose(s.x, x0, rtol=0.03)
