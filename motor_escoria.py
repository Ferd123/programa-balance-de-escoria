"""Motor de cálculo del balance de escoria (sin interfaz gráfica)."""

import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import linprog, minimize

OXIDES = ["FeO", "CaO", "MgO", "SiO2", "Al2O3", "MnO", "CaF2"]
FEO, CAO, MGO, SIO2, AL2O3, MNO, CAF2 = range(7)


def resource_path(relative_path):
    """Ruta absoluta al recurso; funciona en desarrollo y con PyInstaller."""
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


def parse_num(val, nombre="valor"):
    """Convierte texto a número >= 0. Acepta coma decimal ("9,5")."""
    txt = str(val if val is not None else "").strip().replace(",", ".")
    try:
        num = float(txt or 0)
    except ValueError:
        num = math.nan
    if not math.isfinite(num) or num < 0:
        raise ValueError(f"{nombre}: '{val}' no es un número válido")
    return num


# =============================================================================
# 1. MODELO DE VISCOSIDAD DE URBAIN
# =============================================================================

A_ALL = np.array([13.2, 30.5, -40.4, 60.8], dtype=float)
B_MG = np.array([15.9, -54.1, 138.0, -99.8], dtype=float)
B_CA = np.array([41.5, -117.2, 232.1, -156.4], dtype=float)
B_MN = np.array([20.0, 26.0, -110.3, 64.3], dtype=float)
C_MG = np.array([-18.6, 33.0, -112.0, 97.6], dtype=float)
C_CA = np.array([-45.0, 130.0, -298.6, 213.6], dtype=float)
C_MN = np.array([-25.6, -56.0, 186.2, -104.6], dtype=float)

MW: Dict[str, float] = {
    "SiO2": 60.0843,
    "Al2O3": 101.961,
    "CaO": 56.077,
    "MgO": 40.304,
    "FeO": 71.844,
    "Fe2O3": 159.688,
    "MnO": 70.937,
    "TiO2": 79.866,
    "Na2O": 61.979,
    "K2O": 94.196,
    "H2O": 18.01528,
    "P2O5": 141.943,
    "CaF2": 78.07,
    "O": 16.00,
    "Al": 53.96,
    "Si": 28.09,
    "Mn": 54.94,
    "S": 32.06,
    "P": 30.97,
}

ORDER = [
    "SiO2",
    "Al2O3",
    "CaO",
    "MgO",
    "FeO",
    "Fe2O3",
    "MnO",
    "TiO2",
    "Na2O",
    "K2O",
    "H2O",
    "P2O5",
]


@dataclass(frozen=True)
class UrbainResult:
    wt_norm: Dict[str, float]
    X: Dict[str, float]
    XG: float
    XA: float
    XM: float
    X_ratio: float
    alpha: float
    B_each: Dict[str, float]
    B_mean: float
    T_C: np.ndarray
    T_K: np.ndarray
    mu_Pa_s: np.ndarray


def normalize_wt_percent(wt: Dict[str, float]) -> Dict[str, float]:
    s = sum(wt.get(ox, 0.0) for ox in ORDER)
    if s <= 0:
        return {ox: 0.0 for ox in ORDER}
    return {ox: 100.0 * wt.get(ox, 0.0) / s for ox in ORDER}


def wt_to_mole_fractions(wt_norm: Dict[str, float]) -> Dict[str, float]:
    n = np.array([wt_norm[ox] / MW[ox] for ox in ORDER], dtype=float)
    nt = float(n.sum())
    if nt <= 0:
        return {ox: 0.0 for ox in ORDER}
    Xvec = n / nt
    return {ox: float(Xvec[i]) for i, ox in enumerate(ORDER)}


def calc_B_from_coeff(a, b, c, alpha, XG) -> float:
    Bi = a + b * alpha + c * (alpha**2)
    B0, B1, B2, B3 = (float(Bi[0]), float(Bi[1]), float(Bi[2]), float(Bi[3]))
    return B0 + B1 * XG + B2 * (XG**2) + B3 * (XG**3)


def urbain_modified(
    wt_in: Dict[str, float], T_C: Sequence[float]
) -> Optional[UrbainResult]:
    try:
        wt_norm = normalize_wt_percent(wt_in)
        X = wt_to_mole_fractions(wt_norm)
        XG = X["SiO2"] + X["P2O5"]
        XA = X["Al2O3"] + X["Fe2O3"]
        XM = sum(X[ox] for ox in ["CaO", "MgO", "MnO", "Na2O", "K2O", "FeO", "TiO2"])
        denom = XA + XM
        if denom <= 0:
            return None
        X_ratio = XG / (XG + XA + XM)
        alpha = XM / (XA + XM)
        B_each = {}
        if wt_in.get("MgO", 0.0) > 0:
            B_each["B_Mg"] = calc_B_from_coeff(A_ALL, B_MG, C_MG, alpha, XG)
        if wt_in.get("CaO", 0.0) > 0:
            B_each["B_Ca"] = calc_B_from_coeff(A_ALL, B_CA, C_CA, alpha, XG)
        if wt_in.get("MnO", 0.0) > 0:
            B_each["B_Mn"] = calc_B_from_coeff(A_ALL, B_MN, C_MN, alpha, XG)
        if not B_each:
            return None
        # B global ponderado por fracción molar de cada modificador (Urbain)
        pesos = {"B_Mg": X["MgO"], "B_Ca": X["CaO"], "B_Mn": X["MnO"]}
        B_mean = float(
            sum(pesos[k] * b for k, b in B_each.items())
            / sum(pesos[k] for k in B_each)
        )
        T_C_arr = np.array(T_C, dtype=float).reshape(-1)
        T_K_arr = T_C_arr + 273.15
        A = math.exp(-(0.29 * B_mean + 11.57))
        # Con estas constantes la ecuación da poise; 1 poise = 0.1 Pa·s
        mu_Pa_s = 0.1 * A * T_K_arr * np.exp(1000.0 * B_mean / T_K_arr)
        return UrbainResult(
            wt_norm,
            X,
            float(XG),
            float(XA),
            float(XM),
            float(X_ratio),
            float(alpha),
            B_each,
            B_mean,
            T_C_arr,
            T_K_arr,
            mu_Pa_s,
        )
    except Exception:
        return None


# =============================================================================
# 2. MODELO DE FASES (CSV)
# =============================================================================


class SlagPhaseModel:
    def __init__(self):
        self.models = {}
        self.load_models()

    def load_models(self):
        # Load Base Model (No CaF2)
        self.models["base"] = self._load_from_csv(
            resource_path("liquid_ratio_cleaned.csv"), "Base"
        )
        # Load Fluidized Model (5% CaF2)
        self.models["caf2"] = self._load_from_csv(
            resource_path("liquid_ratio_cleaned_5CaF2.csv"), "5% CaF2"
        )

    def _load_from_csv(self, path, name):
        try:
            df = pd.read_csv(path)
            df.columns = [c.strip() for c in df.columns]
            col_al = next((c for c in df.columns if "Alumina" in c), None)
            col_si = next((c for c in df.columns if "Silica" in c), None)
            col_liq = next((c for c in df.columns if "Liquid" in c), None)

            if col_al and col_si and col_liq:
                points = df[[col_al, col_si]].values
                values = df[col_liq].values
                # Create interpolator
                model = LinearNDInterpolator(points, values)
                return {
                    "name": name,
                    "df": df[[col_al, col_si, col_liq]].copy(),
                    "model": model,
                    "valid": True,
                }
        except Exception as e:
            raise RuntimeError(f"No se pudo cargar el diagrama {name} ({path}): {e}")

        raise RuntimeError(f"Columnas no reconocidas en el diagrama {name} ({path})")

    def get_model(self, strategy="economy"):
        # Returns: (model, dataframe, ternary_max, system_name)
        # Strategy: "economy" -> Base Model
        # Strategy: "fluidized" -> CaF2 Model

        if strategy == "fluidized" and self.models.get("caf2", {}).get("valid"):
            data = self.models["caf2"]
            return data["model"], data["df"], 85.0, "Sistema 5% CaF2"

        # Default to base (Economy)
        data = self.models.get("base", {})
        if data.get("valid"):
            return data["model"], data["df"], 90.0, "Sistema Base"

        return None, None, 90.0, "Sin Datos"

    def predict_liquid(self, pct, strategy):
        """% líquido para una composición {óxido: %}.

        Los diagramas son cortes con CaO+SiO2+Al2O3 = 90 (base) u 85 (5% CaF2),
        así que la composición se escala a esa suma, igual que el punto graficado.
        """
        model, _, ternary_max, _ = self.get_model(strategy)
        suma = pct["CaO"] + pct["SiO2"] + pct["Al2O3"]
        if model is None or suma <= 0:
            return 0.0
        k = ternary_max / suma
        val = float(model(pct["Al2O3"] * k, pct["SiO2"] * k))
        return 0.0 if math.isnan(val) else val * 100.0


# =============================================================================
# 3. DESOXIDACIÓN
# =============================================================================


def desoxidacion(
    kg_acero, ppm_O, carry_kg, kg_Al, kg_Si, kg_Mn, gamma, f_cap
) -> np.ndarray:
    """Cambio en kg de cada óxido por la desoxidación. Prioridad Al > Si > Mn."""
    kg_O_dis = kg_acero * ppm_O / 1e6
    O_carry = gamma * (
        carry_kg[FEO] * MW["O"] / MW["FeO"] + carry_kg[MNO] * MW["O"] / MW["MnO"]
    )
    O_rem = kg_O_dis + O_carry

    O_Al = min(O_rem, kg_Al * 48.0 / 53.96)
    O_rem -= O_Al
    O_Si = min(O_rem, kg_Si * 32.0 / MW["Si"])
    O_rem -= O_Si
    O_Mn = min(O_rem, kg_Mn * MW["O"] / MW["Mn"])

    # Primero se consume el O disuelto; el resto sale de FeO/MnO del carry-over
    O_de_escoria = max(0.0, O_Al + O_Si + O_Mn - kg_O_dis)
    frac = gamma * O_de_escoria / O_carry if O_carry > 0 else 0.0

    d = np.zeros(len(OXIDES))
    d[FEO] = -carry_kg[FEO] * frac
    d[MNO] = -carry_kg[MNO] * frac + f_cap * O_Mn * MW["MnO"] / MW["O"]
    d[SIO2] = f_cap * O_Si * MW["SiO2"] / 32.0
    d[AL2O3] = f_cap * O_Al * MW["Al2O3"] / 48.0
    return d


# =============================================================================
# 4. OPTIMIZACIÓN DE ADICIONES
# =============================================================================

CAF2_MAX_BASE = 0.5  # hasta aquí se considera válido el diagrama sin CaF2
CAF2_MIN_FLUID = 3.0  # rango en que se usa el diagrama de 5% CaF2
CAF2_MAX_FLUID = 8.0


@dataclass
class Solucion:
    x: np.ndarray  # kg de cada material
    pct: Dict[str, float]
    liquido: float
    modelo: str  # "economy" | "fluidized"
    estrategia: str


def composicion(base, comps, x) -> Dict[str, float]:
    kg = base + comps @ x
    return dict(zip(OXIDES, kg / kg.sum() * 100.0))


def _restricciones(base, comps, b2, mgo, caf2_min, caf2_max, masa):
    """Restricciones lineales G·x + h >= 0 (en kg), con su nombre."""
    unos = np.ones(len(OXIDES))
    e = np.eye(len(OXIDES))
    filas = [
        (f"B2 >= {b2:g}", e[CAO] - b2 * e[SIO2], 0.0),
        (f"MgO >= {mgo:g}%", e[MGO] - mgo / 100 * unos, 0.0),
        (f"CaF2 <= {caf2_max:g}%", caf2_max / 100 * unos - e[CAF2], 0.0),
        (f"CaF2 >= {caf2_min:g}%", e[CAF2] - caf2_min / 100 * unos, 0.0),
        (f"masa >= {masa:g} kg", unos, -masa),
    ]
    nombres = [f[0] for f in filas]
    G = np.array([f[1] @ comps for f in filas])
    h = np.array([f[1] @ base + f[2] for f in filas])
    return nombres, G, h


def _resolver(modelo, fases, base, comps, c, G, h, liq_min, masa):
    """Devuelve (x, líquido, máximo líquido visto). x es None si no se alcanza."""
    n = comps.shape[1]
    lp = linprog(c, A_ub=-G, b_ub=h, bounds=[(0, None)] * n)
    if lp.status != 0:
        return None, 0.0, None

    def liquido(x):
        return fases.predict_liquid(composicion(base, comps, x), modelo)

    # Si el mínimo sin restricción de líquido ya cumple, es el óptimo global
    if liquido(lp.x) >= liq_min:
        return lp.x, liquido(lp.x), liquido(lp.x)

    # El líquido no es lineal (y es plano fuera del diagrama), así que se arranca
    # desde muchos puntos factibles en vez de uno solo.
    tope = 3.0 * max(masa, base.sum(), 1.0)
    G2 = np.vstack([G, -comps.sum(axis=0)])
    h2 = np.append(h, tope - base.sum())
    rng = np.random.default_rng(0)
    vertices = [lp.x]
    for d in np.vstack([np.eye(n), -np.eye(n), rng.normal(size=(30, n))]):
        r = linprog(d, A_ub=-G2, b_ub=h2, bounds=[(0, None)] * n)
        if r.status == 0:
            vertices.append(r.x)
    V = np.array(vertices)
    puntos = np.vstack([V, rng.dirichlet(np.full(len(V), 0.3), size=300) @ V])
    liqs = np.array([liquido(p) for p in puntos])

    esc = max(masa, base.sum(), 1.0)
    cons = [
        {"type": "ineq", "fun": lambda z: G @ z + h / esc, "jac": lambda z: G},
    ]

    def slsqp(f, z0, extra=()):
        return minimize(
            f, z0, bounds=[(0, None)] * n, constraints=cons + list(extra),
            method="SLSQP", options={"maxiter": 100},
        ).x * esc

    def factible(x):
        return (x >= -1e-6).all() and (G @ x + h >= -1e-4 * esc).all()

    # Mejora local del líquido máximo
    mejor = puntos[liqs.argmax()]
    cand = slsqp(lambda z: -liquido(z * esc) / 100, mejor / esc)
    if factible(cand) and liquido(cand) > liqs.max():
        puntos, liqs = np.vstack([puntos, cand]), np.append(liqs, liquido(cand))
    liq_max = float(liqs.max())

    ok = puntos[liqs >= liq_min]
    if len(ok) == 0:
        return None, 0.0, liq_max
    ok = ok[np.argsort(ok @ c)]
    mejor = ok[0]
    lc = {"type": "ineq", "fun": lambda z: (liquido(z * esc) - liq_min) / 100}
    for p in ok[:6]:
        x = np.maximum(slsqp(lambda z: c @ z, p / esc, [lc]), 0.0)
        if factible(x) and liquido(x) >= liq_min - 0.05 and c @ x < c @ mejor:
            mejor = x
    return mejor, liquido(mejor), liq_max


def _diagnostico(nombres, G, h, c):
    """Qué restricciones, al quitarlas de una en una, vuelven factible el problema."""
    culpables = []
    for i, nombre in enumerate(nombres):
        k = np.arange(len(nombres)) != i
        r = linprog(c, A_ub=-G[k], b_ub=h[k], bounds=[(0, None)] * G.shape[1])
        if r.status == 0:
            culpables.append(nombre)
    if len(culpables) == 1 and culpables[0].startswith("CaF2 >="):
        return f"tus materiales no alcanzan {culpables[0][8:]} de CaF2"
    if culpables:
        return "no se cumple todo a la vez; relaja " + " o ".join(culpables)
    return "varias restricciones son incompatibles con estos materiales"


def optimizar_restricciones(
    fases, base, comps, costos, b2, mgo, caf2_max, masa, liq_min, por_costo
) -> Solucion:
    """Mínima adición (o costo) que cumple las restricciones.

    Intenta primero sin fluorita; si no se puede, con CaF2 entre 3% y el máximo
    que permite el usuario.
    """
    c = np.asarray(costos, float) if por_costo else np.ones(comps.shape[1])
    pases = [("economy", "Sin fluorita", 0.0, min(CAF2_MAX_BASE, caf2_max))]
    if caf2_max >= CAF2_MIN_FLUID:
        pases.append(
            (
                "fluidized",
                f"Con fluorita (mín {CAF2_MIN_FLUID:g}% CaF2)",
                CAF2_MIN_FLUID,
                min(CAF2_MAX_FLUID, caf2_max),
            )
        )

    motivos = []
    for modelo, estrategia, cmin, cmax in pases:
        nombres, G, h = _restricciones(base, comps, b2, mgo, cmin, cmax, masa)
        x, liq, liq_max = _resolver(modelo, fases, base, comps, c, G, h, liq_min, masa)
        if x is not None:
            return Solucion(x, composicion(base, comps, x), liq, modelo, estrategia)
        etiqueta = "Sin fluorita" if modelo == "economy" else "Con fluorita"
        if liq_max is None:
            motivos.append(f"{etiqueta}: {_diagnostico(nombres, G, h, c)}")
        else:
            motivos.append(
                f"{etiqueta}: el líquido llega a ~{liq_max:.0f}% y pides {liq_min:g}%"
            )
    if CAF2_MAX_BASE < caf2_max < CAF2_MIN_FLUID:
        motivos.append(
            f"No hay diagrama para CaF2 entre {CAF2_MAX_BASE:g}% y "
            f"{CAF2_MIN_FLUID:g}%: sube % CaF2 máx a {CAF2_MIN_FLUID:g}% o más"
        )
    raise ValueError("Sin solución. " + ". ".join(motivos))


def optimizar_exacto(fases, base, comps, costos, objetivo, masa, por_costo) -> Solucion:
    """Adición cuya composición final se acerca más a `objetivo` (%)."""
    objetivo = np.asarray(objetivo, float)
    if objetivo.sum() <= 0:
        raise ValueError("Captura la composición objetivo")
    n = comps.shape[1]
    esc = max(masa, base.sum(), 1.0)
    rend = comps.sum(axis=0)
    costos = np.asarray(costos, float)

    def f(z):
        kg = base + comps @ (z * esc)
        tot = kg.sum()
        if tot <= 0:
            return 1e6
        err = np.sum((kg / tot * 100 - objetivo) ** 2)
        return err + (1e-4 * costos @ (z * esc) if por_costo else 0.0)

    cons = {"type": "ineq", "fun": lambda z: rend @ z + (base.sum() - masa) / esc}
    rng = np.random.default_rng(0)
    inicios = [np.full(n, 1.0 / n)] + list(rng.dirichlet(np.ones(n), size=8) * 1.5)
    res = [
        minimize(f, z, bounds=[(0, None)] * n, constraints=[cons], method="SLSQP",
                 options={"maxiter": 300})
        for z in inicios
    ]
    res = [r for r in res if r.success and cons["fun"](r.x) >= -1e-6]
    if not res:
        raise ValueError(f"Sin solución: no se alcanza la masa mínima de {masa:g} kg")
    x = np.maximum(min(res, key=lambda r: r.fun).x, 0.0) * esc

    pct = composicion(base, comps, x)
    dev = np.abs(np.array([pct[ox] for ox in OXIDES]) - objetivo)
    estrategia = "Objetivo exacto"
    if dev.max() > 0.5:
        i = int(dev.argmax())
        estrategia += f" (desviación media {dev.mean():.1f}%, peor: {OXIDES[i]} {dev[i]:.1f}%)"
    modelo = "fluidized" if pct["CaF2"] > 2.0 else "economy"
    return Solucion(x, pct, fases.predict_liquid(pct, modelo), modelo, estrategia)
