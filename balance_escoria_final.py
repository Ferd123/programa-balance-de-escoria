"""Interfaz gráfica del balance de escoria. El cálculo vive en motor_escoria.py."""

import base64
import io

import flet as ft
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from motor_escoria import (
    OXIDES,
    SlagPhaseModel,
    desoxidacion,
    optimizar_exacto,
    optimizar_restricciones,
    parse_num,
    urbain_modified,
)

BORDE = "white24"
TENUE = "white60"
ACENTO = "blue200"
FONDO_TARJETA = "white10"

CARRY_INICIAL = {"FeO": 15, "CaO": 35, "MgO": 8, "SiO2": 25, "Al2O3": 10, "MnO": 7}
MATERIALES_INICIALES = [
    ("Cal Viva", 0.12, {"CaO": 92}),
    ("Dolomita", 0.15, {"CaO": 55, "MgO": 35}),
    ("Espato", 0.25, {"CaF2": 85, "SiO2": 10}),
]


class CampoInvalido(ValueError):
    """Error de captura que sabe qué campo y qué pestaña hay que corregir."""

    def __init__(self, mensaje, campo, pestaña):
        super().__init__(mensaje)
        self.campo = campo
        self.pestaña = pestaña


def graficar_ternario(df, escala, pct) -> str:
    """Diagrama de fracción líquida con la escoria calculada, como data URI."""

    def xy(si, al):
        return (si + al / 2) / escala, (np.sqrt(3) / 2) * al / escala

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    x, y = xy(df.iloc[:, 1], df.iloc[:, 0])
    mapa = ax.tricontourf(x, y, df.iloc[:, 2] * 100, levels=15, cmap="inferno")
    barra = fig.colorbar(mapa, ax=ax, shrink=0.8)
    barra.set_label("% líquido", color="white")
    barra.ax.tick_params(colors="white")

    ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], "w-")
    ax.text(-0.02, -0.03, "CaO", color="white", ha="center", va="top")
    ax.text(1.02, -0.03, "SiO$_2$", color="white", ha="center", va="top")
    ax.text(0.5, 0.89, "Al$_2$O$_3$", color="white", ha="center", va="bottom")

    suma = pct["CaO"] + pct["SiO2"] + pct["Al2O3"]
    if suma > 0:
        k = escala / suma
        ax.plot(
            *xy(pct["SiO2"] * k, pct["Al2O3"] * k),
            "o",
            color="lime",
            markeredgecolor="black",
            markersize=12,
        )
    ax.set_aspect("equal")
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"


def tarjeta(titulo, controles, color=ACENTO, col=None):
    return ft.Container(
        content=ft.Column(
            [ft.Text(titulo, size=15, weight="bold", color=color), *controles],
            spacing=12,
        ),
        padding=16,
        border=ft.Border.all(1, "white12"),
        border_radius=10,
        col=col,
    )


def indicador(titulo, valor, nota="", color="white"):
    return ft.Container(
        ft.Column(
            [
                ft.Text(titulo, size=12, color=TENUE),
                ft.Text(valor, size=24, weight="bold", color=color),
                ft.Text(nota, size=11, color=TENUE),
            ],
            spacing=2,
        ),
        bgcolor=FONDO_TARJETA,
        padding=14,
        border_radius=10,
        col={"xs": 6, "md": 4, "lg": 2.4},
    )


def main(page: ft.Page):
    page.title = "Balance de Escoria v2.3"
    page.theme_mode = ft.ThemeMode.DARK
    page.window.width = 1350
    page.window.height = 900
    page.padding = 16

    fases = SlagPhaseModel()
    filas_material = []
    estado = {"calculado": False}

    # --- Captura -------------------------------------------------------------
    def al_cambiar(e=None):
        """Actualiza las sumas y avisa si los resultados ya no corresponden."""
        if e is not None and e.control in marcados:
            e.control.border_color = BORDE
            marcados.remove(e.control)
        actualizar_sumas()
        if estado["calculado"]:
            avisar("Cambiaste datos: vuelve a calcular.", "aviso")
        page.update()

    def al_salir(e):
        if not e.control.value:
            e.control.value = "0"
            e.control.update()

    marcados = []

    def campo(etiqueta, valor, ancho=130, ayuda=None, **extra):
        return ft.TextField(
            label=etiqueta,
            value=str(valor),
            width=ancho,
            tooltip=ayuda,
            text_size=14,
            border_color=BORDE,
            on_change=al_cambiar,
            on_blur=al_salir,
            on_submit=lambda e: calcular(),
            **extra,
        )

    def leer(control, pestaña=0, nombre=None):
        try:
            return parse_num(control.value, nombre or control.label)
        except ValueError as ex:
            raise CampoInvalido(str(ex), control, pestaña) from ex

    def leer_fraccion(control):
        valor = leer(control)
        if valor > 1:
            raise CampoInvalido(f"{control.label} va de 0 a 1", control, 0)
        return valor

    def sumar(campos):
        """Suma en %, o None si algún campo no es un número."""
        try:
            return sum(parse_num(c.value) for c in campos)
        except ValueError:
            return None

    def pintar_suma(texto, campos):
        total = sumar(campos)
        texto.value = "Suma: revisa los datos" if total is None else f"Suma: {total:.1f}%"
        mal = total is None or total > 100.5
        texto.color = "red300" if mal else TENUE

    # --- Pestaña 1: proceso --------------------------------------------------
    acero = campo("Acero (t)", 100)
    ox_disuelto = campo("O disuelto (ppm)", 450, 150)
    al_kg = campo("Al (kg)", 30)
    fesi_kg = campo("FeSi (kg)", 50)
    fesi_ley = campo("% Si", 75, 90)
    femn_kg = campo("FeMn (kg)", 100)
    femn_ley = campo("% Mn", 80, 90)
    gamma = campo(
        "Gamma (0 a 1)", 0.5, 130, "Fracción del FeO y MnO del carry-over que se reduce"
    )
    captura = campo(
        "Captura (0 a 1)",
        0.8,
        140,
        "Fracción de los productos de desoxidación que llega a la escoria",
    )

    carry_kg = campo("Masa (kg)", 500)
    carry = {ox: campo(f"% {ox}", CARRY_INICIAL.get(ox, 0), 92) for ox in OXIDES}
    suma_carry = ft.Text(size=12)

    min_masa = campo("Masa mín (kg)", 1500)
    temp = campo("Temp (°C)", 1600, 130, "Solo cambia la viscosidad")
    min_b2 = campo("B2 mín", 2.0, 130, "%CaO / %SiO2")
    min_mgo = campo("% MgO mín", 8.0)
    max_caf2 = campo("% CaF2 máx", 5.0)
    min_liq = campo("% líquido mín", 60)
    objetivo = {ox: campo(f"% {ox}", 0, 92) for ox in OXIDES}
    suma_objetivo = ft.Text(size=12)

    grupo_restricciones = ft.Row([min_b2, min_mgo, max_caf2, min_liq], wrap=True)
    grupo_objetivo = ft.Column(
        [ft.Row(list(objetivo.values()), wrap=True), suma_objetivo], visible=False
    )

    def cambiar_modo(e):
        exacto = modo.value == "exact"
        grupo_restricciones.visible = not exacto
        grupo_objetivo.visible = exacto
        al_cambiar()

    modo = ft.RadioGroup(
        content=ft.Row(
            [
                ft.Radio(value="constraints", label="Restricciones"),
                ft.Radio(value="exact", label="Objetivo exacto"),
            ],
            wrap=True,
        ),
        value="constraints",
        on_change=cambiar_modo,
    )
    por_costo = ft.Switch(
        label="Minimizar costo (apagado: minimiza kg)", value=False, on_change=al_cambiar
    )

    def subtitulo(texto):
        return ft.Text(texto, size=12, color=TENUE)

    columnas = {"xs": 12, "md": 6, "lg": 4}
    vista_proceso = ft.Column(
        [
            ft.ResponsiveRow(
                [
                    tarjeta(
                        "Acero y desoxidación",
                        [
                            ft.Row([acero, ox_disuelto], wrap=True),
                            subtitulo("Adiciones (reaccionan en orden Al > Si > Mn)"),
                            ft.Row([al_kg], wrap=True),
                            ft.Row([fesi_kg, fesi_ley], wrap=True),
                            ft.Row([femn_kg, femn_ley], wrap=True),
                            subtitulo("Calibración"),
                            ft.Row([gamma, captura], wrap=True),
                        ],
                        col=columnas,
                    ),
                    tarjeta(
                        "Escoria de carry-over",
                        [carry_kg, ft.Row(list(carry.values()), wrap=True), suma_carry],
                        color="orange200",
                        col=columnas,
                    ),
                    tarjeta(
                        "Qué escoria quieres",
                        [
                            modo,
                            ft.Row([min_masa, temp], wrap=True),
                            grupo_restricciones,
                            grupo_objetivo,
                            por_costo,
                        ],
                        color="green200",
                        col=columnas,
                    ),
                ],
                spacing=16,
                run_spacing=16,
            )
        ],
        scroll=ft.ScrollMode.AUTO,
        expand=True,
    )

    # --- Pestaña 2: materiales -----------------------------------------------
    ANCHO_NOMBRE, ANCHO_CELDA, ANCHO_SUMA = 170, 82, 80
    lista_materiales = ft.Column(spacing=8)

    class FilaMaterial(ft.Container):
        def __init__(self, nombre, precio, quimica):
            super().__init__()

            def celda(valor, ancho=ANCHO_CELDA):
                return ft.TextField(
                    value=str(valor),
                    width=ancho,
                    height=42,
                    text_size=13,
                    content_padding=10,
                    border_color=BORDE,
                    on_change=al_cambiar,
                    on_submit=lambda e: calcular(),
                )

            self.nombre = celda(nombre, ANCHO_NOMBRE)
            self.precio = celda(precio)
            self.quimica = {ox: celda(quimica.get(ox, 0)) for ox in OXIDES}
            for c in [self.precio, *self.quimica.values()]:
                c.on_blur = al_salir
            self.suma = ft.Text(size=13, width=ANCHO_SUMA)
            self.content = ft.Row(
                [
                    self.nombre,
                    self.precio,
                    *self.quimica.values(),
                    self.suma,
                    ft.IconButton(
                        icon=ft.Icons.DELETE_OUTLINE,
                        icon_color="red300",
                        tooltip="Quitar material",
                        on_click=lambda e: quitar_material(self),
                    ),
                ],
                spacing=8,
            )

        def pintar(self):
            total = sumar(self.quimica.values())
            self.suma.value = "—" if total is None else f"{total:.1f}%"
            mal = total is None or total > 100.5
            self.suma.color = "red300" if mal else TENUE

        def datos(self):
            nombre = self.nombre.value or "Material sin nombre"
            quimica = np.array(
                [leer(self.quimica[ox], 1, f"{nombre}, {ox}") for ox in OXIDES]
            )
            if quimica.sum() > 100.5:
                raise CampoInvalido(
                    f"{nombre} suma {quimica.sum():.1f}% (más de 100%)",
                    self.quimica[OXIDES[int(quimica.argmax())]],
                    1,
                )
            return nombre, quimica, leer(self.precio, 1, f"{nombre}, $/kg")

    def agregar_material(nombre=None, precio=0.1, quimica=None):
        fila = FilaMaterial(
            nombre or f"Material {len(filas_material) + 1}", precio, quimica or {}
        )
        filas_material.append(fila)
        lista_materiales.controls.append(fila)

    def quitar_material(fila):
        filas_material.remove(fila)
        lista_materiales.controls.remove(fila)
        al_cambiar()

    def clic_agregar(e):
        agregar_material()
        al_cambiar()

    encabezado = ft.Row(
        [ft.Text("Material", width=ANCHO_NOMBRE, size=12, color=TENUE)]
        + [
            ft.Text(t, width=ANCHO_CELDA, size=12, color=TENUE)
            for t in ["$/kg"] + [f"% {ox}" for ox in OXIDES]
        ]
        + [ft.Text("Suma", width=ANCHO_SUMA, size=12, color=TENUE)],
        spacing=8,
    )
    vista_materiales = ft.Column(
        [
            tarjeta(
                "Materiales disponibles",
                [
                    subtitulo(
                        "El programa elige cuánto usar de cada uno. "
                        "Si no suman 100%, el resto no se cuenta como escoria."
                    ),
                    ft.Row(
                        [ft.Column([encabezado, lista_materiales])],
                        scroll=ft.ScrollMode.AUTO,
                    ),
                    ft.OutlinedButton(
                        "Agregar material", icon=ft.Icons.ADD, on_click=clic_agregar
                    ),
                ],
            )
        ],
        scroll=ft.ScrollMode.AUTO,
        expand=True,
    )

    # --- Pestaña 3: resultados -----------------------------------------------
    vista_resultados = ft.Column(
        scroll=ft.ScrollMode.AUTO, expand=True, spacing=16
    )

    def vaciar_resultados(texto):
        estado["calculado"] = False
        vista_resultados.controls = [ft.Text(texto, color=TENUE)]

    def tabla_balance(vec_carry, vec_deox, vec_adic):
        total = vec_carry + vec_deox + vec_adic

        def fila(nombre, valores, pct, negrita=None):
            return ft.DataRow(
                [ft.DataCell(ft.Text(nombre, weight="bold"))]
                + [
                    ft.DataCell(
                        ft.Text(
                            f"{v:.1f}",
                            weight=negrita,
                            color="red200" if v < -0.05 else None,
                        )
                    )
                    for v in valores
                ]
                + [ft.DataCell(ft.Text(f"{pct:.1f}", weight="bold", color=ACENTO))]
            )

        filas = [
            fila(ox, [v[i] for v in (vec_carry, vec_deox, vec_adic, total)],
                 total[i] / total.sum() * 100)
            for i, ox in enumerate(OXIDES)
        ]
        filas.append(
            fila(
                "Total",
                [v.sum() for v in (vec_carry, vec_deox, vec_adic, total)],
                100,
                "bold",
            )
        )
        return ft.DataTable(
            columns=[
                ft.DataColumn(ft.Text(t), numeric=i > 0)
                for i, t in enumerate(
                    ["Óxido", "Carry-over", "Desox.", "Adiciones", "Total", "% final"]
                )
            ],
            rows=filas,
            column_spacing=22,
            data_row_min_height=32,
            data_row_max_height=36,
        )

    def tabla_adiciones(nombres, kg, precios):
        tope = max(kg.max(), 1e-9)
        filas = [
            ft.Row(
                [
                    ft.Text(nombres[i], width=120, no_wrap=True, tooltip=nombres[i]),
                    ft.ProgressBar(
                        value=float(kg[i] / tope),
                        expand=True,
                        bar_height=10,
                        color="green300",
                        bgcolor="white10",
                    ),
                    ft.Text(f"{kg[i]:.1f} kg", width=90, text_align="right", weight="bold"),
                    ft.Text(
                        f"${kg[i] * precios[i]:.2f}",
                        width=80,
                        text_align="right",
                        color=TENUE,
                    ),
                ]
            )
            for i in np.argsort(-kg)
            if kg[i] > 0.1
        ]
        return filas or [ft.Text("No hace falta agregar nada.")]

    def mostrar(sol, nombres, precios, vec_carry, vec_deox, comps, ton, t_c, minimos):
        vec_adic = comps @ sol.x
        masa = (vec_carry + vec_deox + vec_adic).sum()
        costo = float(sol.x @ precios)
        b2 = f"{sol.pct['CaO'] / sol.pct['SiO2']:.2f}" if sol.pct["SiO2"] > 0 else "—"
        urb = urbain_modified(sol.pct, [t_c])
        visc = f"{urb.mu_Pa_s[0]:.3f} Pa·s" if urb else "—"
        _, df, escala, sistema = fases.get_model(sol.modelo)

        vista_resultados.controls = [
            ft.ResponsiveRow(
                [
                    indicador(
                        "Costo",
                        f"${costo:.2f}",
                        f"${costo / ton:.2f} por t de acero" if ton > 0 else "",
                    ),
                    indicador(
                        "Masa de escoria",
                        f"{masa:.0f} kg",
                        f"{sol.x.sum():.0f} kg de materiales",
                    ),
                    indicador(
                        "Líquido",
                        f"{sol.liquido:.1f} %",
                        minimos.get("liq", ""),
                        "green300" if sol.liquido >= 90 else "orange300",
                    ),
                    indicador("Basicidad B2", b2, minimos.get("b2", "")),
                    indicador("Viscosidad", visc, f"a {t_c:g} °C, sin contar sólidos"),
                ],
                spacing=12,
                run_spacing=12,
                columns=12,
            ),
            ft.ResponsiveRow(
                [
                    ft.Column(
                        [
                            tarjeta(
                                "Qué agregar",
                                tabla_adiciones(nombres, sol.x, precios)
                                + [subtitulo(f"Estrategia: {sol.estrategia}")],
                                color="green200",
                            ),
                            tarjeta(
                                "Balance por óxido (kg)",
                                [
                                    ft.Row(
                                        [tabla_balance(vec_carry, vec_deox, vec_adic)],
                                        scroll=ft.ScrollMode.AUTO,
                                    )
                                ],
                            ),
                        ],
                        spacing=16,
                        col={"xs": 12, "lg": 6},
                    ),
                    tarjeta(
                        f"Diagrama de fracción líquida ({sistema})",
                        [
                            ft.Image(
                                src=graficar_ternario(df, escala, sol.pct),
                                fit="contain",
                                height=430,
                            ),
                            subtitulo("El punto verde es la escoria calculada."),
                        ],
                        col={"xs": 12, "lg": 6},
                    ),
                ],
                spacing=16,
                run_spacing=16,
            ),
        ]
        estado["calculado"] = True

    # --- Cálculo -------------------------------------------------------------
    def calcular(e=None):
        for c in marcados:
            c.border_color = BORDE
        marcados.clear()
        avisar("Calculando...", "info")
        page.update()
        try:
            pct_carry = np.array([leer(carry[ox]) for ox in OXIDES])
            if pct_carry.sum() > 100.5:
                raise CampoInvalido(
                    f"El carry-over suma {pct_carry.sum():.1f}% (más de 100%)",
                    carry[OXIDES[int(pct_carry.argmax())]],
                    0,
                )
            vec_carry = pct_carry * leer(carry_kg) / 100.0
            ton = leer(acero)
            vec_deox = desoxidacion(
                kg_acero=ton * 1000,
                ppm_O=leer(ox_disuelto),
                carry_kg=vec_carry,
                kg_Al=leer(al_kg),
                kg_Si=leer(fesi_kg) * leer(fesi_ley) / 100.0,
                kg_Mn=leer(femn_kg) * leer(femn_ley) / 100.0,
                gamma=leer_fraccion(gamma),
                f_cap=leer_fraccion(captura),
            )
            base = vec_carry + vec_deox
            t_c, masa = leer(temp), leer(min_masa)

            if not filas_material:
                raise CampoInvalido("Agrega al menos un material", None, 1)
            nombres, quimicas, precios = zip(*[f.datos() for f in filas_material])
            comps = np.array(quimicas).T / 100.0
            precios = np.array(precios)

            if modo.value == "exact":
                minimos = {}
                sol = optimizar_exacto(
                    fases,
                    base,
                    comps,
                    precios,
                    [leer(objetivo[ox]) for ox in OXIDES],
                    masa,
                    por_costo.value,
                )
            else:
                b2, liq = leer(min_b2), leer(min_liq)
                minimos = {"b2": f"pediste {b2:g} o más", "liq": f"pediste {liq:g}% o más"}
                sol = optimizar_restricciones(
                    fases,
                    base,
                    comps,
                    precios,
                    b2=b2,
                    mgo=leer(min_mgo),
                    caf2_max=leer(max_caf2),
                    masa=masa,
                    liq_min=liq,
                    por_costo=por_costo.value,
                )
            mostrar(sol, nombres, precios, vec_carry, vec_deox, comps, ton, t_c, minimos)
            avisar(None)
            ir_a(2)
        except CampoInvalido as ex:
            vaciar_resultados("Corrige el dato marcado y vuelve a calcular.")
            if ex.campo is not None:
                ex.campo.border_color = "red400"
                marcados.append(ex.campo)
            avisar(str(ex), "error")
            ir_a(ex.pestaña)
        except Exception as ex:
            vaciar_resultados("No hay resultados para estos datos.")
            avisar(str(ex), "error")
            page.update()

    # --- Encabezado, avisos y pestañas ---------------------------------------
    TIPOS = {
        "info": (ft.Icons.HOURGLASS_EMPTY, ACENTO),
        "aviso": (ft.Icons.INFO_OUTLINE, "orange200"),
        "error": (ft.Icons.ERROR_OUTLINE, "red300"),
    }
    icono_aviso = ft.Icon(ft.Icons.INFO_OUTLINE)
    texto_aviso = ft.Text(expand=True, selectable=True)
    caja_aviso = ft.Container(
        ft.Row([icono_aviso, texto_aviso]),
        bgcolor=FONDO_TARJETA,
        padding=12,
        border_radius=10,
        visible=False,
    )

    def avisar(mensaje, tipo="info"):
        caja_aviso.visible = mensaje is not None
        if mensaje:
            icono_aviso.icon, color = TIPOS[tipo]
            icono_aviso.color = texto_aviso.color = color
            texto_aviso.value = mensaje

    vistas = [vista_proceso, vista_materiales, vista_resultados]
    cuerpo = ft.Container(expand=True)
    pestañas = ft.Row(spacing=8)

    def ir_a(i):
        cuerpo.content = vistas[i]
        pestañas.controls = [
            ft.TextButton(
                nombre,
                on_click=lambda e, j=j: ir_a(j),
                style=ft.ButtonStyle(
                    color="white" if j == i else TENUE,
                    bgcolor="blue900" if j == i else None,
                    padding=16,
                ),
            )
            for j, nombre in enumerate(["Proceso", "Materiales", "Resultados"])
        ]
        page.update()

    def actualizar_sumas():
        pintar_suma(suma_carry, carry.values())
        pintar_suma(suma_objetivo, objetivo.values())
        for fila in filas_material:
            fila.pintar()

    for nombre, precio, quimica in MATERIALES_INICIALES:
        agregar_material(nombre, precio, quimica)
    actualizar_sumas()
    vaciar_resultados("Presiona CALCULAR para ver los resultados.")

    page.add(
        ft.Column(
            [
                ft.Row(
                    [
                        ft.Text("Balance de Escoria", size=22, weight="bold"),
                        pestañas,
                        ft.FilledButton(
                            "CALCULAR", icon=ft.Icons.CALCULATE, on_click=calcular
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                caja_aviso,
                cuerpo,
            ],
            expand=True,
            spacing=14,
        )
    )
    ir_a(0)


if __name__ == "__main__":
    ft.run(main)
