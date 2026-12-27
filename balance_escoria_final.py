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

# =============================================================================
# 3. INTERFAZ GRÁFICA FINAL
# =============================================================================


def main(page: ft.Page):
    page.title = "Optimizador de Escorias v2.2"
    page.theme_mode = ft.ThemeMode.DARK
    page.window.width = 1350
    page.window.height = 900
    page.padding = 10

    phase_model = SlagPhaseModel()
    material_rows = []

    # --- HELPER: SANITIZE INPUT ---
    def sanitize_input(e):
        if not e.control.value:
            e.control.value = "0"
            e.control.update()

    # --- PESTAÑA 1: PROCESO ---
    txt_steel_mass = ft.TextField(
        label="Masa Acero (Ton)",
        value="100",
        width=120,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_O_ppm = ft.TextField(
        label="O disuelto (ppm)",
        value="450",
        width=120,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_Al_add = ft.TextField(
        label="Al (kg)",
        value="30",
        width=100,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_FeSi_add = ft.TextField(
        label="FeSi (kg)",
        value="50",
        width=90,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_FeSi_grade = ft.TextField(
        label="%Si",
        value="75",
        width=60,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )

    txt_FeMn_add = ft.TextField(
        label="FeMn (kg)",
        value="100",
        width=90,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_FeMn_grade = ft.TextField(
        label="%Mn",
        value="80",
        width=60,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )

    # Parametros de Ajuste (Calibración)
    txt_gamma = ft.TextField(
        label="Gamma (Reduc. Carry)",
        value="0.5",
        width=120,
        tooltip="Fracción de FeO/MnO del carry-over que reacciona",
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_fcap = ft.TextField(
        label="Efic. Captura",
        value="0.8",
        width=100,
        tooltip="Fracción de inclusiones atrapadas en escoria",
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )

    txt_carry_mass = ft.TextField(
        label="Masa Carry (kg)",
        value="500",
        width=140,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    oxides = OXIDES
    carry_defaults = {
        "FeO": 15,
        "CaO": 35,
        "MgO": 8,
        "SiO2": 25,
        "Al2O3": 10,
        "MnO": 7,
        "CaF2": 0,
    }
    inputs_carry = {
        ox: ft.TextField(
            label=f"%{ox}",
            value=str(carry_defaults.get(ox, 0)),
            width=70,
            text_size=12,
            filled=False,
            border_color="white38",
            on_blur=sanitize_input,
        )
        for ox in oxides
    }

    txt_target_b2 = ft.TextField(
        label="Min B2",
        value="2.0",
        width=100,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_min_mgo = ft.TextField(
        label="Min %MgO",
        value="8.0",
        width=100,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_max_caf2 = ft.TextField(
        label="Max %CaF2",
        value="5.0",
        width=100,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_temp = ft.TextField(
        label="Temp (°C)",
        value="1600",
        width=100,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_min_mass = ft.TextField(
        label="Min Masa (kg)",
        value="1500",
        width=100,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )
    txt_min_liquid = ft.TextField(
        label="Min % Líquido",
        value="60",
        width=100,
        filled=False,
        border_color="white38",
        on_blur=sanitize_input,
    )

    # --- TARGET MODES ---
    inputs_target = {
        ox: ft.TextField(
            label=f"Target %{ox}",
            value="0.0",
            width=80,
            text_size=12,
            filled=False,
            border_color="green200",
            on_blur=sanitize_input,
        )
        for ox in oxides
    }

    # Defaults for targets
    # (Optional: set defaults if needed, e.g. from carry)

    col_constraints = ft.Column(
        [
            ft.Row(
                [
                    txt_target_b2,
                    txt_min_mgo,
                    txt_max_caf2,
                    txt_min_liquid,
                ],
                wrap=True,
            ),
        ]
    )

    col_targets_exact = ft.Column(
        [
            ft.Text("Objetivo Exacto (Química):", size=12, color="green200"),
            ft.Row(list(inputs_target.values()), wrap=True),
        ],
        visible=False,
    )

    def toggle_mode(e):
        is_exact = mode_selector.value == "exact"
        col_constraints.visible = not is_exact
        col_targets_exact.visible = is_exact
        col_constraints.update()
        col_targets_exact.update()

    mode_selector = ft.RadioGroup(
        content=ft.Row(
            [
                ft.Radio(value="constraints", label="Restricciones (B2, MgO)"),
                ft.Radio(value="exact", label="Objetivo Exacto"),
            ]
        ),
        value="constraints",
        on_change=toggle_mode,
    )

    content_process = ft.Column(
        [
            ft.Container(
                content=ft.Column(
                    [
                        ft.Text(
                            "1. Desoxidación & Inclusiones (Realista)",
                            weight="bold",
                            color="blue200",
                        ),
                        ft.Row([txt_steel_mass, txt_O_ppm, txt_gamma, txt_fcap]),
                        ft.Row(
                            [
                                txt_Al_add,
                                ft.VerticalDivider(),
                                txt_FeSi_add,
                                txt_FeSi_grade,
                                ft.VerticalDivider(),
                                txt_FeMn_add,
                                txt_FeMn_grade,
                            ]
                        ),
                        ft.Text(
                            "Nota: Considera O disuelto + O reducible del Carry-Over (Gamma). Prioridad: Al > Si > Mn",
                            size=11,
                            italic=True,
                            color="grey",
                        ),
                    ]
                ),
                padding=15,
                border=ft.Border.all(1, "white12"),
                border_radius=8,
            ),
            ft.Container(
                content=ft.Column(
                    [
                        ft.Text(
                            "2. Escoria Carry-Over", weight="bold", color="orange200"
                        ),
                        ft.Row([txt_carry_mass]),
                        ft.Row(list(inputs_carry.values()), wrap=True),
                    ]
                ),
                padding=15,
                border=ft.Border.all(1, "white12"),
                border_radius=8,
            ),
            ft.Container(
                content=ft.Column(
                    [
                        ft.Text(
                            "3. Targets / Estrategia", weight="bold", color="green200"
                        ),
                        mode_selector,
                        ft.Divider(),
                        ft.Row([txt_min_mass, txt_temp]),  # Siempre visible
                        col_constraints,
                        col_targets_exact,
                    ]
                ),
                padding=15,
                border=ft.Border.all(1, "white12"),
                border_radius=8,
            ),
        ],
        scroll=ft.ScrollMode.AUTO,
    )

    # --- PESTAÑA 2: MATERIALES (CORREGIDA) ---
    col_materials = ft.Column(scroll=ft.ScrollMode.ALWAYS, height=450)
    switch_cost = ft.Switch(label="Minimizar Costo", value=False)

    # CLASE MATERIALROW CORREGIDA (ÚNICA DEFINICIÓN)
    class MaterialRow(ft.Container):
        def __init__(self, remove_func, index, defaults=None, price=0.1, name=None):
            super().__init__()
            self.remove_func = remove_func
            self.height = 60  # Altura fija para evitar el cuadro "larguísimo"

            style = {
                "height": 40,
                "text_size": 12,
                "content_padding": 10,
                "filled": False,
                "border_color": "white38",
            }  # ESTILO TRANSPARENTE

            default_name = name if name else f"Mat {index+1}"
            self.txt_name = ft.TextField(
                value=default_name, width=100, label="Nombre", **style
            )
            self.txt_price = ft.TextField(
                value=str(price),
                label="$/kg",
                width=70,
                **style,
                on_blur=sanitize_input,
            )

            self.inputs = {}
            chem = defaults if defaults else {}

            row_ctrls = [self.txt_name, self.txt_price]
            for ox in oxides:
                val = str(chem.get(ox, 0.0))
                tf = ft.TextField(
                    value=val,
                    label=ox,
                    width=65,
                    **style,
                    on_change=lambda e: self.update_total(),
                    on_blur=sanitize_input,
                )
                self.inputs[ox] = tf
                row_ctrls.append(tf)

            self.txt_total = ft.Text("Total: 0%", size=12, color="white")
            row_ctrls.append(ft.Container(self.txt_total, padding=10))

            # Botón eliminar con ft.Icons (Validado)
            btn_del = ft.IconButton(
                icon=ft.Icons.DELETE_OUTLINE,
                icon_color="red400",
                tooltip="Eliminar Material",
                on_click=lambda _: self.remove_func(self),
            )
            row_ctrls.append(btn_del)

            self.content = ft.Row(
                row_ctrls,
                spacing=5,
                alignment=ft.MainAxisAlignment.START,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
            self.update_total(initial=True)  # Calc initial total

        def update_total(self, initial=False):
            try:
                total = sum(parse_num(self.inputs[ox].value) for ox in oxides)
                self.txt_total.value = f"Total: {total:.1f}%"
                self.txt_total.color = "red" if total > 100.1 else "green"
                if not initial:
                    self.txt_total.update()
            except:
                self.txt_total.value = "Error"
                if not initial:
                    self.txt_total.update()

        def get_data(self):
            nombre = self.txt_name.value
            chem = np.array(
                [parse_num(self.inputs[ox].value, f"{nombre} {ox}") for ox in oxides]
            )
            if chem.sum() > 100.5:
                raise ValueError(f"{nombre} suma {chem.sum():.1f}% (> 100%)")
            return {
                "name": nombre,
                "chem": chem,
                "price": parse_num(self.txt_price.value, f"{nombre} $/kg"),
            }

    def add_material(e=None, defaults=None, price=0.1, name=None):
        def remove_material(row_instance):
            try:
                if row_instance in material_rows:
                    material_rows.remove(row_instance)
                if row_instance in col_materials.controls:
                    col_materials.controls.remove(row_instance)
                page.update()
            except Exception as e:
                print(f"Error removing row: {e}")

        row = MaterialRow(
            remove_material,
            len(material_rows),
            defaults,
            price,
            name,
        )
        material_rows.append(row)
        col_materials.controls.append(row)
        page.update()

    btn_add = ft.FilledButton(
        "Agregar Material", icon="add", on_click=lambda _: add_material()
    )
    add_material(defaults={"CaO": 92}, price=0.12, name="Cal Viva")
    add_material(defaults={"CaO": 55, "MgO": 35}, price=0.15, name="Dolomita")
    add_material(defaults={"CaF2": 85, "SiO2": 10}, price=0.25, name="Espato")

    content_materials = ft.Container(
        content=ft.Column(
            [
                ft.Row(
                    [
                        ft.Text("Lista de Materiales", size=16, weight="bold"),
                        switch_cost,
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                ),
                ft.Container(
                    content=col_materials,
                    border=ft.Border.all(1, "white10"),
                    border_radius=5,
                    padding=5,
                    bgcolor="black12",
                ),
                ft.Row([btn_add], alignment=ft.MainAxisAlignment.END),
            ]
        )
    )

    # --- PESTAÑA 3: RESULTADOS ---
    txt_status = ft.Text("Esperando...", expand=True, text_align="right")
    results_col = ft.Column()
    img_plot = ft.Image(src="", width=500, height=450, fit="contain")

    def solve(e):
        txt_status.value = "Calculando..."
        page.update()
        try:
            def num(campo):
                return parse_num(campo.value, campo.label)

            # 1. Carry-over y desoxidación
            pct_carry = np.array([num(inputs_carry[ox]) for ox in oxides])
            if pct_carry.sum() > 100.5:
                raise ValueError(f"El carry-over suma {pct_carry.sum():.1f}% (> 100%)")
            vec_carry = pct_carry * num(txt_carry_mass) / 100.0
            gamma, f_cap = num(txt_gamma), num(txt_fcap)
            if gamma > 1 or f_cap > 1:
                raise ValueError("Gamma y Efic. Captura van de 0 a 1")
            vec_deox = desoxidacion(
                kg_acero=num(txt_steel_mass) * 1000,
                ppm_O=num(txt_O_ppm),
                carry_kg=vec_carry,
                kg_Al=num(txt_Al_add),
                kg_Si=num(txt_FeSi_add) * num(txt_FeSi_grade) / 100.0,
                kg_Mn=num(txt_FeMn_add) * num(txt_FeMn_grade) / 100.0,
                gamma=gamma,
                f_cap=f_cap,
            )
            base_optim = vec_carry + vec_deox

            # 2. Materiales
            mats = [r.get_data() for r in material_rows]
            if not mats:
                raise ValueError("Sin materiales")
            comps = np.array([m["chem"] for m in mats]).T / 100.0
            costs = np.array([m["price"] for m in mats])

            # 3. Optimización
            if mode_selector.value == "exact":
                sol = optimizar_exacto(
                    phase_model,
                    base_optim,
                    comps,
                    costs,
                    [num(inputs_target[ox]) for ox in oxides],
                    num(txt_min_mass),
                    switch_cost.value,
                )
            else:
                sol = optimizar_restricciones(
                    phase_model,
                    base_optim,
                    comps,
                    costs,
                    b2=num(txt_target_b2),
                    mgo=num(txt_min_mgo),
                    caf2_max=num(txt_max_caf2),
                    masa=num(txt_min_mass),
                    liq_min=num(txt_min_liquid),
                    por_costo=switch_cost.value,
                )
            d_fin, liq, strategy_used = sol.pct, sol.liquido, sol.estrategia
            final_kg = base_optim + comps @ sol.x
            _, df_ternary, ternary_max, sys_name = phase_model.get_model(sol.modelo)

            # Propiedades (Urbain)
            visc = 0.0
            urb = urbain_modified(d_fin, [num(txt_temp)])
            if urb:
                visc = urb.mu_Pa_s[0]

            # Graficar
            plt.figure(figsize=(5, 4.5))

            if df_ternary is not None:
                si, al, z = (
                    df_ternary.iloc[:, 1],
                    df_ternary.iloc[:, 0],
                    df_ternary.iloc[:, 2],
                )
                plt.tricontourf(
                    0.5 * (2 * si + al) / ternary_max,
                    (np.sqrt(3) / 2) * al / ternary_max,
                    z,
                    levels=15,
                    cmap="inferno",
                )
                cbar = plt.colorbar()
                cbar.set_label("Fracción Líquida", color="white")
                cbar.ax.tick_params(colors="white")

            # Triángulo
            plt.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], "w-")
            plt.text(-0.05, -0.05, "CaO", color="white")
            plt.text(1.02, -0.05, "SiO2", color="white")
            plt.text(0.48, 0.9, "Al2O3", color="white")

            # Punto Calculado (Normalizado a ternary_max)
            ternary_sum = d_fin["CaO"] + d_fin["SiO2"] + d_fin["Al2O3"]
            if ternary_sum > 0:
                # Escalar componentes para que sumen ternary_max (90)
                # Esto asegura que el punto caiga dentro del triángulo si la suma real varía ligeramente
                ratio = ternary_max / ternary_sum
                f_si = d_fin["SiO2"] * ratio
                f_al = d_fin["Al2O3"] * ratio

                px = 0.5 * (2 * f_si + f_al) / ternary_max
                py = (np.sqrt(3) / 2) * f_al / ternary_max

                plt.plot(
                    px,
                    py,
                    "o",
                    color="lime",
                    markeredgecolor="black",
                    markersize=12,
                )

            plt.axis("off")
            plt.title(f"{sys_name} (Escala {ternary_max:.0f})", color="white")
            buf = io.BytesIO()
            plt.savefig(buf, format="png", transparent=True)
            plt.close()
            buf.seek(0)
            img_plot.src = (
                f"data:image/png;base64,{base64.b64encode(buf.read()).decode('utf-8')}"
            )
            img_plot.visible = True
            img_plot.update()

            # Tablas
            rows_mat = [
                ft.DataRow(
                    [
                        ft.DataCell(ft.Text(mats[i]["name"])),
                        ft.DataCell(ft.Text(f"{x:.1f}")),
                    ]
                )
                for i, x in enumerate(sol.x)
                if x > 0.1
            ]
            rows_chem = [
                ft.DataRow(
                    [ft.DataCell(ft.Text(ox)), ft.DataCell(ft.Text(f"{d_fin[ox]:.1f}"))]
                )
                for ox in oxides
            ]

            results_col.controls = [
                ft.Row(
                    [
                        ft.Container(
                            ft.Column(
                                [
                                    ft.Text("Viscosidad", size=10),
                                    ft.Text(f"{visc:.3f} Pa·s", size=20, color="cyan"),
                                ]
                            ),
                            bgcolor="black45",
                            padding=10,
                            border_radius=5,
                        ),
                        ft.Container(
                            ft.Column(
                                [
                                    ft.Text("% Líquido", size=10),
                                    ft.Text(
                                        f"{liq:.1f} %",
                                        size=20,
                                        color="green" if liq > 90 else "orange",
                                    ),
                                ]
                            ),
                            bgcolor="black45",
                            padding=10,
                            border_radius=5,
                        ),
                        ft.Container(
                            ft.Column(
                                [
                                    ft.Text("Masa Total", size=10),
                                    ft.Text(
                                        f"{np.sum(final_kg):.0f} kg",
                                        size=20,
                                        color="white",
                                    ),
                                ]
                            ),
                            bgcolor="black45",
                            padding=10,
                            border_radius=5,
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.CENTER,
                ),
                ft.Row(
                    [
                        ft.DataTable(
                            columns=[
                                ft.DataColumn(ft.Text("Mat")),
                                ft.DataColumn(ft.Text("Kg")),
                            ],
                            rows=rows_mat,
                        ),
                        ft.DataTable(
                            columns=[
                                ft.DataColumn(ft.Text("Ox")),
                                ft.DataColumn(ft.Text("%")),
                            ],
                            rows=rows_chem,
                        ),
                    ],
                    alignment=ft.MainAxisAlignment.SPACE_EVENLY,
                ),
                ft.Container(
                    ft.Text(
                        f"Estrategia: {strategy_used}",
                        size=12,
                        color="green" if "Economy" in strategy_used else "orange",
                    ),
                    alignment=ft.Alignment(0, 0),
                    padding=10,
                ),
            ]

            # --- UPDATE DETAILED BALANCE (STRICT SEPARATION) ---
            vec_adds = np.dot(comps, sol.x)

            # Recalculate final_kg explicitly to match the columns
            final_kg_breakdown = vec_carry + vec_deox + vec_adds

            # Recalculate percentages based on this strict sum
            final_pct_breakdown = np.zeros_like(final_kg_breakdown)
            total_mass_check = np.sum(final_kg_breakdown)
            if total_mass_check > 0:
                final_pct_breakdown = final_kg_breakdown / total_mass_check * 100

            rows_det = []
            for i, ox in enumerate(oxides):
                rows_det.append(
                    ft.DataRow(
                        [
                            ft.DataCell(ft.Text(ox)),
                            ft.DataCell(
                                ft.Text(f"{vec_carry[i]:.1f}", color="grey400")
                            ),
                            ft.DataCell(
                                ft.Text(
                                    f"{vec_deox[i]:.1f}",
                                    color=(
                                        "blue200"
                                        if vec_deox[i] >= 0
                                        else "red200"
                                    ),
                                )
                            ),
                            ft.DataCell(
                                ft.Text(f"{vec_adds[i]:.1f}", color="green200")
                            ),
                            ft.DataCell(
                                ft.Text(f"{final_kg_breakdown[i]:.1f}", weight="bold")
                            ),
                            ft.DataCell(
                                ft.Text(
                                    f"{final_pct_breakdown[i]:.1f}%",
                                    color="cyan200",
                                )
                            ),
                        ]
                    )
                )
            dt_detailed.rows = rows_det

            tot_carry = np.sum(vec_carry)
            tot_deox = np.sum(vec_deox)
            tot_adds = np.sum(vec_adds)
            txt_summary_det.value = f"TOTALES -> Carry: {tot_carry:.0f} kg | Deox: {tot_deox:.0f} kg | Adiciones: {tot_adds:.0f} kg"

            txt_status.value = f"Éxito. Costo: ${sum(sol.x*costs):.2f}"
            txt_status.color = "green"
            page.update()

        except Exception as ex:
            # No dejar en pantalla resultados de un cálculo anterior
            results_col.controls = []
            img_plot.visible = False
            dt_detailed.rows = []
            txt_summary_det.value = "Sin resultados"
            txt_status.value = f"Error: {ex}"
            txt_status.color = "red"
            page.update()

    btn_calc = ft.FilledButton("CALCULAR", icon="rocket_launch", on_click=solve)
    content_results = ft.Column(
        [
            ft.Row([btn_calc, txt_status], alignment="spaceBetween"),
            ft.Divider(),
            ft.Row(
                [results_col, img_plot], alignment="center", vertical_alignment="start"
            ),
        ],
        scroll=ft.ScrollMode.AUTO,
    )

    # --- PESTAÑA 4: DETALLE ---
    dt_detailed = ft.DataTable(
        columns=[
            ft.DataColumn(ft.Text("Oxido")),
            ft.DataColumn(ft.Text("Carry (kg)")),
            ft.DataColumn(ft.Text("Deox (kg)")),
            ft.DataColumn(ft.Text("Adds (kg)")),
            ft.DataColumn(ft.Text("TOTAL (kg)")),
            ft.DataColumn(ft.Text("% Final")),
        ],
        border=ft.Border.all(1, "white10"),
        vertical_lines=ft.Border.all(1, "white10"),
        heading_row_color="black45",
    )
    txt_summary_det = ft.Text("Esperando cálculo...", size=16, weight="bold")

    content_detailed = ft.Column(
        [
            ft.Text("Anatomía de la Escoria", size=20, weight="bold"),
            ft.Container(
                dt_detailed,
                border=ft.Border.all(1, "white12"),
                border_radius=10,
            ),
            ft.Divider(),
            ft.Container(
                txt_summary_det, bgcolor="black45", padding=10, border_radius=5
            ),
        ],
        scroll=ft.ScrollMode.AUTO,
    )

    # --- TABS CONTROL ---
    body = ft.Container(content=content_process, expand=True)

    def change_tab(idx):
        body.content = [
            content_process,
            content_materials,
            content_results,
            content_detailed,
        ][idx]
        for i, btn in enumerate(tabs_bar.controls):
            btn.style.bgcolor = "blue900" if i == idx else None
            btn.style.color = "blue200" if i == idx else ft.Colors.WHITE
            btn.update()
        body.update()

    tabs_bar = ft.Row(
        [
            ft.OutlinedButton(
                "1. Proceso",
                on_click=lambda _: change_tab(0),
                style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=0)),
            ),
            ft.OutlinedButton(
                "2. Carga",
                on_click=lambda _: change_tab(1),
                style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=0)),
            ),
            ft.OutlinedButton(
                "3. Resultados",
                on_click=lambda _: change_tab(2),
                style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=0)),
            ),
            ft.OutlinedButton(
                "4. Balance Detallado",
                on_click=lambda _: change_tab(3),
                style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=0)),
            ),
        ],
        spacing=0,
    )

    # Init Tab 1 Active Style
    tabs_bar.controls[0].style.bgcolor = "blue900"
    tabs_bar.controls[0].style.color = "blue200"

    page.add(ft.Column([tabs_bar, ft.Divider(height=1), body], expand=True))


if __name__ == "__main__":
    ft.run(main)
