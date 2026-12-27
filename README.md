# Balance de escoria

Programa de escritorio para calcular con qué escoria vas a empezar el afino de tu acero. Le das el carry-over, la desoxidación y tus materiales (cal, dolomita, espato, sílice, alúmina, etc.) y te dice **cuántos kg agregar de cada uno** y cómo queda la escoria: composición, % líquido, viscosidad y costo.

![Pestaña de resultados](docs/resultados.png)

## Instalación

Necesitas Python 3 y estos comandos:

```
git clone https://github.com/Ferd123/programa-balance-de-escoria.git
cd programa-balance-de-escoria
pip install -r requirements.txt
python balance_escoria_final.py
```

## Cómo se usa

1. **Proceso.** Captura los datos del acero, la desoxidación, el carry-over y la escoria que quieres. Con "Minimizar costo" busca la mezcla más barata; apagado, la de menos kg.
2. **Materiales.** Pon tus materiales con su análisis (%) y precio.
3. Presiona **CALCULAR** (o Enter en cualquier campo) para ver **Resultados**: qué agregar, costo, el punto en el diagrama y de dónde sale cada óxido (carry-over, desoxidación o adiciones).

Se puede escribir con punto o coma decimal (`9.5` o `9,5`). Si un dato está mal, el programa te lleva al campo y lo marca en rojo. Si cambias algo después de calcular, te avisa que los resultados ya no corresponden.

### Dos formas de pedir la escoria

| Modo | Qué hace |
|---|---|
| **Restricciones** | Cumple B2, MgO, % líquido y masa mínimos, y CaF2 máximo, con la menor adición o costo |
| **Objetivo exacto** | Se acerca lo más posible a la composición que escribas e indica cuánto se desvió |

En Restricciones primero intenta sin fluorita (hasta 0.5 % de CaF2). Si no alcanza, usa de 3 % hasta tu máximo, con tope de 8 %.

### Parámetros que hay que calibrar

- **Gamma (0 a 1):** fracción del FeO y MnO del carry-over que se reduce.
- **Captura (0 a 1):** fracción de los productos de desoxidación que llega a la escoria.

### Si dice "Sin solución"

El mensaje explica la causa:

- **"el líquido llega a ~47% y pides 60%":** con esos materiales no se puede más. Baja la meta, baja la masa mínima o agrega otro material, por ejemplo una fuente de alúmina.
- **"relaja MgO >= ...":** esa restricción choca con las demás.
- **"No hay diagrama para CaF2 entre 0.5% y 3%":** sube "% CaF2 máx" a 3 % o más.
- **"tus materiales no alcanzan 3% de CaF2":** agrega espato u otra fuente de CaF2.

## Cómo calcula

1. **Desoxidación.** El oxígeno disuelto y el reducible del carry-over se consumen en orden Al > Si > Mn.
2. **% líquido.** Se interpola en diagramas CaO-SiO2-Al2O3, uno sin CaF2 y otro con 5 % de CaF2.
3. **Viscosidad.** Modelo de Urbain modificado, en Pa·s.
4. **Adiciones.** Optimización con SciPy.

B2 = %CaO / %SiO2.

## Limitaciones

- La temperatura solo cambia la viscosidad. El % líquido sale de diagramas fijos.
- La viscosidad es la de una escoria totalmente líquida y no considera el CaF2. Si hay sólidos, la real será mayor.
- El diagrama de 5 % de CaF2 se usa para todo el rango de 3 a 8 %.
- Es un modelo de apoyo: compáralo con análisis de tu planta antes de usarlo para decidir adiciones.

## Archivos

| Archivo | Contenido |
|---|---|
| `balance_escoria_final.py` | Interfaz (Flet) |
| `motor_escoria.py` | Todo el cálculo, sin interfaz |
| `liquid_ratio_cleaned.csv` | Diagrama de fracción líquida sin CaF2 |
| `liquid_ratio_cleaned_5CaF2.csv` | Diagrama de fracción líquida con 5 % de CaF2 |
| `test_motor_escoria.py` | Pruebas del cálculo |
| `balance_escoria.py` | Versión anterior |

## Desarrollo

```
pip install pytest
pytest
```

Si generas un `.exe` con PyInstaller, incluye los dos archivos `liquid_ratio_cleaned*.csv`.
