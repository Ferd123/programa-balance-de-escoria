Hola.
Este es el programa de Balance de escoria, en el cual tu puedes alimentar el programa con datos de tu escoria (productos acondicionadores, Cal, silice, alumina, etc) y a partir del Carryover, te permite conocer con que escoria vas a empezar el proceso de afino de tu acero
Por ahora es un archivo .py, con Scipy y pandas, espero les funcione


## Uso

```
pip install -r requirements.txt
python balance_escoria_final.py
```

- `balance_escoria_final.py`: interfaz.
- `motor_escoria.py`: cálculo (desoxidación, viscosidad, % líquido, optimización).
- `test_motor_escoria.py`: pruebas (`pip install pytest`, luego `pytest`).

Para generar el .exe hay que incluir los dos CSV `liquid_ratio_cleaned*.csv`.
