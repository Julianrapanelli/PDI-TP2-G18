# TP2 · Procesamiento de Imágenes I

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11-11557C)

Trabajo Práctico N° 2 de **Procesamiento de Imágenes I (IA 4.4)**, Tecnicatura Universitaria en Inteligencia Artificial, FCEIA – Universidad Nacional de Rosario. 2° semestre 2026.

| Problema | Qué resuelve |
|---|---|
| **1. Monedas y dados** | Segmenta monedas y dados sobre un fondo no uniforme, clasifica las monedas por valor y lee la cara superior de cada dado. |
| **2. Patentes** | Detecta la placa patente en 12 imágenes de autos y segmenta sus 6 caracteres. |

El análisis completo está en el [informe](docs/Informe_TP2_PDI.pdf).

## Contenido

- [Librerías y versiones](#librerías-y-versiones)
- [Instalación](#instalación)
- [Uso](#uso)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Problema 1](#problema-1)
- [Problema 2](#problema-2)
- [Integrantes](#integrantes)

## Librerías y versiones

| Librería | Versión |
|---|---|
| Python | 3.14.10 |
| opencv-python | 5.0.0.93 |
| numpy | 2.5.2 |
| matplotlib | 3.11.1 |

## Instalación

```bash
git clone https://github.com/Julianrapanelli/PDI-TP2-G18.git
cd PDI-TP2-G18
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install opencv-python==5.0.0.93 numpy==2.5.2 matplotlib==3.11.1
```

## Uso

Desde la raíz del repositorio:

```bash
python problema1.py      # Problema 1: monedas y dados
python problema2.py      # Problema 2: patentes
python ejecutar.py       # los dos problemas, uno después del otro
python ejecutar.py 1     # solo el problema 1 (o 2)
```

Cada script informa por terminal el resultado de cada etapa, guarda las figuras en `resultados/problema1/` o `resultados/problema2/` y al terminar las muestra en ventanas. Con `--sin-ventanas` solo las guarda:

```bash
python problema1.py --sin-ventanas
python ejecutar.py --sin-ventanas
```

`python verificar.py` ejecuta ambos problemas y compara la salida con los resultados esperados.

## Estructura del repositorio

```
.
├── README.md
├── problema1.py           # monedas y dados
├── problema2.py           # patentes
├── ejecutar.py            # ejecuta uno o ambos problemas
├── verificar.py           # compara la salida con los resultados esperados
├── data/                  # imágenes del enunciado
├── docs/
│   ├── Informe_TP2_PDI.pdf
│   ├── enunciado_TP2_2026_C2.pdf
│   └── material/          # pistas de la cátedra
└── resultados/
    ├── problema1/         # figuras de cada etapa
    └── problema2/         # una figura por imagen y un resumen
```

## Problema 1

### Cómo funciona

**A. Segmentación.** El fondo va de gris oscuro a gris claro, así que un umbral global no sirve. Se segmenta por bordes: suavizado gaussiano 9×9, Canny (30/90), dilatación con una elipse de 31 px para cerrar los contornos, relleno de huecos por reconstrucción morfológica (`imfillhole`) y apertura con una elipse de 61 px para limpiar. Quedan 19 objetos.

**B. Monedas.** El factor de forma ρ = 4π·Área/Perímetro² separa los círculos de los dados: ρ < 0,83 es un dado. Las monedas se clasifican por área:

| Clase | Área (px) | Cantidad |
|---|---|:-:|
| 10 centavos | menos de 90.000 | 9 |
| 1 peso | 90.000 a 110.000 | 5 |
| 50 centavos | más de 110.000 | 3 |

**C. Dados.** En cada dado se aplica Otsu solo sobre sus píxeles y se buscan los componentes oscuros. Un punto de la cara superior tiene área entre 1000 y 4000 px y ρ > 0,7. Así se descartan los puntos de las caras laterales, que por la perspectiva se ven chicos y alargados.

### Resultados

<p align="center"><img src="resultados/problema1/p1_segmentacion.png" width="90%" alt="Etapas de la segmentación"></p>
<p align="center"><img src="resultados/problema1/p1_clasificacion.png" width="90%" alt="Componentes, monedas contra dados y clasificación final"></p>
<p align="center"><img src="resultados/problema1/p1_dados.png" width="60%" alt="Conteo de puntos de cada dado"></p>

```
> B) Monedas: 17
  10 centavos: 9
  1 peso: 5
  50 centavos: 3
  Total: $7.40
> C) Dados: 2
  Dado 1 (objeto 1): 5
  Dado 2 (objeto 9): 3
  Suma: 8
```

## Problema 2

### Cómo funciona

Algoritmo de Candela Stefano. La patente se busca **por sus caracteres**: blobs claros sobre la banda negra, con proporción de carácter y alineados.

**A. Detección de la patente.** Un umbral adaptativo deja los blobs claros. Se quedan los que tienen forma de carácter (alto/ancho entre 1,3 y 4) y se agrupan los de altura parecida, cercanos y alineados. Se elige el grupo con más caracteres y mayor contraste: es la semilla que ubica la patente. La caja final de la patente es la unión de los caracteres del punto B más un margen.

**B. Segmentación de caracteres.** Con la recta que pasa por la semilla, se reúnen los blobs alineados que aparecen en 15 binarizaciones distintas, porque con caracteres de 10 a 15 px ningún umbral único los encuentra a todos. Después se eliminan los duplicados y los parches sin textura. Resultado esperado: 6 caracteres.

### Resultados

12 de 12 patentes detectadas, con sus 6 caracteres segmentados.

<p align="center"><img src="resultados/problema2/resumen_patentes.png" width="90%" alt="Las 12 patentes con sus caracteres"></p>

Etapas para una imagen (img05):

<p align="center"><img src="resultados/problema2/img05_etapas.png" width="90%" alt="Etapas de detección en img05"></p>

| Imagen | Patente | Caracteres |
|---|---|:-:|
| img01 | BUF 817 | 6 |
| img02 | GXQ 798 | 6 |
| img03 | DMH 024 | 6 |
| img04 | LHE 986 | 6 |
| img05 | FJY 344 | 6 |
| img06 | LEH 992 | 6 |
| img07 | LOD 123 | 6 |
| img08 | JMO 337 | 6 |
| img09 | FFD 765 | 6 |
| img10 | DOA 322 | 6 |
| img11 | GMO 569 | 6 |
| img12 | BQX 387 | 6 |

(La patente se leyó a ojo como referencia; el TP pide segmentar los caracteres, no reconocerlos).

## Integrantes

| Nombre |
|---|
| Candela Stefano |
| Julián Rapanelli |
