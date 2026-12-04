"""
=====================================================================================
 Procesamiento de Imagenes I - TP N2 - Problema 2
 Deteccion de patentes y segmentacion de caracteres
 Algoritmo: Candela Stefano
-------------------------------------------------------------------------------------
 Observacion clave: en estas patentes los caracteres son BLANCOS sobre una banda NEGRA.
 Por eso se binariza buscando regiones CLARAS (THRESH_BINARY, no THRESH_BINARY_INV).

 A) Detectar la patente (detectar_patente + caja_patente):
      1. Umbral adaptativo -> blobs claros con forma de caracter (alto/ancho ~1.3-4)
      2. Agrupar blobs de altura parecida, cercanos y alineados (union-find)
      3. Elegir el grupo semilla: mas caracteres y alto contraste (claro sobre oscuro)
      4. La caja final es la union de los caracteres encontrados en B, mas un margen
 B) Segmentar los caracteres (segmentar_caracteres):
      1. Ajustar la recta de la patente con el grupo semilla (tolera inclinacion)
      2. Reunir blobs de varias binarizaciones alineados con esa recta
      3. Quitar duplicados y parches lisos (sin textura). Esperado: 6 caracteres
         (dos grupos de 3).
=====================================================================================
"""

import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RAIZ = Path(__file__).parent
DATA = RAIZ / 'data'
SALIDA = RAIZ / 'resultados' / 'problema2'


def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, ticks=False):
    if new_fig:
        plt.figure()
    plt.imshow(img) if color_img else plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if new_fig:
        plt.show(block=blocking)


# === FUNCIONES AUXILIARES ===========================================================
def binarizar_claros(gris, bloque=31, C=-12):
    """Umbral adaptativo: deja en blanco los pixeles MAS CLAROS que su entorno."""
    return cv2.adaptiveThreshold(gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, bloque, C)


def candidatos_caracter(gris, bloque=31, C=-12):
    """Blobs claros con proporciones de caracter (relacion de aspecto alto/ancho 1.3-4)."""
    binaria = binarizar_claros(gris, bloque, C)
    n, _, datos, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    cands = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in datos[i])
        if w >= 2 and 1.3 <= h / w <= 4.0 and 9 <= h <= 40 and area >= 0.3 * w * h:
            cands.append((x, y, w, h))
    return binaria, cands


def agrupar(cands):
    """
    Une candidatos de altura parecida, cercanos y casi alineados (union-find).
    La tolerancia vertical crece con la distancia horizontal para admitir
    patentes algo inclinadas.
    """
    n = len(cands)
    padre = list(range(n))

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i in range(n):
        xi, yi, wi, hi = cands[i]
        for j in range(i + 1, n):
            xj, yj, wj, hj = cands[j]
            h = (hi + hj) / 2
            dx = abs((xj + wj / 2) - (xi + wi / 2))
            dy = abs((yj + hj / 2) - (yi + hi / 2))
            if abs(hi - hj) <= 0.25 * h and 0.3 * h <= dx <= 3.0 * h and dy <= 0.35 * h + 0.12 * dx:
                padre[raiz(i)] = raiz(j)

    grupos = {}
    for i in range(n):
        grupos.setdefault(raiz(i), []).append(i)
    return list(grupos.values())


def detectar_patente(gris):
    """Punto A. Devuelve (semilla, alto_char): el grupo alineado con mas caracteres y contraste."""
    mejor, mejor_puntaje = None, -1
    for C in (-12, -20, -6):
        _, cands = candidatos_caracter(gris, C=C)
        for g in agrupar(cands):
            if len(g) < 3:
                continue
            cs = [cands[k] for k in g]
            hm = float(np.median([c[3] for c in cs]))
            x0 = min(c[0] for c in cs); x1 = max(c[0] + c[2] for c in cs)
            y0 = min(c[1] for c in cs); y1 = max(c[1] + c[3] for c in cs)
            roi = gris[y0:y1, x0:x1]
            contraste = float(np.percentile(roi, 95) - np.percentile(roi, 20))
            # Premia grupos de hasta 6 caracteres y con contraste alto; penaliza alejarse de 6
            puntaje = min(len(g), 6) * 30 + 0.3 * contraste - 3 * abs(len(g) - 6)
            # contraste < 70: el grupo no esta sobre la banda negra de una patente
            if contraste >= 70 and puntaje > mejor_puntaje:
                mejor_puntaje = puntaje
                mejor = (cs, hm)
    if mejor is None:
        return None, None
    return mejor


def segmentar_caracteres(gris, semilla, hm):
    """Punto B. Reune los caracteres alineados con la semilla usando varias binarizaciones."""
    x0 = min(c[0] for c in semilla); x1 = max(c[0] + c[2] for c in semilla)

    # Recta de la patente (centro_y en funcion de centro_x)
    cx = np.array([c[0] + c[2] / 2 for c in semilla])
    cy = np.array([c[1] + c[3] / 2 for c in semilla])
    pend, orig = np.polyfit(cx, cy, 1)

    # Reunir blobs alineados con la recta, de varias binarizaciones
    pool = []
    for bloque in (15, 21, 31):
        for C in (-6, -10, -15, -20, -30):
            _, cs2 = candidatos_caracter(gris, bloque=bloque, C=C)
            for (x, y, w, h) in cs2:
                ccx, ccy = x + w / 2, y + h / 2
                if (0.8 * hm <= h <= 1.25 * hm
                        and abs(ccy - (pend * ccx + orig)) <= 0.3 * hm
                        and x0 - 4 * hm <= ccx <= x1 + 4 * hm
                        and w <= 0.9 * hm):
                    pool.append((x, y, w, h))

    # Una caja por posicion horizontal (quedarse con la de mayor area)
    pool.sort(key=lambda c: c[0])
    caracteres = []
    for c in pool:
        if caracteres:
            px, py, pw, ph = caracteres[-1]
            solape = min(px + pw, c[0] + c[2]) - max(px, c[0])
            if solape > 0.3 * min(pw, c[2]):
                if c[2] * c[3] > pw * ph:
                    caracteres[-1] = c
                continue
        caracteres.append(c)

    # Descartar parches lisos: un caracter real tiene mucha variacion interna
    if caracteres:
        desvios = [gris[y:y + h, x:x + w].std() for (x, y, w, h) in caracteres]
        med = np.median(desvios)
        caracteres = [c for c, d in zip(caracteres, desvios) if d >= 0.5 * med]
    return caracteres


def caja_patente(caracteres, hm, forma):
    """bbox de la patente = union de los caracteres + margen."""
    ax0 = min(c[0] for c in caracteres); ax1 = max(c[0] + c[2] for c in caracteres)
    ay0 = min(c[1] for c in caracteres); ay1 = max(c[1] + c[3] for c in caracteres)
    alto, ancho = forma
    m = int(0.6 * hm)
    return (max(0, ax0 - m), max(0, ay0 - m), min(ancho, ax1 + m), min(alto, ay1 + m))



def procesar(ruta):
    """Procesa una imagen: imprime su linea, guarda su figura y devuelve (caja, n_caracteres, recorte)."""
    img = cv2.imread(str(ruta))
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Etapa que se muestra: binarizacion y candidatos con los valores por defecto
    binaria, cands = candidatos_caracter(gris)

    semilla, hm = detectar_patente(gris)
    if semilla is None:
        print(f'{ruta.stem}: NO se detecto patente')
        return None, 0, None
    caracteres = segmentar_caracteres(gris, semilla, hm)
    if not caracteres:
        print(f'{ruta.stem}: NO se detecto patente')
        return None, 0, None
    x0, y0, x1, y1 = caja_patente(caracteres, hm, gris.shape)

    estado = 'OK' if len(caracteres) == 6 else 'REVISAR (se esperan 6)'
    print(f'{ruta.stem}: semilla de {len(semilla)} caracteres | patente en [{x0},{y0},{x1},{y1}] | '
          f'{len(caracteres)} caracteres segmentados -> {estado}')

    img_cands = rgb.copy()
    for (x, y, w, h) in cands:
        cv2.rectangle(img_cands, (x, y), (x + w, y + h), (255, 255, 0), 1)
    img_semilla = rgb.copy()
    for (x, y, w, h) in semilla:
        cv2.rectangle(img_semilla, (x, y), (x + w, y + h), (0, 255, 255), 1)
    img_det = rgb.copy()
    cv2.rectangle(img_det, (x0, y0), (x1, y1), (0, 255, 0), 2)
    recorte = rgb[y0:y1, x0:x1].copy()
    for (x, y, w, h) in caracteres:
        cv2.rectangle(recorte, (x - x0, y - y0), (x - x0 + w, y - y0 + h), (255, 255, 0), 1)

    plt.figure(figsize=(15, 8))
    plt.suptitle(f'Patente - {ruta.stem}')
    plt.subplot(2, 3, 1)
    imshow(rgb, new_fig=False, color_img=True, title='1) Original')
    plt.subplot(2, 3, 2)
    imshow(binaria, new_fig=False, title='2) Binarizacion adaptativa (bloque 31, C=-12)')
    plt.subplot(2, 3, 3)
    imshow(img_cands, new_fig=False, color_img=True, title=f'3) Candidatos a caracter ({len(cands)})')
    plt.subplot(2, 3, 4)
    imshow(img_semilla, new_fig=False, color_img=True, title=f'4) A: grupo semilla ({len(semilla)})')
    plt.subplot(2, 3, 5)
    imshow(img_det, new_fig=False, color_img=True, title='5) A: patente detectada')
    plt.subplot(2, 3, 6)
    imshow(recorte, new_fig=False, color_img=True, title=f'6) B: {len(caracteres)} caracteres segmentados')
    plt.tight_layout()
    plt.savefig(SALIDA / f'{ruta.stem}_etapas.png', dpi=150)

    return (x0, y0, x1, y1), len(caracteres), recorte


def figura_resumen(recortes):
    """Grilla con las patentes recortadas y sus caracteres marcados."""
    plt.figure(figsize=(16, 9))
    plt.suptitle('Patentes detectadas y caracteres segmentados')
    for k, (nombre, cantidad, recorte) in enumerate(recortes, start=1):
        plt.subplot(3, 4, k)
        imshow(recorte, new_fig=False, color_img=True, title=f'{nombre}: {cantidad} caracteres')
    plt.tight_layout()
    plt.savefig(SALIDA / 'resumen_patentes.png', dpi=150)


def main(mostrar=True):
    SALIDA.mkdir(parents=True, exist_ok=True)
    archivos = sorted(DATA.glob('img*.png'))

    print(f"\n{'=' * 60}")
    print(f" Problema 2 - Procesando {len(archivos)} imagenes de patentes")
    print(f"{'=' * 60}\n")

    resultados, recortes = {}, []
    for ruta in archivos:
        caja, n, recorte = procesar(ruta)
        resultados[ruta.stem] = (caja, n) if caja is not None else None
        if recorte is not None:
            recortes.append((ruta.stem, n, recorte))
        if not mostrar:
            plt.close()

    figura_resumen(recortes)

    detectadas = sum(r is not None for r in resultados.values())
    con_seis = sum(r is not None and r[1] == 6 for r in resultados.values())
    print(f"\n{'-' * 60}")
    print(f"Patentes detectadas: {detectadas}/{len(archivos)} | con 6 caracteres: {con_seis}/{len(archivos)}")

    if mostrar:
        plt.show()
    else:
        plt.close('all')
    return resultados


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Problema 2: detección de patentes y segmentación de caracteres.')
    parser.add_argument('--sin-ventanas', action='store_true', help='solo guarda las figuras, no las muestra')
    main(mostrar=not parser.parse_args().sin_ventanas)
