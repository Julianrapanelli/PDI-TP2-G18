import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RAIZ = Path(__file__).parent
DATA = RAIZ / 'data'
SALIDA = RAIZ / 'resultados' / 'problema1'

RHO_DADO = 0.83       # factor de forma: dados <= 0.80, monedas >= 0.86
AREA_10C = 90000      # áreas medidas: 10c ~71-78k, 1 peso ~100-104k, 50c ~117-121k
AREA_1P = 110000
VALORES = {'10 centavos': 0.10, '1 peso': 1.00, '50 centavos': 0.50}
COLORES = {'10 centavos': (0, 120, 255), '1 peso': (0, 200, 0),
           '50 centavos': (255, 140, 0), 'dado': (255, 0, 0)}   # RGB
ETIQUETAS = {'10 centavos': '10c', '1 peso': '1p', '50 centavos': '50c'}


def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=False, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:        
        plt.show(block=blocking)


def imreconstruct(marker, mask, kernel=None):
    if kernel is None:
        kernel = np.ones((3, 3), np.uint8)
    while True:
        expanded = cv2.dilate(marker, kernel)
        expanded_intersection = cv2.bitwise_and(src1=expanded, src2=mask)
        if (marker == expanded_intersection).all():
            break
        marker = expanded_intersection
    return expanded_intersection


def imfillhole(img):
    mask = np.zeros_like(img)
    mask = cv2.copyMakeBorder(mask[1:-1, 1:-1], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=int(255))
    marker = cv2.bitwise_not(img, mask=mask)
    img_c = cv2.bitwise_not(img)
    img_r = imreconstruct(marker=marker, mask=img_c)
    return cv2.bitwise_not(img_r)


def factor_forma(obj):
    contornos, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    area = cv2.contourArea(contornos[0])
    perimetro = cv2.arcLength(contornos[0], True)
    return 4 * np.pi * area / perimetro ** 2


def segmentar(gris):
    suave = cv2.GaussianBlur(gris, (9, 9), 0)
    bordes = cv2.Canny(suave, 30, 90)
    dilatada = cv2.dilate(bordes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    rellena = imfillhole(dilatada)
    limpia = cv2.morphologyEx(rellena, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
    return {'suave': suave, 'bordes': bordes, 'dilatada': dilatada, 'rellena': rellena, 'limpia': limpia}


def clasificar(binaria):
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(binaria)
    objetos = []
    for i in range(1, n):
        rho = factor_forma((etiquetas == i).astype(np.uint8))
        area = stats[i, cv2.CC_STAT_AREA]
        if rho < RHO_DADO:
            clase = 'dado'
        elif area < AREA_10C:
            clase = '10 centavos'
        elif area < AREA_1P:
            clase = '1 peso'
        else:
            clase = '50 centavos'
        bbox = tuple(int(v) for v in stats[i, :4])
        objetos.append({'id': i, 'clase': clase, 'area': int(area), 'rho': rho, 'bbox': bbox})
    return etiquetas, objetos


def contar_puntos(gris, obj):
    x, y, w, h = cv2.boundingRect(obj)
    roi = gris[y:y + h, x:x + w]
    mascara = obj[y:y + h, x:x + w]
    umbral, _ = cv2.threshold(roi[mascara == 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    oscuros = ((roi < umbral) & (mascara == 1)).astype(np.uint8)
    n, etiquetas, stats, centroides = cv2.connectedComponentsWithStats(oscuros)
    puntos = 0
    centros = []
    for i in range(1, n):
        if 1000 <= stats[i, cv2.CC_STAT_AREA] <= 4000 and factor_forma((etiquetas == i).astype(np.uint8)) > 0.7:
            puntos += 1
            centros.append((centroides[i, 0], centroides[i, 1]))
    return puntos, roi, oscuros, umbral, centros


def main(mostrar=True):
    SALIDA.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(DATA / 'monedas.jpg'))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    etapas = segmentar(gris)
    etiquetas, objetos = clasificar(etapas['limpia'])

    dados = [obj for obj in objetos if obj['clase'] == 'dado']
    detalle_dados = []
    for obj in dados:
        puntos, roi, oscuros, umbral, centros = contar_puntos(gris, (etiquetas == obj['id']).astype(np.uint8))
        obj['valor'] = puntos
        detalle_dados.append((roi, oscuros, umbral, centros))

    monedas = {'10 centavos': 0, '1 peso': 0, '50 centavos': 0}
    for obj in objetos:
        if obj['clase'] != 'dado':
            monedas[obj['clase']] += 1
    total = sum(VALORES[clase] * cantidad for clase, cantidad in monedas.items())
    valores_dados = [obj['valor'] for obj in dados]

    # Salida por terminal
    print('##### Problema 1 - Monedas y dados')
    print(f'> A) Segmentación: {len(objetos)} objetos')
    print('  Objeto |   Área | Factor de forma | Clase')
    for obj in objetos:
        print(f"  {obj['id']:6d} | {obj['area']:6d} | {obj['rho']:15.3f} | {obj['clase']}")
    print(f'> B) Monedas: {sum(monedas.values())}')
    for clase, cantidad in monedas.items():
        print(f'  {clase}: {cantidad}')
    print(f'  Total: ${total:.2f}')
    print(f'> C) Dados: {len(dados)}')
    for k, obj in enumerate(dados, start=1):
        print(f"  Dado {k} (objeto {obj['id']}): {obj['valor']}")
    print(f'  Suma: {sum(valores_dados)}')

    # Figura 1: etapas de la segmentación
    plt.figure(figsize=(15, 9))
    paneles = [(rgb, 'Original', True),
               (etapas['suave'], 'Gris suavizado (Gauss 9x9)', False),
               (etapas['bordes'], 'Bordes (Canny 30/90)', False),
               (etapas['dilatada'], 'Dilatación (elipse 31)', False),
               (etapas['rellena'], 'Relleno de huecos', False),
               (etapas['limpia'], 'Apertura (elipse 61)', False)]
    for k, (imagen, titulo, color) in enumerate(paneles, start=1):
        plt.subplot(2, 3, k)
        imshow(imagen, new_fig=False, title=titulo, color_img=color)
    plt.tight_layout()
    plt.savefig(SALIDA / 'p1_segmentacion.png', dpi=150)

    # Figura 2: componentes, factor de forma y clasificación
    n = len(objetos) + 1
    componentes = cv2.applyColorMap(np.uint8(255 / (n - 1) * etiquetas), cv2.COLORMAP_JET)
    componentes = cv2.cvtColor(componentes, cv2.COLOR_BGR2RGB)

    forma = np.zeros_like(rgb)
    for obj in objetos:
        forma[etiquetas == obj['id']] = (255, 0, 0) if obj['clase'] == 'dado' else (0, 120, 255)

    clasificada = rgb.copy()
    for obj in objetos:
        x, y, w, h = obj['bbox']
        color = COLORES[obj['clase']]
        texto = f"dado {obj['valor']}" if obj['clase'] == 'dado' else ETIQUETAS[obj['clase']]
        cv2.rectangle(clasificada, (x, y), (x + w, y + h), color, 12)
        cv2.putText(clasificada, texto, (x, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 3, color, 8)
    titulo_dados = ' y '.join(str(v) for v in valores_dados)
    titulo = (f"Clasificación: {monedas['10 centavos']}x10c, {monedas['1 peso']}x1p, "
              f"{monedas['50 centavos']}x50c, dados {titulo_dados}")

    plt.figure(figsize=(18, 6))
    plt.subplot(1, 3, 1)
    imshow(componentes, new_fig=False, title=f'Componentes conectadas ({len(objetos)})', color_img=True)
    plt.subplot(1, 3, 2)
    imshow(forma, new_fig=False, title='Factor de forma: monedas (azul) y dados (rojo)', color_img=True)
    plt.subplot(1, 3, 3)
    imshow(clasificada, new_fig=False, title=titulo, color_img=True)
    plt.tight_layout()
    plt.savefig(SALIDA / 'p1_clasificacion.png', dpi=150)

    # Figura 3: conteo de puntos de cada dado
    plt.figure(figsize=(12, 4 * len(dados)))
    for k, (obj, (roi, oscuros, umbral, centros)) in enumerate(zip(dados, detalle_dados), start=1):
        marcada = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
        for cx, cy in centros:
            cv2.circle(marcada, (int(cx), int(cy)), 30, (0, 255, 0), 4)
        plt.subplot(len(dados), 3, 3 * (k - 1) + 1)
        imshow(roi, new_fig=False, title=f'Dado {k}: recorte')
        plt.subplot(len(dados), 3, 3 * (k - 1) + 2)
        imshow(oscuros, new_fig=False, title=f'Dado {k}: Otsu (umbral {umbral:.0f})')
        plt.subplot(len(dados), 3, 3 * (k - 1) + 3)
        imshow(marcada, new_fig=False, title=f"Dado {k}: {obj['valor']} puntos", color_img=True)
    plt.tight_layout()
    plt.savefig(SALIDA / 'p1_dados.png', dpi=150)

    if mostrar:
        plt.show()
    else:
        plt.close('all')

    return {'monedas': monedas, 'dados': valores_dados}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Problema 1: detección y clasificación de monedas y dados.')
    parser.add_argument('--sin-ventanas', action='store_true', help='solo guarda las figuras, no las muestra')
    main(mostrar=not parser.parse_args().sin_ventanas)
