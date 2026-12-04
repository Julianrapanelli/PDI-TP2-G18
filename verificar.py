import sys

P1_ESPERADO = {'10 centavos': 9, '1 peso': 5, '50 centavos': 3}
DADOS_ESPERADOS = [3, 5]
P2_ESPERADO = {
    'img01': (331, 135, 413, 177),
    'img02': (319, 194, 394, 234),
    'img03': (231, 171, 317, 218),
    'img04': (311, 173, 397, 221),
    'img05': (247, 105, 341, 156),
    'img06': (276, 170, 390, 224),
    'img07': (253, 161, 323, 189),
    'img08': (184, 200, 263, 238),
    'img09': (359, 230, 450, 265),
    'img10': (289, 250, 373, 288),
    'img11': (254, 204, 325, 236),
    'img12': (324, 189, 382, 217),
}


def informar(nombre, obtenido, esperado):
    ok = obtenido == esperado
    print(f"{'OK   ' if ok else 'FALLA'} {nombre}: obtenido={obtenido} esperado={esperado}")
    return ok


def verificar_problema1():
    import problema1
    res = problema1.main(mostrar=False)
    return all([informar('Problema 1 - monedas', res['monedas'], P1_ESPERADO),
                informar('Problema 1 - dados', sorted(res['dados']), DADOS_ESPERADOS)])


def verificar_problema2():
    import problema2
    res = problema2.main(mostrar=False)
    oks = []
    for nombre, caja in P2_ESPERADO.items():
        obtenido = res.get(nombre)
        oks.append(informar(f'Problema 2 - {nombre}', obtenido, (caja, 6)))
    return all(oks)


if __name__ == '__main__':
    pedidos = sys.argv[1:] or ['1', '2']
    resultados = []
    if '1' in pedidos:
        resultados.append(verificar_problema1())
    if '2' in pedidos:
        resultados.append(verificar_problema2())
    print('\nVERIFICACIÓN COMPLETA: OK' if all(resultados) else '\nVERIFICACIÓN: HAY FALLAS')
    sys.exit(0 if all(resultados) else 1)
