import argparse
import problema1
import problema2

parser = argparse.ArgumentParser(description='TP2 PDI: ejecuta el problema 1, el 2 o ambos.')
parser.add_argument('problema', nargs='?', choices=['1', '2'], help='problema a ejecutar (por defecto, ambos)')
parser.add_argument('--sin-ventanas', action='store_true', help='solo guarda las figuras, no las muestra')
args = parser.parse_args()

if args.problema in (None, '1'):
    problema1.main(mostrar=not args.sin_ventanas)
if args.problema in (None, '2'):
    problema2.main(mostrar=not args.sin_ventanas)
