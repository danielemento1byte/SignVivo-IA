"""Punto de entrada de SeñaViva AI."""
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(description='SeñaViva AI')
    parser.add_argument('--camera', type=int, default=0, help='Índice de la cámara')
    parser.add_argument('--eco', action='store_true', help='Menor consumo de CPU')
    parser.add_argument('--diagnostico', action='store_true', help='Comprobar el equipo y salir')
    parser.add_argument('--sin-camara', action='store_true', help='Diagnóstico sin abrir la cámara')
    parser.add_argument('--probar-voz', action='store_true', help='Diagnóstico con audio audible')
    args = parser.parse_args()
    # menos mensajes internos de MediaPipe en la consola
    os.environ.setdefault('GLOG_minloglevel', '2')
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='replace')
    if args.diagnostico:
        from senaviva.diagnostics import run
        return run(args.camera, not args.sin_camara, args.probar_voz)
    try:
        from senaviva.ui import run
        run(args.camera, args.eco)
    except ImportError as exc:
        print(f'Falta una dependencia ({exc.name}). Ejecuta INSTALAR.bat.')
        return 1
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f'\nSeñaViva AI no pudo iniciar: {exc}\nEjecuta DIAGNOSTICO.bat.')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
