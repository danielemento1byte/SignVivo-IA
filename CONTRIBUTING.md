# Contribuir a SeñaViva AI

## Señas y bibliotecas
1. **Crear:** *Enseñar señas*, 5 a 10 ejemplos, con la procedencia correcta.
2. **Validar:** pulsa *Probar* con capturas nuevas, prueba con otra persona y revisa *Conflictos*.
   Para marcar una seña como «LSP revisada», debe revisarla una persona usuaria de LSP.
3. **Exportar:** *Biblioteca → Mis señas → Exportar*, elige licencia. Exige consentimiento de quien grabó.
4. **Compartir:** abre un *pull request* que añada el `.svp` a `bibliotecas/` con una entrada en su
   README (nombre, señas, estado, licencia, quién revisó —solo si desea figurar—).
5. **Importar:** *Biblioteca → Importar* (o *Incluido → Instalar*) y después *Comprobar* cada seña.
6. **Corregir:** abre una incidencia indicando paquete, seña y motivo.

## Estados
| Estado | Significado |
|---|---|
| experimental | Contiene señas sin revisión lingüística |
| personalizada | Gestos propios; no son LSP |
| revisada | Quien exporta declara revisión por persona usuaria de LSP; los mantenedores deben confirmarla |

Publicar una seña no demuestra que sea correcta.

## Datos y privacidad
Sin videos, fotos, nombres ni datos personales. Los puntos de las manos describen movimientos de
una persona: solo con su consentimiento, que pueda retirarse. No subas credenciales.

## Código
Python 3.11. Antes de proponer cambios: `python -m pytest tests`. Pocas dependencias, nada de
`pickle` ni contenido ejecutable en paquetes, y ninguna métrica que no se pueda reproducir.
