"""Sugerencias de palabras en español, locales y opcionales. Nunca modifica el mensaje: solo propone.

Usa lo que la cámara dudó en cada letra: si leyó «HOLS» pero la S podía ser A, propone HOLA.
"""
import math
import unicodedata

WORDS = """
hola adiós gracias por favor disculpa perdón buenos días buenas tardes noches bienvenido saludos
sí no bien mal tal vez quizá claro vale listo ayuda ayudar necesito necesitar quiero querer puedo poder
agua comida comer beber baño descansar dormir hambre sed frío calor dolor médico medicina hospital clínica
farmacia emergencia policía bomberos peligro cuidado salida entrada
familia mamá papá madre padre hermano hermana hijo hija abuelo abuela tío tía primo prima esposo esposa
amigo amiga persona gente niño niña joven adulto señor señora hombre mujer bebé vecino
casa escuela colegio universidad facultad salón aula clase curso profesor profesora alumno alumna
estudiante estudiar aprender enseñar entender leer escribir examen tarea proyecto feria libro cuaderno
biblioteca laboratorio computadora internet teléfono celular correo mensaje nombre apellido edad
ciudad país Perú Lima calle avenida parque mercado tienda banco oficina trabajo trabajar comedor
yo tú él ella nosotros ustedes ellos mi tu su nuestro este esta ese esa aquí allí allá
qué quién cuándo dónde cómo cuánto porqué porque para con sin sobre entre desde hasta
ser estar tener hacer ir venir ver mirar oír hablar decir saber conocer pensar creer sentir gustar
caminar correr salir entrar abrir cerrar comprar vender pagar dar tomar traer llevar esperar buscar
encontrar llamar preguntar responder jugar viajar volver empezar terminar repetir
hoy mañana ayer ahora luego después antes siempre nunca tarde temprano pronto semana mes año hora minuto
lunes martes miércoles jueves viernes sábado domingo enero febrero marzo abril mayo junio julio agosto
septiembre octubre noviembre diciembre
uno dos tres cuatro cinco seis siete ocho nueve diez cien mil primero segundo último
rojo azul verde amarillo blanco negro color grande pequeño nuevo viejo bueno malo mejor peor mucho poco
más menos todo nada algo alguien nadie otro mismo igual diferente fácil difícil rápido lento
feliz triste enojado cansado enfermo sano contento preocupado tranquilo nervioso
pan arroz leche fruta manzana plátano pollo pescado carne sopa ensalada café té jugo azúcar sal
mesa silla cama puerta ventana ropa zapato dinero precio boleto carro bus tren avión bicicleta
perro gato animal planta árbol flor sol luna lluvia viento tierra mar río cerro
sistema señas lengua señal manos cámara calibrar guardar borrar enviar compartir
ingeniería industrial sistemas ciencia tecnología inteligencia artificial innovación comunidad
Ana Carlos Daniel Diego José Juan Luis María Pedro Rosa Sofía Lucía Miguel Jesús Sergio Alejandro
""".split()

LETTERS = 'ABCDEFGHIJKLMNÑOPQRSTUVWXYZ'


def plain(text):
    """Minúsculas sin tildes, conservando la ñ."""
    text = text.lower().replace('ñ', '\x00')
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if not unicodedata.combining(c))
    return text.replace('\x00', 'ñ')


def _one_edit(a, b):
    """¿Difieren en una sola letra puesta, quitada, cambiada o dos vecinas invertidas?"""
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1
                                  and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def suggest(word, extra=(), limit=4, options=()):
    """Hasta `limit` propuestas para lo deletreado hasta ahora.

    `options`: por cada letra, {lectura posible: probabilidad} según la cámara.
    """
    key = plain(word)
    if len(key) < 2:
        return []
    pool = {}
    for w in [*extra, *WORDS]:
        pool.setdefault(plain(w), w)
    known = word.lower() in {w.lower() for w in pool.values()}       # bien escrita: no se corrige
    scores = {}
    for p, w in pool.items():
        if w.lower() == word.lower() or len(p) < len(key) - 1:
            continue
        cost = None
        if len(p) >= len(key):
            total = .35 * (len(p) - len(key))                         # letras que faltan por señar
            for i, letter in enumerate(key):
                if p[i] == letter:
                    continue
                seen = options[i].get(p[i].upper(), 0.) if i < len(options) else 0.
                total += 9. if seen < .02 else .6 - math.log(seen)
            cost = total if total < 7 else None
        if cost is None and len(key) >= 3 and not known and _one_edit(key, p):
            cost = 5.
        if cost is not None and not (known and len(p) == len(key)):
            scores[w.upper()] = cost
    return sorted(scores, key=lambda w: (scores[w], len(w)))[:limit]
