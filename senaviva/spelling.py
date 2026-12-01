"""Sugerencias de ortografía y autocompletado en español, locales y opcionales.

Lista propia y corta. Nunca modifica el mensaje: solo propone.
"""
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
encontrar llamar preguntar responder jugar trabajar viajar volver empezar terminar repetir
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
sistema señas lengua señal manos cámara calibrar guardar borrar enviar compartir biblioteca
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


def suggest(word, extra=(), limit=4):
    """Hasta `limit` propuestas: primero completar, después corregir."""
    key = plain(word)
    if len(key) < 2:
        return []
    pool, seen = [], set()
    for w in [*extra, *WORDS]:
        p = plain(w)
        if p not in seen:
            seen.add(p)
            pool.append((w, p))
    exact = [w for w, p in pool if p == key and w.lower() != word.lower()]
    complete = [w for w, p in pool if p.startswith(key) and p != key]
    known = any(w.lower() == word.lower() for w, _ in pool)    # bien escrita: no se corrige
    fix = [w for w, p in pool if _one_edit(key, p)] if len(key) >= 3 and not known else []
    out = []
    for w in exact + complete + fix:
        if w.upper() not in out:
            out.append(w.upper())
    return out[:limit]
