"""Crea modelos/guia_lsp.npz: una foto real por letra, número y gesto, con sus puntos para señalar el dedo a corregir.

Uso:  python herramientas/crear_guia.py CARPETA   (con manos.zip, peruano.zip, ver entrenar_alfabeto.py, y tres fotos libres de
      https://commons.wikimedia.org/wiki/ : pulgar.jpg = File:Thumbs_Up.JPG, dorso.jpg = File:Right_hand_back_against_wall.jpg,
      cambiar.jpg = File:I_love_you-gesture.JPG)
"""
import os
import re
import sys
import zipfile
from pathlib import Path

os.environ.setdefault('GLOG_minloglevel', '2')
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from senaviva.alphabet import DIGITS_PATH, Alphabet, normalise  # noqa: E402
from senaviva.drawing import BACK, CONNECTIONS  # noqa: E402
from senaviva.practice import ERASE, REST, SPACE, SPEAK, SWITCH  # noqa: E402

SIZE = 260
# se hacen distinto que en el conjunto «manos»: la foto peruana más nítida, ya orientada como en el espejo
PERUVIAN = {'G': '1212.jpg', 'H': '1262.jpg', 'P': '1552.jpg', 'Q': '1594.jpg', 'T': '1703.jpg', 'U': '1758.jpg'}
SWITCH_OUTLINE = (440, 1690, 412, 1450, 404, 1180, 389, 1060, 350, 915, 364, 886, 393, 884, 420, 910, 464, 1002, 524, 1082,
                  584, 1030, 650, 994, 724, 966, 746, 790, 776, 600, 796, 552, 830, 538, 862, 562, 870, 620, 858, 840, 846, 985,
                  862, 1080, 894, 1170, 958, 1196, 1070, 1146, 1170, 1084, 1230, 1074, 1268, 1086, 1276, 1118, 1250, 1155,
                  1150, 1232, 1036, 1318, 944, 1430, 838, 1522, 780, 1560, 730, 1617, 694, 1700)
NAMES = {'K': '3'}                    # la K peruana es el «3» de ese conjunto


def sharpen(image, p):
    """Fotos de 100 píxeles: se amplían y se afilan antes de recortar."""
    big = cv2.bilateralFilter(cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_LANCZOS4), 7, 18, 5)
    return cv2.addWeighted(big, 1.7, cv2.GaussianBlur(big, (0, 0), 4), -.7, 0), p * 4


def detect(hands, image):
    pad = int(max(image.shape[:2]) * .3)
    big = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    found = hands.process(cv2.cvtColor(big, cv2.COLOR_BGR2RGB)).multi_hand_landmarks
    h, w = big.shape[:2]
    return np.float32([(q.x * w - pad, q.y * h - pad, q.z * w) for q in found[0].landmark]) if found else None


def cut_out(image, p):
    """Solo la mano: separa el fondo a partir de los puntos detectados."""
    palm = np.linalg.norm(p[9, :2] - p[0, :2])
    near, core = np.zeros(image.shape[:2], np.uint8), np.zeros(image.shape[:2], np.uint8)
    hull = cv2.convexHull(p[[0, 1, 5, 9, 13, 17], :2].astype(np.int32))
    for mask, width in ((near, .8), (core, .16)):
        cv2.fillPoly(mask, [hull], 1)
        for a, b in CONNECTIONS:
            cv2.line(mask, *(tuple(int(v) for v in p[k, :2]) for k in (a, b)), 1, max(int(palm * width), 2))
    mask = np.where(core > 0, cv2.GC_FGD, np.where(near > 0, cv2.GC_PR_FGD, cv2.GC_BGD)).astype(np.uint8)
    cv2.grabCut(image, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    keep = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    n, parts, stats, _ = cv2.connectedComponentsWithStats(keep)
    if n > 1:
        keep = (parts == 1 + int(stats[1:, 4].argmax())).astype(np.uint8)
    return (cv2.GaussianBlur(keep.astype(np.float32), (0, 0), palm / 22) > .5).astype(np.float32)     # borde liso


def tile(image, p, flip, dark):
    """Cuadro centrado en la mano, con la orientación que se ve en el espejo."""
    if dark:
        mask = (image.max(2) > 12).astype(np.float32)
    else:
        mask = cut_out(image, p)
    k = SIZE * .9 / max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) * .92
    ys, xs = np.nonzero(mask > 0)
    k = min(k, SIZE * .94 / max(np.ptp(xs), np.ptp(ys)))
    centre = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2])
    m = np.float32([[k, 0, SIZE / 2 - k * centre[0]], [0, k, SIZE / 2 - k * centre[1]]])
    flags = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    hand = cv2.warpAffine(image, m, (SIZE, SIZE), flags=flags, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    alpha = cv2.GaussianBlur(cv2.warpAffine(mask, m, (SIZE, SIZE)), (0, 0), 1.2)[..., None]
    light = hand * (150 / max(float(hand[alpha[..., 0] > .9].mean()), 1)) ** .6      # brillo parejo
    out = np.clip(light, 0, 255) * alpha + np.array(BACK) * (1 - alpha)
    q = p[:, :2] * k + m[:, 2]
    if flip:
        out, q = out[:, ::-1], np.column_stack([SIZE - 1 - q[:, 0], q[:, 1]])
    return out.astype(np.uint8), q


def main(folder):
    import mediapipe as mp
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=.3)
    guides, rng = Alphabet().guides | Alphabet(DIGITS_PATH).guides, np.random.default_rng(0)
    sets = {k: zipfile.ZipFile(Path(folder) / f'{k}.zip') for k in ('manos', 'peruano')}
    files = {}
    for name in sets['manos'].namelist():
        m = re.match(r'asl_dataset/([0-9a-z])/hand\d_[^/]+\.jpe?g$', name)
        if m:
            files.setdefault(m[1].upper(), []).append(name)
    out = {}
    for letter in 'ABCDEFGHIKLMNOPQRSTUVWXY0123456789':
        if letter in PERUVIAN:
            image = cv2.imdecode(np.frombuffer(sets['peruano'].read('data/images/' + PERUVIAN[letter]), np.uint8), 1)
            out[letter] = tile(*sharpen(image, detect(hands, image)), False, False)
            continue
        best = None
        for name in rng.permutation(files[NAMES.get(letter, letter)])[:70]:
            image = cv2.imdecode(np.frombuffer(sets['manos'].read(name), np.uint8), 1)
            p = detect(hands, image)
            if p is None:
                continue
            a = normalise(p)
            errors = [np.linalg.norm((a * (s, 1, 1) - guides[letter])[:, :2], axis=1).mean() for s in (1, -1)]
            cost = min(errors)
            if best is None or cost < best[0]:
                best = cost, image, p, bool(np.argmin(errors))
        out[letter] = tile(*best[1:], True)
        print(letter, round(float(best[0]), 2), best[1].shape)
    out[SPACE] = out['5']
    photo = cv2.imdecode(np.fromfile(Path(folder) / 'dorso.jpg', np.uint8), 1)
    photo = cv2.resize(photo, (375, 500), interpolation=cv2.INTER_AREA)
    out[REST] = tile(photo, detect(hands, photo), True, False)
    photo = cv2.imdecode(np.fromfile(Path(folder) / 'pulgar.jpg', np.uint8), 1)[1500:2750, 1150:2300]
    photo = cv2.resize(photo, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    image, points = tile(photo, detect(hands, photo), True, False)
    out[SPEAK] = image, points
    out[ERASE] = image[::-1], np.column_stack([points[:, 0], SIZE - 1 - points[:, 1]])
    photo = cv2.imdecode(np.fromfile(Path(folder) / 'cambiar.jpg', np.uint8), 1)
    points, outline = detect(hands, photo) / 2, np.zeros(photo.shape[:2], np.uint8)
    cv2.fillPoly(outline, [np.int32(SWITCH_OUTLINE).reshape(-1, 2)], 1)                   # el fondo confunde al recorte
    photo = cv2.resize(photo * outline[..., None], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    out[SWITCH] = tile(photo, points, True, True)
    letters = sorted(out)
    blank = np.full((SIZE, SIZE, 3), BACK, np.uint8)
    sheet = np.vstack([np.hstack(([out[x][0] for x in letters[i:i + 6]] + [blank] * 5)[:6]) for i in range(0, len(letters), 6)])
    np.savez_compressed(ROOT / 'modelos' / 'guia_lsp.npz', letters=np.array(letters),
                        points=np.stack([out[x][1] for x in letters]).astype(np.float32),
                        sheet=cv2.imencode('.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])[1])
    return sheet


if __name__ == '__main__':
    cv2.imwrite(str(Path(sys.argv[1]) / 'guia.png'), main(sys.argv[1]))
