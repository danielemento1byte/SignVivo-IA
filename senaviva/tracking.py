"""Captura MediaPipe: EXCLUSIVAMENTE dos manos (42 puntos).

MediaPipe Hands interpreta handedness asumiendo imágenes tipo selfie reflejadas.
La app refleja imágenes ANTES de procesarlas para mantener esa convención.
"""
import numpy as np

CONNECTIONS=((0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
             (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
             (13,17),(17,18),(18,19),(19,20),(0,17))


def unpack_hands(result) -> np.ndarray:
    """[2,21,3]: ranura 0 = Left, 1 = Right. Ausente = NaN.

    MediaPipe a veces etiqueta las dos manos igual; la segunda ocupa la otra
    ranura en lugar de perderse.
    """
    out=np.full((2,21,3),np.nan,np.float32)
    if not result.multi_hand_landmarks:return out
    found=[]
    for hand,handed in zip(result.multi_hand_landmarks,result.multi_handedness):
        cat=handed.classification[0]
        slot={'left':0,'right':1}.get(cat.label.lower())
        if slot is None:continue
        pts=np.array([[p.x,p.y,p.z] for p in hand.landmark],np.float32)
        if pts.shape==(21,3):found.append((float(cat.score),slot,pts))
    used=set()
    for _,slot,pts in sorted(found,key=lambda i:-i[0]):
        if slot in used:slot=1-slot
        if slot in used:continue
        out[slot]=pts;used.add(slot)
    return out


class HandsTracker:
    def __init__(self, model_complexity: int = 1, detect_width: int = 0, max_hands: int = 2,
                 detection: float = .55):
        self.max_hands=max_hands
        self.detection=detection
        self.model_complexity=model_complexity
        self.detect_width=detect_width
        self.hands=None

    def __enter__(self):
        try:
            import cv2,mediapipe as mp
            self.cv=cv2
            self.hands=mp.solutions.hands.Hands(static_image_mode=False,max_num_hands=self.max_hands,
                model_complexity=self.model_complexity,min_detection_confidence=self.detection,
                min_tracking_confidence=.50)
        except (ImportError,AttributeError) as exc:
            raise RuntimeError('Falta mediapipe 0.10.21 u OpenCV. Ejecuta INSTALAR.bat.') from exc
        except (FileNotFoundError,OSError) as exc:
            raise RuntimeError('MediaPipe no abre sus archivos. Suele ocurrir si la ruta de '
                               'instalación tiene tildes o Ñ. Ejecuta INSTALAR.bat.') from exc
        return self

    def __exit__(self,*args):
        if self.hands is not None:self.hands.close();self.hands=None

    def process(self, mirrored_bgr):
        h,w=mirrored_bgr.shape[:2]
        if self.detect_width and w>self.detect_width:
            mirrored_bgr=self.cv.resize(mirrored_bgr,(self.detect_width,round(h*self.detect_width/w)),
                                        interpolation=self.cv.INTER_AREA)
        rgb=self.cv.cvtColor(mirrored_bgr,self.cv.COLOR_BGR2RGB)
        rgb.flags.writeable=False
        return unpack_hands(self.hands.process(rgb))


def draw_hands(frame, raw):
    import cv2
    h,w=frame.shape[:2]
    for slot in range(2):
        p=raw[slot]
        if not np.isfinite(p).all(axis=1).any():continue
        col=(80,210,130) if slot==0 else (255,190,90)
        for a,b in CONNECTIONS:
            if np.isfinite(p[[a,b],:2]).all():
                cv2.line(frame,(int(p[a,0]*w),int(p[a,1]*h)),(int(p[b,0]*w),int(p[b,1]*h)),col,2)
        for q in p:
            if np.isfinite(q[:2]).all():cv2.circle(frame,(int(q[0]*w),int(q[1]*h)),3,col,-1)
    return frame
