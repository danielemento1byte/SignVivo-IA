"""Voz local en español con la síntesis de Windows (sin Internet ni descargas).

Un único proceso PowerShell permanece abierto y recibe cada frase en Base64 por
su entrada estándar: no se interpola texto en el código y la cámara no se detiene.
"""
import base64
import queue
import subprocess
import sys
import threading

MAX_CHARS = 500

SCRIPT = r'''
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Speech
$voz = New-Object System.Speech.Synthesis.SpeechSynthesizer
$es = $voz.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'es*' } | Select-Object -First 1
if ($es) { $voz.SelectVoice($es.VoiceInfo.Name) }
[Console]::Out.WriteLine('LISTO ' + $voz.Voice.Name + ' | ' + $voz.Voice.Culture.Name)
$rapido = New-Object System.Speech.Synthesis.PromptStyle([System.Speech.Synthesis.PromptRate]::Fast)
while (($linea = [Console]::In.ReadLine()) -ne $null) {
  try {
    $texto = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($linea))
    $voz.SpeakAsyncCancelAll()
    if ($texto[0] -eq [char]1) {
      $letra = New-Object System.Speech.Synthesis.PromptBuilder($voz.Voice.Culture)
      $letra.StartStyle($rapido)
      $letra.AppendTextWithHint($texto.Substring(1), [System.Speech.Synthesis.SayAs]::SpellOut)
      $letra.EndStyle()
      [void]$voz.SpeakAsync($letra)
    } else { $voz.Speak($texto) }
    [Console]::Out.WriteLine('OK')
  } catch { [Console]::Out.WriteLine('ERROR') }
}
'''


def _command():
    encoded = base64.b64encode(SCRIPT.encode('utf-16le')).decode('ascii')
    return ['powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded]


class VoiceSpeaker:
    """Cola corta de frases atendida en un hilo propio."""

    def __init__(self, enabled=True, command=None):
        self.enabled = enabled
        self.error = None
        self.voice_name = None
        self.spoken = 0
        self._default = command is None
        self._command = command or _command()
        self._jobs = queue.Queue(maxsize=6)
        self._stop = threading.Event()
        self._process = None
        self._thread = threading.Thread(target=self._worker, name='voz', daemon=True)
        self._thread.start()

    def say(self, text, letter=False) -> bool:
        """`letter`: se dice su nombre y lo siguiente la interrumpe; así nunca se acumula retraso."""
        message = ' '.join(str(text).split())[:MAX_CHARS]
        if not self.enabled or not message or self._stop.is_set():
            return False
        message = '\x01' * letter + message
        while True:
            try:
                self._jobs.put_nowait(message)
                return True
            except queue.Full:      # se descarta la frase más antigua
                try:
                    self._jobs.get_nowait()
                except queue.Empty:
                    pass

    def _start(self):
        if self._process and self._process.poll() is None:
            return self._process
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        self._process = subprocess.Popen(self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True, encoding='utf-8',
                                         errors='replace', creationflags=flags)
        ready = self._process.stdout.readline().strip()
        if not ready.startswith('LISTO'):
            raise RuntimeError('La voz de Windows no está disponible.')
        self.voice_name = ready[6:]
        return self._process

    def _worker(self):
        if self._default and sys.platform != 'win32':
            self.error = 'La voz solo está disponible en Windows.'
            return
        if self.enabled:
            try:
                self._start()        # precarga: la primera frase sale sin demora
            except (OSError, RuntimeError) as exc:
                self.error = str(exc)
        while not self._stop.is_set():
            try:
                message = self._jobs.get(timeout=.2)
            except queue.Empty:
                continue
            try:
                process = self._start()
                process.stdin.write(base64.b64encode(message.encode('utf-8')).decode('ascii') + '\n')
                process.stdin.flush()
                if process.stdout.readline().strip() != 'OK':
                    raise RuntimeError('No se pudo reproducir la frase.')
                self.spoken += 1
                self.error = None
            except (OSError, RuntimeError, ValueError) as exc:
                if not self._stop.is_set():
                    self.error = str(exc) or 'Error de voz.'

    def close(self):
        self._stop.set()
        for _ in range(2):      # la segunda pasada cubre un arranque en curso
            if self._process and self._process.poll() is None:
                self._process.kill()
            self._thread.join(timeout=2)
