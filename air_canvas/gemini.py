"""Gemini recognition for short microphone clips and cropped hand images."""
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

import cv2
import numpy as np


def load_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    credential = Path(__file__).resolve().parents[2] / "gemini.dpapi"
    if not credential.exists():
        return None
    command = ("$s=ConvertTo-SecureString (Get-Content -LiteralPath "
               "$env:AIRCANVAS_CREDENTIAL -Raw).Trim();"
               "[Console]::Write([Net.NetworkCredential]::new('',$s).Password)")
    return subprocess.check_output(
        ["powershell","-NoProfile","-NonInteractive","-Command",command],
        env={**os.environ,"AIRCANVAS_CREDENTIAL":str(credential)},
        stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW, text=True, timeout=10).strip()


class Gemini:
    def __init__(self,key):
        self.key = key
        self.retry_at = 0

    def request(self, prompt, mime, data):
        if time.monotonic() < self.retry_at:
            raise RuntimeError("Gemini rate limit")
        model = os.getenv("AIRCANVAS_GEMINI_MODEL","gemini-3.1-flash-lite")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        media = {"inlineData":{"mimeType":mime,"data":base64.b64encode(data).decode("ascii")}}
        payload = {"contents":[{"parts":[{"text":prompt},media]}],
                   "generationConfig":{"temperature":0,"responseMimeType":"application/json"}}
        req = Request(url,json.dumps(payload).encode(),{"Content-Type":"application/json",
                                                      "x-goog-api-key":self.key})
        try:
            with urlopen(req,timeout=15) as response:
                result = json.load(response)
        except HTTPError as exc:
            if exc.code == 429:
                self.retry_at = time.monotonic()+60
            raise RuntimeError(f"Gemini HTTP {exc.code}") from None
        return json.loads(result["candidates"][0]["content"]["parts"][-1]["text"])

    def transcript(self,audio,language):
        stream = io.BytesIO()
        with wave.open(stream,"wb") as writer:
            writer.setparams((1,2,16000,0,"NONE",""))
            writer.writeframes((np.clip(audio,-1,1)*32767).astype("<i2").tobytes())
        prompt = ('Transcribe only audible speech verbatim. Preserve Hindi/English code-switches, '
                  'use Devanagari for Hindi and Latin script for English. Do not translate or '
                  'answer. Return JSON {"text":""} for silence or unintelligible speech. '
                  f'Language hint: {language or "automatic"}.')
        return self.request(prompt,"audio/wav",stream.getvalue())["text"].strip()

    def detect(self,crop,points):
        h,w = crop.shape[:2]
        ok,image = cv2.imencode(".jpg",crop,[cv2.IMWRITE_JPEG_QUALITY,85])
        if not ok:
            return None
        prompt = ('Identify the single foreground object being presented to the camera. Prefer the object held by fingers; the object may hide the hand. '
                  'Read visible packaging when possible. Do not guess an ambiguous item. '
                  'Return JSON {"label":"short English object name","box":[ymin,xmin,ymax,xmax]} '
                  'with tight object-only coordinates normalized to 0..1000. '
                  'Return {"label":null} for an empty hand, plain background or uncertainty.')
        result = self.request(prompt,"image/jpeg",image.tobytes())
        if isinstance(result,list):
            result = next((item for item in result if isinstance(item,dict) and item.get("label")), {})
        label = result.get("label")
        if not isinstance(label,str) or not label.strip():
            return None
        y1,x1,y2,x2 = np.clip(np.array(result["box"],float),0,1000)/1000
        if x1>=x2 or y1>=y2:
            return None
        return label.strip()[:45],(round(x1*w),round(y1*h),round(x2*w),round(y2*h))
