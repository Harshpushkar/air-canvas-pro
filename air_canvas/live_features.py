"""Local speech captions and hand-centred object classification."""
from pathlib import Path
from queue import Queue, Empty, Full
from threading import Event, Thread
from collections import deque
import os
import logging
import time

import cv2
import numpy as np
import sounddevice as sd
from PIL import Image, ImageDraw, ImageFont

MODELS = Path(__file__).parent / "assets" / "models"


class LiveFeatures:
    def __init__(self):
        from air_canvas.gemini import Gemini, load_key
        key = load_key()
        self.gemini = Gemini(key) if key else None
        self.stop = Event()
        self.crops = Queue(maxsize=1)
        self.last_sample = 0
        self.generation = 0
        self.hand_visible = False
        self.last_hand = None
        self.last_seen = 0.0
        self.scan_requested = False
        self.object_status = "Object: show item or press O to scan center"
        self.object_result = None
        self.object_error = ""
        self.caption = ("Loading subtitles...", float("inf"))
        self.font = ImageFont.truetype(str(MODELS.parent / "subtitles.ttf"), 28)
        self.caption_cache = None
        self.mics = []
        self.language_index = 0
        self.languages = ((None, "Auto"), ("hi", "Hindi"), ("en", "English"))
        self.detecting = Event()
        self.mic_choice = 0
        self.mic_name = ""
        self.level = 0.0
        self.threads = []

    def start(self):
        for worker in (self.objects, self.subtitles):
            thread = Thread(target=worker, daemon=True)
            thread.start()
            self.threads.append(thread)

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=2)

    def objects(self):
        try:
            from air_canvas.held_detector import HeldDetector
            detector = self.gemini or HeldDetector(MODELS, os.environ.get("AIRCANVAS_CLIP_MODEL", MODELS/"clip" if (MODELS/"clip").is_dir() else "D:/AirCanvas-Models/clip"))
            fallback = None
            previous = None
            while not self.stop.is_set():
                try:
                    generation, center, origin, crop, points = self.crops.get(timeout=0.15)
                except Empty:
                    continue
                self.detecting.set()
                self.object_status = 'Identifying object...'
                local = [(x-origin[0],y-origin[1]) for x,y in points]
                try:
                    prediction = detector.detect(crop,local)
                    self.object_error = ""
                except Exception as error:
                    if not self.gemini:
                        raise
                    logging.warning("Gemini object request failed (%s)", type(error).__name__)
                    self.object_error = "Using local object recognition"
                    if fallback is None:
                        fallback = HeldDetector(MODELS, os.environ.get("AIRCANVAS_CLIP_MODEL", MODELS/"clip" if (MODELS/"clip").is_dir() else "D:/AirCanvas-Models/clip"))
                    prediction = fallback.detect(crop,local)
                best = None
                if prediction:
                    label,box = prediction
                    if self.gemini or previous == (generation,label):
                        best = (label,tuple(np.array(box)+[*origin,*origin]))
                    previous = (generation,label)
                else:
                    previous = None
                self.object_result = (generation,time.monotonic(),center,best)
                self.object_status = label if prediction else 'No clear object - center item and press O'
                self.detecting.clear()
        except Exception:
            logging.exception("Object recognition startup or inference failed")
            self.object_error = "Object recognition unavailable"

    def sample_hand(self, frame, hand):
        now = time.monotonic()
        manual = self.scan_requested
        if hand is not None:
            self.last_hand, self.last_seen = hand, now
            self.hand_visible = True
        elif self.hand_visible and now-self.last_seen > 5:
            self.hand_visible = False
            self.generation += 1
            self.last_hand = None
        if self.detecting.is_set() or self.crops.full():
            return
        if not manual and now-self.last_sample < (3 if self.gemini else .55):
            return
        if manual:
            self.scan_requested = False
            h,w = frame.shape[:2]
            size = min(h,w)*3//4
            x,y = (w-size)//2,(h-size)//2
            center = (w//2,h//2)
            points = [(x+size*i//4,y+size*j//4) for i in (1,2,3) for j in (1,2,3)]
            self.crops.put_nowait((self.generation,None,(x,y),frame[y:y+size,x:x+size].copy(),points))
            self.last_sample = now
            return
        hand = hand or self.last_hand
        if hand is None:
            return
        pts = np.array(hand.landmarks)
        center = (pts.min(axis=0) + pts.max(axis=0)) // 2
        radius = max(64, int(np.ptp(pts, axis=0).max() * 1.15))
        x, y = center
        h, w = frame.shape[:2]
        crop = frame[max(0,y-radius):min(h,y+radius), max(0,x-radius):min(w,x+radius)]
        if crop.size:
            self.crops.put_nowait((self.generation, hand.palm_center,
                                  (max(0,x-radius),max(0,y-radius)), crop.copy(), [hand.landmarks[i] for i in (4,6,8,10,12,14,16,18,20)] + [hand.palm_center]))
            self.last_sample = now

    def _local_speech_model(self):
        from faster_whisper import WhisperModel
        folder = Path(os.environ.get("AIRCANVAS_SPEECH_MODEL", "D:/AirCanvas-Models/whisper-small"))
        if not (folder / "model.bin").is_file():
            folder = MODELS / "whisper-base"
        return WhisperModel(str(folder), device="cpu",
                             compute_type="int8", cpu_threads=2)

    def subtitles(self):
        try:
            model = None
            if not self.gemini:
                model = self._local_speech_model()
            chunks = Queue(maxsize=90)

            def receive(data, frames, timing, status):
                try:
                    chunks.put_nowait(data[:, 0].copy())
                except Full:
                    pass

            # Compare actual input energy. Virtual webcams may expose a silent mic.
            candidates = []
            devices = sd.query_devices()
            host = devices[int(sd.default.device[0])]["hostapi"]
            for index, info in enumerate(devices):
                if info["hostapi"] != host or not info["max_input_channels"] or "Mapper" in info["name"]:
                    continue
                try:
                    probe = sd.rec(6400, samplerate=16000, channels=1, device=index, blocking=True)
                    energy = float(np.sqrt(np.mean(probe ** 2)))
                    candidates.append((energy, index))
                except sd.PortAudioError:
                    continue
            if not candidates:
                raise RuntimeError("No available input microphone")
            candidates.sort(reverse=True)
            self.mics = [index for _, index in candidates]
            while not self.stop.is_set():
                index = self.mics[self.mic_choice % len(self.mics)]
                self.mic_name = devices[index]["name"]
                with sd.InputStream(device=index, channels=1, samplerate=16000, blocksize=1600,
                                    dtype="float32", callback=receive):
                    logging.info("Subtitle microphone ready: %s", self.mic_name)
                    self.listen(model, chunks, self.mic_choice)
                while not chunks.empty():
                    chunks.get_nowait()
        except Exception:
            logging.exception("Microphone or subtitle model failed")
            self.caption = ("Subtitles unavailable - check microphone or model", float("inf"))

    def listen(self, model, chunks, choice):
        phrase = []
        preroll = deque(maxlen=3)
        noise = .0002
        silence = 0
        self.caption = ("", 0)
        while not self.stop.is_set() and self.mic_choice == choice:
            try:
                chunk = chunks.get(timeout=0.2)
            except Empty:
                continue
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            self.level = max(rms, self.level * 0.85)
            voiced = rms > max(.00035, noise * 2.4)
            if not phrase:
                if not voiced:
                    noise = .95*noise + .05*rms
                    preroll.append(chunk)
                    continue
                phrase.extend(preroll)
                preroll.clear()
            phrase.append(chunk)
            silence = 0 if voiced else silence + 1
            if silence < 6 and len(phrase) < 90:
                continue
            audio = np.concatenate(phrase)
            phrase.clear()
            audio *= min(20, 0.85 / max(float(np.abs(audio).max()), 0.001))
            language, _ = self.languages[self.language_index % len(self.languages)]
            if self.gemini:
                try:
                    text = self.gemini.transcript(audio,language)
                except Exception:
                    if model is None:
                        model = self._local_speech_model()
                    text = None
            else:
                text = None
            if text is None:
                segments, _ = model.transcribe(audio, language=language, beam_size=3, vad_filter=True,
                                               condition_on_previous_text=False)
                text = " ".join(s.text.strip() for s in segments).strip()
            if text:
                self.caption = (text, time.monotonic() + 6)

    def draw(self, frame, hand):
        now = time.monotonic()
        result = self.object_result
        if result and (result[2] is None or result[0] == self.generation) and now-result[1] < (5 if self.gemini else 1.5) and result[3]:
            label, (x1,y1,x2,y2) = result[3]
            dx = hand.palm_center[0] - result[2][0] if hand and result[2] else 0
            dy = hand.palm_center[1] - result[2][1] if hand and result[2] else 0
            if abs(dx)+abs(dy) < 150:
                x1,x2 = x1+dx,x2+dx
                y1,y2 = y1+dy,y2+dy
                cv2.rectangle(frame,(x1,y1),(x2,y2),(55,215,130),2)
                width = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.65,2)[0][0]+12
                x = max(0,min(frame.shape[1]-width,(x1+x2-width)//2))
                y = max(24,y1-4)
                cv2.rectangle(frame,(x,y-24),(x+width,y),(25,72,44),-1)
                cv2.putText(frame,label,(x+6,y-5),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
        cv2.putText(frame,self.object_status,(18,270),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,245,255),1,cv2.LINE_AA)
        if self.object_error:
            cv2.putText(frame, self.object_error, (18,245), cv2.FONT_HERSHEY_SIMPLEX,.6,(120,200,255),1)
        text, expiry = self.caption
        if now > expiry:
            language = self.languages[self.language_index % len(self.languages)][1]
            text = f"{language}  |  L: language  |  {self.mic_name}  |  M: mic"
            cv2.rectangle(frame,(22,frame.shape[0]-76),(23+min(240,int(self.level*8000)),frame.shape[0]-71),(60,230,140),-1)
        width = frame.shape[1]
        key = (text, width)
        if not self.caption_cache or self.caption_cache[0] != key:
            lines = [""]
            for word in text.split():
                joined = (lines[-1]+" "+word).strip()
                if lines[-1] and self.font.getlength(joined) > width-100:
                    lines.append(word)
                else:
                    lines[-1] = joined
            lines = lines[-3:]
            image = Image.new("RGB", (width-40, 44*len(lines)+12), (20,18,18))
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((0,0,image.width-1,image.height-1),radius=12,outline=(98,80,61),width=1)
            for i, line in enumerate(lines):
                draw.text((image.width//2, 6+i*44), line, font=self.font, fill="white", anchor="mt")
            self.caption_cache = (key, np.asarray(image))
        panel = self.caption_cache[1]
        frame[-panel.shape[0]-10:-10,20:-20] = panel
