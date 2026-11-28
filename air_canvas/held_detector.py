"""Localize handheld items, then compare the proposed region with visual concepts."""
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort


class HeldDetector:
    def __init__(self, models, clip_folder):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.detector = ort.InferenceSession(str(models/"held-coco.onnx"), options)
        self.encoder = ort.InferenceSession(str(Path(clip_folder)/"vision_model_quantized.onnx"), options)
        with np.load(models/"held-labels.npz") as labels:
            self.names = labels["names"]
            self.vectors = labels["vectors"]
        self.pen_model = cv2.dnn.readNetFromONNX(str(models/"mobilenet.onnx"))
        self.imagenet = (models/"classes.txt").read_text().splitlines()
        self.common = {39:"Bottle",41:"Cup",64:"Mouse",65:"Remote",67:"Phone",
                       73:"Book",76:"Scissors"}

    def classify(self, image):
        # Use padding to retain the full outline of slim or rectangular objects.
        h,w = image.shape[:2]
        scale = 224/max(w,h)
        rw,rh = max(1,round(w*scale)),max(1,round(h*scale))
        patch = np.full((224,224,3),127,np.uint8)
        x,y = (224-rw)//2,(224-rh)//2
        patch[y:y+rh,x:x+rw] = cv2.resize(image,(rw,rh))
        rgb = patch[:,:,::-1].astype(np.float32)/255
        rgb -= (.48145466,.4578275,.40821073)
        rgb /= (.26862954,.26130258,.27577711)
        vec = self.encoder.run(None,{"pixel_values":np.ascontiguousarray(rgb.transpose(2,0,1)[None])})[0][0]
        scores = self.vectors @ (vec/np.linalg.norm(vec))
        first,second = np.argsort(scores)[-2:][::-1]
        return str(self.names[first]),float(scores[first]),float(scores[first]-scores[second])

    def detect(self,crop,points):
        h,w = crop.shape[:2]
        scale = 640/max(w,h)
        rw,rh = max(1,round(w*scale)),max(1,round(h*scale))
        left,top = (640-rw)//2,(640-rh)//2
        image = np.full((640,640,3),114,np.uint8)
        image[top:top+rh,left:left+rw] = cv2.resize(crop,(rw,rh))
        rows = self.detector.run(None,{"images":cv2.dnn.blobFromImage(image,1/255.,swapRB=True)})[0][0]
        candidates = []
        for row in rows:
            name = self.common.get(int(row[5]))
            if not name or row[4] < .32:
                continue
            box = np.rint((row[:4]-[left,top,left,top])/scale).astype(int)
            box = np.clip(box,[0,0,0,0],[w,h,w,h])
            candidates.append((box,name))
        # Small cosmetics and pens are outside the common-object detector's vocabulary.
        # Look for coherent boundaries touching the grip; verify the contents below.
        gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),35,100)
        joined = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours,_ = cv2.findContours(joined,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours,key=cv2.contourArea,reverse=True):
            x,y,bw,bh = cv2.boundingRect(contour)
            if .008*w*h < bw*bh < .8*w*h and min(bw,bh)>5:
                candidates.append(((x,y,x+bw,y+bh),None))
        checked = []
        for box,proposal in candidates:
            x1,y1,x2,y2 = box
            pad = max(4,min(x2-x1,y2-y1)//6)
            if x2<=x1 or y2<=y1 or not any(x1-pad<=x<=x2+pad and y1-pad<=y<=y2+pad for x,y in points):
                continue
            if any(np.max(np.abs(np.asarray(box)-prev))<10 for prev in checked):
                continue
            patch = crop[max(0,y1-pad):min(h,y2+pad),max(0,x1-pad):min(w,x2+pad)]
            label,score,margin = self.classify(patch)
            if label in ("Pen","Marker","Pencil") and max(x2-x1,y2-y1)>2*min(x2-x1,y2-y1):
                rgb = cv2.resize(patch,(224,224))[:,:,::-1].astype(np.float32)/255
                rgb -= (.485,.456,.406)
                rgb /= (.229,.224,.225)
                self.pen_model.setInput(np.ascontiguousarray(rgb.transpose(2,0,1)[None]))
                logits = self.pen_model.forward().ravel()
                probs = np.exp(logits-logits.max())
                if self.imagenet[int(probs.argmax())] in ("ballpoint","fountain pen") and probs.max()/probs.sum()>.45:
                    return "Pen",tuple(box)
            if label!="Unknown" and score>=.22 and margin>=(.008 if label==proposal else .017):
                return label,tuple(box)
            checked.append(np.asarray(box))
            if len(checked)>=3:
                break
        return None
