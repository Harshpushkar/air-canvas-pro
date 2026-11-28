"""Download the optional offline recognition models into the application directory."""
from pathlib import Path
from urllib.request import urlretrieve

root = Path(__file__).resolve().parent / "air_canvas/assets/models"
files = {
    "held-coco.onnx": "https://huggingface.co/onnx-community/yolov10n/resolve/main/onnx/model.onnx",
    "mobilenet.onnx": "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx",
    "clip/vision_model_quantized.onnx": "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx",
}
for name in ("config.json", "tokenizer.json", "model.bin", "vocabulary.txt"):
    files["whisper-base/" + name] = "https://huggingface.co/Systran/faster-whisper-base/resolve/main/" + name

if __name__ == "__main__":
    for name, url in files.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file():
            print("Downloading", name, flush=True)
            temporary = dest.with_suffix(dest.suffix + ".part")
            urlretrieve(url, temporary)
            temporary.replace(dest)
