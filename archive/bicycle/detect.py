import json
from ultralytics import YOLO

def detect_image(img_path):
    model = YOLO("yolov8n.pt")
    res = model(img_path, verbose=False)[0]
    out = []
    TARGET_CLS_ID = 1
    THRESHOLD = 0.5
    for box in res.boxes:
        cls_id = int(box.cls)
        conf_raw = float(box.conf)
        if cls_id != TARGET_CLS_ID:
            continue
        if conf_raw < THRESHOLD:
            continue
        conf_show = round(conf_raw, 2)
        xyxy = [round(x) for x in box.xyxy[0].tolist()]
        item = {
            "label": "自行车",
            "confidence": conf_show,
            "box": xyxy
        }
        out.append(item)
    return out

if __name__ == "__main__":
    result = detect_image("images/bike_yes.jpg")
    print(json.dumps(result, separators=(',', ':'), ensure_ascii=False))
