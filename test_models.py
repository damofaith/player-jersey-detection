import cv2
from ultralytics import YOLO

# ==== CONFIG ====
DETECT_MODEL = "models/yolo11n.pt"
CLS_MODEL = "models/best_cls.pt"
VIDEO_PATH = "Game.mp4"
OUTPUT_PATH = "output_person_cls.avi"
CONF_THRESH = 0.80

# ==== LOAD MODELS ====
detector = YOLO(DETECT_MODEL)
classifier = YOLO(CLS_MODEL)

# ==== VIDEO INPUT / OUTPUT ====
cap = cv2.VideoCapture(VIDEO_PATH)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"XVID"), fps, (w, h))

# FullHD 1920x1080
screen_w, screen_h = 1920, 1080


cv2.namedWindow("Result", cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    
    dets = detector.predict(frame, conf=CONF_THRESH, imgsz=1280, verbose=False)

    for d in dets:
        for box in d.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_crop = frame[y1:y2, x1:x2]

            if person_crop.size > 0:
                cls_result = classifier.predict(person_crop, imgsz=224, verbose=False)[0]
                probs = cls_result.probs
                cls_id = int(probs.top1)
                score = float(probs.top1conf)
                label = f"{classifier.names[cls_id]} ({score:.2f})"

                # box + label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    
    scale = min(screen_w / w, screen_h / h) 
    new_w, new_h = int(w * scale), int(h * scale)
    show_frame = cv2.resize(frame, (new_w, new_h))
    cv2.imshow("Result", show_frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("✅ Done! Video saved at:", OUTPUT_PATH)
