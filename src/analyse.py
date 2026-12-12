import cv2, json, sys, itertools, math
from datetime import datetime, timedelta
from ultralytics import YOLO

video, zone = sys.argv[1], sys.argv[2]
SEUIL = 1.5        
TAILLE_REF = 1.7   

personnes = YOLO("yolov8n.pt")
masque = YOLO("models/mask.pt")

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
w, h = int(cap.get(3)), int(cap.get(4))
out = cv2.VideoWriter(f"data/annotee_{zone}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
debut = datetime.now().replace(microsecond=0)
ev = open("data/events.jsonl", "a")
n = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = personnes(frame, classes=[0], conf=0.4, verbose=False)[0]
    boxes = r.boxes.xyxy.cpu().numpy()
    pts = [((x1+x2)/2, y2, y2-y1) for x1, y1, x2, y2 in boxes]

    risque, viol = set(), 0
    for (i, a), (j, b) in itertools.combinations(enumerate(pts), 2):
        ppm = ((a[2]+b[2])/2) / TAILLE_REF
        d = math.hypot(a[0]-b[0], a[1]-b[1]) / ppm
        if d < SEUIL:
            viol += 1
            risque.update([i, j])

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        c = (0, 0, 255) if i in risque else (0, 200, 0)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)

    m = masque(frame, conf=0.4, verbose=False)[0]
    cls = m.boxes.cls.cpu().numpy().astype(int)
    no_mask, bad_mask = int((cls == 1).sum()), int((cls == 2).sum())
    for (x1, y1, x2, y2), k in zip(m.boxes.xyxy.cpu().numpy(), cls):
        c = [(0, 200, 0), (0, 0, 255), (0, 165, 255)][k]
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)

    cv2.putText(frame, f"Violations: {viol}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    out.write(frame)

    if n % int(fps) == 0:   # un événement par seconde
        e = {"timestamp": (debut + timedelta(seconds=n/fps)).isoformat(), "zone": zone,
             "persons": len(pts), "no_mask": no_mask, "bad_mask": bad_mask, "violations": viol}
        ev.write(json.dumps(e) + "\n")
    n += 1

cap.release(); out.release(); ev.close()
print("Terminé :", n, "images")