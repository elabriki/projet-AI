from ultralytics import YOLO

model = YOLO("yolov8n.pt")    
r = model("data/test.jpg", classes=[0])
r[0].save("data/resultat.jpg")
print("Personnes détectées :", len(r[0].boxes))