from ultralytics import YOLO
import numpy as np


class ObjectDetector:
  def __init__(self, model_path, classes, device='mps'):
    self.model = YOLO(model_path)
    self.classes = classes
    self.device = device

  def detect(self, frame):
    results = self.model(frame, device=self.device, stream=True)
    detections = np.empty((0, 5))

    for r in results:
      boxes = r.boxes
      for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cls = int(box.cls[0])
        conf = box.conf[0].cpu()

        if conf >= 0.5:
          arr = np.array([x1, y1, x2, y2, conf])
          detections = np.vstack((detections, arr))
                
    return detections