import cv2 as cv
from utils.detect import ObjectDetector
from utils.tracker import ObjectTracker
from utils.zone import Zone
from utils.detect_violations import ViolationDetector

class VideoProcessor:
  def __init__(self, video_path, detector: ObjectDetector, tracker: ObjectTracker, zones):
    self.cap = cv.VideoCapture(video_path)
    self.detector = detector
    self.tracker = tracker
    self.zones = zones

  def process(self):
    while True:
      ret, frame = self.cap.read()
      if not ret:
        break

      detections = self.detector.detect(frame)
      tracked_objects = self.tracker.update(detections)

      # Detect violations
      violations = ViolationDetector.detect_violations(self.tracker.vehicle_zones)

      # Display results
      self.display_results(frame, tracked_objects, violations)
      cv.imshow("Processed Video", frame)

      if cv.waitKey(25) & 0xFF == ord('q'):
        break

    self.cap.release()
    cv.destroyAllWindows()

  def display_results(self, frame, tracked_objects, violations):
    for res in tracked_objects:
      x1, y1, x2, y2, obj_id = map(int, res)
      cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
      cv.putText(frame, f"ID:{obj_id}", (x2, y1 + 5), cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 255))

        # Highlight violations
      if obj_id in violations:
          cv.putText(frame, violations[obj_id], (x1, y1 - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # Draw zones
    for zone in self.zones:
        zone.draw(frame)

