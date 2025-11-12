import numpy as np
import cv2

class Zone:
  def __init__(self, id,  coordinates):
    self.zone_id = id
    self.points = coordinates

  def draw(self, frame):
    points = np.array(self.points, dtype=np.int32).reshape((-1, 1, 2))  # Ensure correct shape
    cv2.polylines(frame, [points], isClosed=True, color=(0, 0, 255), thickness=2)

  def contains(self, bbox):
    x1, y1, x2, y2 = bbox
    box_points = np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], dtype=np.float32)
    zone_poly = np.array(self.points, dtype=np.float32)  # Ensure points are a NumPy array
    zone_hull = cv2.convexHull(zone_poly)  # Generate convex hull

    return any(cv2.pointPolygonTest(zone_hull, (np.float32(pt[0]), np.float32(pt[1])), False) >= 0 for pt in box_points)