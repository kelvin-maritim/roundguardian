from sort.sort import Sort

class ObjectTracker:
  def __init__(self, zones, max_age=200, min_hits=3, iou_threshold=0.03):
    self.tracker = Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)
    self.zones = zones
    self.vehicle_zones = {}

  def update(self, detections):
    tracked_objects = self.tracker.update(detections)
    for obj in tracked_objects:
      obj_id = int(obj[4])
      bbox = obj[:4]

      # Update zone traversal sequence
      for zone in self.zones:
        if zone.contains(bbox):
          if obj_id not in self.vehicle_zones:
            self.vehicle_zones[obj_id] = []
          if zone.zone_id not in self.vehicle_zones[obj_id]:
            self.vehicle_zones[obj_id].append(zone.zone_id)
    return tracked_objects
