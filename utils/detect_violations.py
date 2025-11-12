from utils.violations import VIOLATION_DICTIONARY

class ViolationDetector:
    @staticmethod
    def detect_violations(vehicle_zones):
        violations = {}
        for obj_id, zones in vehicle_zones.items():
            zone_sequence = ",".join(map(str, zones))
            if zone_sequence in VIOLATION_DICTIONARY:
                violations[obj_id] = VIOLATION_DICTIONARY[zone_sequence]
        return violations
