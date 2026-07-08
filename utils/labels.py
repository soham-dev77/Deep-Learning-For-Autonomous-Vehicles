from __future__ import annotations

GTSRB_CLASSES = [
    "speed limit 20",
    "speed limit 30",
    "speed limit 50",
    "speed limit 60",
    "speed limit 70",
    "speed limit 80",
    "end speed limit 80",
    "speed limit 100",
    "speed limit 120",
    "no passing",
    "no passing trucks",
    "right of way",
    "priority road",
    "yield",
    "stop",
    "no vehicles",
    "trucks prohibited",
    "no entry",
    "general caution",
    "dangerous curve left",
    "dangerous curve right",
    "double curve",
    "bumpy road",
    "slippery road",
    "road narrows",
    "road work",
    "traffic signals",
    "pedestrians",
    "children crossing",
    "bicycles crossing",
    "beware ice/snow",
    "wild animals crossing",
    "end restrictions",
    "turn right ahead",
    "turn left ahead",
    "ahead only",
    "go straight or right",
    "go straight or left",
    "keep right",
    "keep left",
    "roundabout mandatory",
    "end no passing",
    "end no passing trucks",
]

SIGN_ACTIONS = {
    "stop": "STOP",
    "yield": "YIELD",
    "speed limit 20": "SPEED_LIMIT_20",
    "speed limit 30": "SPEED_LIMIT_30",
    "speed limit 50": "SPEED_LIMIT_50",
    "speed limit 60": "SPEED_LIMIT_60",
    "speed limit 70": "SPEED_LIMIT_70",
    "speed limit 80": "SPEED_LIMIT_80",
    "speed limit 100": "SPEED_LIMIT_100",
    "speed limit 120": "SPEED_LIMIT_120",
    "no entry": "NO_ENTRY",
    "pedestrians": "PEDESTRIAN_CROSSING",
    "road work": "ROAD_WORK",
    "traffic signals": "TRAFFIC_SIGNAL_AHEAD",
}

COCO_RISK_LABELS = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "stop sign",
}

KITTI_RISK_LABELS = {
    "pedestrian",
    "person_sitting",
    "cyclist",
    "car",
    "van",
    "truck",
    "tram",
}


def normalize_label(label: str) -> str:
    return label.lower().replace("-", "_").replace(" ", "_")

