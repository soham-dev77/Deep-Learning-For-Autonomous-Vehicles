# Architecture

```mermaid
flowchart LR
    A["Input Video Frame"] --> B["Lane U-Net"]
    A --> C["YOLOv8 or Faster R-CNN"]
    A --> D["Sign Candidate Crops + GTSRB Classifier"]
    C --> E["Centroid Tracker"]
    E --> F["Trajectory LSTM"]
    B --> G["Decision Engine"]
    C --> G
    D --> G
    F --> G
    G --> H["Annotated Frame"]
    G --> I["Sound Alert"]
    H --> J["Frontend Preview"]
```

## Runtime Behavior

1. Lane U-Net produces a binary lane mask. The lane-geometry helper estimates frame-center offset.
2. The detector returns project-native `Detection` objects with label, score, bbox, and track ID.
3. Traffic-sign recognition uses color-based candidate crops and a trained GTSRB classifier.
4. The centroid tracker builds short histories for moving objects.
5. The LSTM predicts future centers; if no LSTM checkpoint is present, constant velocity is used only as a demo fallback.
6. The decision engine emits `STAY_CENTERED`, steering correction, `SLOW_DOWN_ALERT`, or `STOP`.
7. The frontend dashboard launches the same runtime, streams logs, and previews generated videos.
