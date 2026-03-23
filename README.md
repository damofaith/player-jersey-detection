## About

**Player Jersey Detection** is a computer vision system that detects players on a football pitch and classifies their jersey numbers in real time from video footage.

The system uses a two-stage YOLO pipeline:

1. **Detection** — a YOLO model detects all persons on the pitch from each video frame, drawing bounding boxes around every player, referee, and staff member visible in the footage.
2. **Classification** — a second YOLO model classifies the jersey number of each detected person, assigning a number label and confidence score to each bounding box.

The output is an annotated video where every detected player is tracked with their jersey number and confidence score displayed above their bounding box, as shown in the sample output above.

---

## Use Cases

- Automated player tracking and identification during matches
- Performance analysis by linking jersey numbers to player statistics
- Broadcast and coaching tools for real-time player labeling
- Dataset generation for sports analytics research

---

## Tech Stack

- **YOLOv8** — object detection and classification
- **OpenCV** — video reading, frame processing, and output writing
- **Python 3.10**
