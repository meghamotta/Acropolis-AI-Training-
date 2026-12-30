# vehicle_counter.py
# Vehicle detection and counting using YOLO + TensorRT + Arduino signal
# Optimized for edge deployment

from ultralytics import YOLO
import supervision as sv
import numpy as np
import cv2
import time
import os
import serial

# ─────────────────────────── CONFIG ───────────────────────────────────────────

video_source = "trafficVideo.mp4"
output_path  = "output.mp4"
model_path   = "yolo11m.pt"

frame_size = (640, 480)
frame_skip = 1

DETECT_CONF = 0.18
DETECT_IOU  = 0.45

HEADLESS     = False
WRITE_OUTPUT = False

# ─────────────────────────── TensorRT CONFIG ──────────────────────────────────

USE_TENSORRT = True           # set True if engine is available
TRT_ENGINE   = "yolo11m.engine"

# ─────────────────────────── ARDUINO CONFIG ───────────────────────────────────

ARDUINO_ENABLED = True
ARDUINO_PORT    = "/dev/ttyACM0"
ARDUINO_BAUD    = 9600

arduino = None

if ARDUINO_ENABLED:
    try:
        arduino = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=2)
        time.sleep(2)
        print(f"[INFO] Arduino connected on {ARDUINO_PORT}")
    except Exception as e:
        print(f"[WARN] Arduino not found: {e}")
        arduino = None

# ─────────────────────────── MODEL LOAD ───────────────────────────────────────

if USE_TENSORRT and os.path.exists(TRT_ENGINE):
    print(f"[INFO] Loading TensorRT engine: {TRT_ENGINE}")
    model = YOLO(TRT_ENGINE, task="detect")
else:
    print(f"[INFO] Loading PyTorch model: {model_path}")
    model = YOLO(model_path)

# ─────────────────────────── CLASS MAP ────────────────────────────────────────

CLASS_NAMES_DICT = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
vehicle_classes = list(CLASS_NAMES_DICT.keys())

# ─────────────────────────── LINE / TRACKER ───────────────────────────────────

LINE_Y     = int(frame_size[1] * 0.63)
LINE_START = sv.Point(0, LINE_Y)
LINE_END   = sv.Point(frame_size[0], LINE_Y)

byte_tracker = sv.ByteTrack(frame_rate=30)
line_counter = sv.LineZone(start=LINE_START, end=LINE_END)

line_zone_annotator = sv.LineZoneAnnotator(
    thickness=2, text_thickness=2, text_scale=1
)
box_annotator = sv.BoxAnnotator(thickness=2)

# ─────────────────────────── PROCESS FRAME ────────────────────────────────────

def process_frame(frame: np.ndarray) -> np.ndarray:

    results = model.predict(
        source=frame,
        imgsz=640,
        conf=DETECT_CONF,
        iou=DETECT_IOU,
        verbose=False,
        classes=vehicle_classes,
    )[0]

    dets = sv.Detections.from_ultralytics(results)
    dets = dets[np.isin(dets.class_id, vehicle_classes)]
    dets = byte_tracker.update_with_detections(dets)

    annotated = box_annotator.annotate(scene=frame.copy(), detections=dets)

    for conf, cls_id, trk_id, box in zip(
        dets.confidence, dets.class_id, dets.tracker_id, dets.xyxy
    ):
        x1, y1, x2, y2 = box.astype(int)
        label = CLASS_NAMES_DICT.get(int(cls_id), "vehicle")
        cv2.putText(
            annotated,
            f"{label} {conf:.2f}",
            (x1, max(y1 - 5, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
        )

    line_counter.trigger(dets)
    annotated = line_zone_annotator.annotate(annotated, line_counter=line_counter)

    cv2.putText(
        annotated,
        f"In:{line_counter.in_count}  Out:{line_counter.out_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )

    return annotated

# ─────────────────────────── MAIN ─────────────────────────────────────────────

def main():

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {video_source}")

    writer = None
    if WRITE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, 30, frame_size)

    fps_list  = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        frame = cv2.resize(frame, frame_size)

        if frame_skip > 1 and frame_idx % frame_skip != 0:
            continue

        t0 = time.perf_counter()

        processed = process_frame(frame)

        elapsed = time.perf_counter() - t0
        fps     = 1.0 / max(elapsed, 1e-6)
        fps_list.append(fps)
        if len(fps_list) > 30:
            fps_list.pop(0)
        avg_fps = sum(fps_list) / len(fps_list)

        cv2.putText(
            processed,
            f"FPS:{avg_fps:.1f}",
            (frame_size[0] - 130, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )

        if writer:
            writer.write(processed)

        if not HEADLESS:
            cv2.imshow("Traffic Counter", processed)
            if cv2.waitKey(1) == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    total_vehicle_count = line_counter.in_count + line_counter.out_count

    print(f"\n[DONE] In:{line_counter.in_count}  Out:{line_counter.out_count}")
    print(f"[DONE] Total vehicles detected : {total_vehicle_count}")

    # Green-time Decision
    if total_vehicle_count <= 10:
        green_time = 7
    elif total_vehicle_count <= 20:
        green_time = 17
    else:
        green_time = 27

    print(f"[TRAFFIC] Green Time = {green_time} sec")

    # Send to Arduino
    if arduino and arduino.is_open:
        try:
            arduino.write(f"{green_time}\n".encode())
            print(f"[SERIAL] Sent green_time: {green_time}")
            time.sleep(1)
            if arduino.in_waiting:
                msg = arduino.readline().decode(errors="replace").strip()
                print(f"[SERIAL] Arduino: {msg}")
        except Exception as e:
            print(f"[ERROR] Serial error: {e}")
        finally:
            arduino.close()
    else:
        print(f"[INFO] Arduino not connected — green_time would be: {green_time}")


if __name__ == "__main__":
    main()