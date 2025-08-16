from ultralytics import YOLO, YOLOWorld
import cv2
import numpy as np
import supervision as sv
import csv

cv2.startWindowThread()


#model_custom = YOLO('/Users/hannaasfaw/runs/detect/train4/weights/best.pt')
model_custom2 = YOLO("/Users/hannaasfaw/runs/detect/toys_model_v122/weights/best.pt")
model_world = YOLOWorld('yolov8m-world.pt')
model_world.set_classes(["pink circle dot"])

cap = cv2.VideoCapture("/Users/hannaasfaw/Documents/Portfolio/Alex.mov")
w, h, fps = (int(cap.get(x)) for x in (
    cv2.CAP_PROP_FRAME_WIDTH,
    cv2.CAP_PROP_FRAME_HEIGHT,
    cv2.CAP_PROP_FPS
))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
from ultralytics import YOLO, YOLOWorld
import cv2
import numpy as np
import supervision as sv
import csv


cv2.startWindowThread()


model_custom = YOLO('/Users/hannaasfaw/runs/detect/train4/weights/best.pt')
model_custom2 = YOLO("/Users/hannaasfaw/runs/detect/teddybear_model7/weights/best.pt")
model_world = YOLOWorld('yolov8m-world.pt')
model_world.set_classes(["pink circle dot"])


cap = cv2.VideoCapture("/Users/hannaasfaw/Documents/Portfolio/Alex.mov")
w, h, fps = (int(cap.get(x)) for x in (
    cv2.CAP_PROP_FRAME_WIDTH,
    cv2.CAP_PROP_FRAME_HEIGHT,
    cv2.CAP_PROP_FPS
))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

start_time_seconds = 8 * 60
start_frame = int(start_time_seconds * fps)

if start_frame >= total_frames:
    print(f"⚠️  Video is too short! Only {total_frames / fps:.2f} seconds long.")
    start_frame = 0  # fallback to beginning

cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
frame_idx = start_frame

out = cv2.VideoWriter('output_dual_model.avi', cv2.VideoWriter_fourcc(*'MJPG'), fps, (w, h))

y_limit = int(h * 0.8)
x_limit = int(w * 0.2)


def sharpen_image(img):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)

def smooth_detections(current, prev):
    if len(current.xyxy) == 0 and prev:
        return prev[-1]
    prev.append(current)
    if len(prev) > 5:
        prev.pop(0)
    return current

def filter_detections(detections):
    filtered = sv.Detections.empty()
    for i in range(len(detections.xyxy)):
        x1, y1, x2, y2 = detections.xyxy[i]
        if y2 < y_limit:
            filtered.xyxy = np.append(filtered.xyxy, [detections.xyxy[i]], axis=0) if filtered.xyxy.size else np.array([detections.xyxy[i]])
            filtered.confidence = np.append(filtered.confidence, [detections.confidence[i]])
            filtered.class_id = np.append(filtered.class_id, [detections.class_id[i]])
    return filtered if len(filtered.xyxy) else sv.Detections.empty()

def boxes_overlap(box1, box2):
    xA, yA = max(box1[0], box2[0]), max(box1[1], box2[1])
    xB, yB = min(box1[2], box2[2]), min(box1[3], box2[3])
    return (xA < xB) and (yA < yB)


pink_class_id_custom = 0
pink_class_id_world = 999
overlap_active = False
overlap_start_time = None
overlap_object = None
overlap_events = []
previous_detections = []

bounding_box_annotator = sv.BoxAnnotator()


while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        print(f"[INFO] End of video at frame {frame_idx}")
        break

    frame_idx += 1
    timestamp = frame_idx / fps
    print(f"[INFO] Frame {frame_idx} at {timestamp:.2f}s")

    img = sharpen_image(img)
    img = cv2.convertScaleAbs(img, alpha=1.1, beta=10)


    results = model_custom.predict(img, conf=0.15, iou=0.6, agnostic_nms=True, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)
    detections = filter_detections(detections)
    detections = smooth_detections(detections, previous_detections)

    pink_detected = any(cls == pink_class_id_custom for cls in detections.class_id)

    if not pink_detected:
        world_results = model_world.predict(img, conf=0.15, verbose=False)[0]
        world_dets = sv.Detections.from_ultralytics(world_results)
        for i in range(len(world_dets.xyxy)):
            if world_dets.class_id[i] == 0:
                detections.xyxy = np.append(detections.xyxy, [world_dets.xyxy[i]], axis=0)
                detections.confidence = np.append(detections.confidence, [world_dets.confidence[i]])
                detections.class_id = np.append(detections.class_id, [pink_class_id_world])


    overlap_detected = False
    overlapping_object_name = None

    for i in range(len(detections.xyxy)):
        class_id_i = int(detections.class_id[i])
        box_i = detections.xyxy[i]

        if class_id_i in [pink_class_id_custom, pink_class_id_world]:
            for j in range(len(detections.xyxy)):
                if i == j:
                    continue
                class_id_j = int(detections.class_id[j])
                if class_id_j in [pink_class_id_custom, pink_class_id_world]:
                    continue
                box_j = detections.xyxy[j]
                if boxes_overlap(box_i, box_j):
                    overlap_detected = True
                    overlapping_object_name = (
                        model_custom.model.names[class_id_j]
                        if class_id_j in model_custom.model.names
                        else model_world.names[class_id_j]
                    )
                    x1, y1, x2, y2 = box_i.astype(int)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    break


    if overlap_detected:
        display_text = f"Overlap with {overlapping_object_name}!"
        cv2.putText(img, display_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        if not overlap_active:
            overlap_start_time = timestamp
            overlap_object = overlapping_object_name
            overlap_active = True
            print(f"🔴 Overlap with {overlap_object} started at {timestamp:.2f}s")
    else:
        if overlap_active:
            overlap_end_time = timestamp
            overlap_events.append((overlap_start_time, overlap_end_time, overlap_object))
            print(f"🟢 Overlap ended at {timestamp:.2f}s (Duration: {overlap_end_time - overlap_start_time:.2f}s)")
            overlap_active = False

    annotated_frame = bounding_box_annotator.annotate(scene=img.copy(), detections=detections)

    for i in range(len(detections.xyxy)):
        x1, y1, x2, y2 = detections.xyxy[i].astype(int)
        class_id = int(detections.class_id[i])
        label = (
            model_custom.model.names[class_id]
            if class_id in model_custom.model.names
            else model_world.names[0]
        )
        color = (0, 255, 0) if class_id != pink_class_id_world else (255, 0, 255)
        cv2.putText(annotated_frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.line(annotated_frame, (0, y_limit), (w, y_limit), (0, 0, 255), 2)
    cv2.line(annotated_frame, (x_limit, 0), (x_limit, h), (0, 0, 255), 2)

    out.write(annotated_frame)
    cv2.imshow("Detection with Overlap Logging", annotated_frame)


    if cv2.waitKey(30) & 0xFF == ord('q'):
        break


cap.release()
out.release()
cv2.destroyAllWindows()

with open("overlap_events.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Start Time (s)", "End Time (s)", "Duration (s)", "Overlapped Object"])
    for start, end, obj in overlap_events:
        writer.writerow([f"{start:.2f}", f"{end:.2f}", f"{end - start:.2f}", obj])
print("✅ Overlap events with object names saved to overlap_events.csv")


start_time_seconds = 8 * 60
start_frame = int(start_time_seconds * fps)

if start_frame >= total_frames:
    print(f"⚠️  Video is too short! Only {total_frames / fps:.2f} seconds long.")
    start_frame = 0  # fallback to beginning

cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
frame_idx = start_frame

out = cv2.VideoWriter('output_dual_model.avi', cv2.VideoWriter_fourcc(*'MJPG'), fps, (w, h))


y_limit = int(h * 0.8)
x_limit = int(w * 0.2)

# === Utility functions ===
def sharpen_image(img):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)

def smooth_detections(current, prev):
    if len(current.xyxy) == 0 and prev:
        return prev[-1]
    prev.append(current)
    if len(prev) > 5:
        prev.pop(0)
    return current

def filter_detections(detections):
    filtered = sv.Detections.empty()
    for i in range(len(detections.xyxy)):
        x1, y1, x2, y2 = detections.xyxy[i]
        if y2 < y_limit:
            filtered.xyxy = np.append(filtered.xyxy, [detections.xyxy[i]], axis=0) if filtered.xyxy.size else np.array([detections.xyxy[i]])
            filtered.confidence = np.append(filtered.confidence, [detections.confidence[i]])
            filtered.class_id = np.append(filtered.class_id, [detections.class_id[i]])
    return filtered if len(filtered.xyxy) else sv.Detections.empty()

def boxes_overlap(box1, box2):
    xA, yA = max(box1[0], box2[0]), max(box1[1], box2[1])
    xB, yB = min(box1[2], box2[2]), min(box1[3], box2[3])
    return (xA < xB) and (yA < yB)


pink_class_id_custom = 0
pink_class_id_world = 999
overlap_active = False
overlap_start_time = None
overlap_object = None
overlap_events = []
previous_detections = []

bounding_box_annotator = sv.BoxAnnotator()


while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        print(f"[INFO] End of video at frame {frame_idx}")
        break

    frame_idx += 1
    timestamp = frame_idx / fps
    print(f"[INFO] Frame {frame_idx} at {timestamp:.2f}s")

    img = sharpen_image(img)
    img = cv2.convertScaleAbs(img, alpha=1.1, beta=10)


    results = model_custom.predict(img, conf=0.15, iou=0.6, agnostic_nms=True, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)
    detections = filter_detections(detections)
    detections = smooth_detections(detections, previous_detections)

    pink_detected = any(cls == pink_class_id_custom for cls in detections.class_id)

    if not pink_detected:
        world_results = model_world.predict(img, conf=0.15, verbose=False)[0]
        world_dets = sv.Detections.from_ultralytics(world_results)
        for i in range(len(world_dets.xyxy)):
            if world_dets.class_id[i] == 0:
                detections.xyxy = np.append(detections.xyxy, [world_dets.xyxy[i]], axis=0)
                detections.confidence = np.append(detections.confidence, [world_dets.confidence[i]])
                detections.class_id = np.append(detections.class_id, [pink_class_id_world])

    overlap_detected = False
    overlapping_object_name = None

    for i in range(len(detections.xyxy)):
        class_id_i = int(detections.class_id[i])
        box_i = detections.xyxy[i]

        if class_id_i in [pink_class_id_custom, pink_class_id_world]:
            for j in range(len(detections.xyxy)):
                if i == j:
                    continue
                class_id_j = int(detections.class_id[j])
                if class_id_j in [pink_class_id_custom, pink_class_id_world]:
                    continue
                box_j = detections.xyxy[j]
                if boxes_overlap(box_i, box_j):
                    overlap_detected = True
                    overlapping_object_name = (
                        model_custom.model.names[class_id_j]
                        if class_id_j in model_custom.model.names
                        else model_world.names[class_id_j]
                    )
                    x1, y1, x2, y2 = box_i.astype(int)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    break


    if overlap_detected:
        display_text = f"Overlap with {overlapping_object_name}!"
        cv2.putText(img, display_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        if not overlap_active:
            overlap_start_time = timestamp
            overlap_object = overlapping_object_name
            overlap_active = True
            print(f"🔴 Overlap with {overlap_object} started at {timestamp:.2f}s")
    else:
        if overlap_active:
            overlap_end_time = timestamp
            overlap_events.append((overlap_start_time, overlap_end_time, overlap_object))
            print(f"🟢 Overlap ended at {timestamp:.2f}s (Duration: {overlap_end_time - overlap_start_time:.2f}s)")
            overlap_active = False


    annotated_frame = bounding_box_annotator.annotate(scene=img.copy(), detections=detections)

    for i in range(len(detections.xyxy)):
        x1, y1, x2, y2 = detections.xyxy[i].astype(int)
        class_id = int(detections.class_id[i])
        label = (
            model_custom.model.names[class_id]
            if class_id in model_custom.model.names
            else model_world.names[0]
        )
        color = (0, 255, 0) if class_id != pink_class_id_world else (255, 0, 255)
        cv2.putText(annotated_frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.line(annotated_frame, (0, y_limit), (w, y_limit), (0, 0, 255), 2)
    cv2.line(annotated_frame, (x_limit, 0), (x_limit, h), (0, 0, 255), 2)

    out.write(annotated_frame)
    cv2.imshow("Detection with Overlap Logging", annotated_frame)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# === Export overlaps ===
with open("overlap_events.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Start Time (s)", "End Time (s)", "Duration (s)", "Overlapped Object"])
    for start, end, obj in overlap_events:
        writer.writerow([f"{start:.2f}", f"{end:.2f}", f"{end - start:.2f}", obj])
print("✅ Overlap events with object names saved to overlap_events.csv")
