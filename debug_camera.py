#!/usr/bin/env python3
"""
Debug Camera Detection - No Filtering
"""

import cv2
from ultralytics import YOLO

# Load your trained model
model = YOLO('runs/detect/train_yolov112/weights/best.pt')

# Open camera
cap = cv2.VideoCapture(1)

print("🎥 Debug Camera Detection - No Filtering")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run detection with very low confidence to see everything
    results = model(frame, conf=0.01)  # Very low confidence
    
    # Draw ALL detections without any filtering
    annotated_frame = frame.copy()
    result = results[0]
    boxes = result.boxes
    detected_count = 0
    
    if boxes is not None:
        print(f"Found {len(boxes)} total detections")
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names.get(cls, str(cls))
            
            # Calculate box dimensions
            box_width = x2 - x1
            box_height = y2 - y1
            frame_width, frame_height = frame.shape[1], frame.shape[0]
            
            print(f"Detection {i+1}: {class_name} {conf*100:.1f}% - Size: {box_width}x{box_height} - Frame: {frame_width}x{frame_height}")
            
            detected_count += 1
            
            # Draw box with different colors
            colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
            color = colors[cls % len(colors)]
            
            # Draw box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name} {conf*100:.0f}%"
            cv2.putText(annotated_frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    else:
        print("No detections found")
    
    # Add info text
    cv2.putText(annotated_frame, f"Total Detections: {detected_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(annotated_frame, "Debug Mode - No Filtering", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # Show frame
    cv2.imshow("Debug Camera Detection", annotated_frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Debug detection stopped")
