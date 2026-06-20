#!/usr/bin/env python3
"""
Test the trained YOLOv11 model with camera detection
"""

import cv2
import os

def test_camera_with_model():
    print("🎥 Testing trained YOLOv11 model with camera...")
    
    # Check if trained model exists
    model_path = "runs/detect/train_yolov112/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"❌ Trained model not found at {model_path}")
        return
    
    print(f"✅ Found trained model: {model_path}")
    
    try:
        # Import ultralytics
        from ultralytics import YOLO
        print("✅ Ultralytics imported successfully!")
        
        # Load the trained model
        print("📥 Loading trained model...")
        model = YOLO(model_path)
        print("✅ Trained model loaded successfully!")
        
        # Initialize camera
        print("📷 Initializing camera...")
        cap = cv2.VideoCapture(1)  # Use camera 1 (external webcam)
        
        if not cap.isOpened():
            print("❌ Could not open camera 1, trying camera 0...")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("❌ Could not open any camera!")
                return
        
        print("✅ Camera opened successfully!")
        print("🎯 Starting real-time detection...")
        print("Press 'q' to quit, 's' to save screenshot")
        
        while True:
            # Read frame from camera
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read from camera")
                break
            
            # Run detection
            results = model(frame, conf=0.3)  # Confidence threshold 0.3
            
            # Draw results on frame
            annotated_frame = results[0].plot()
            
            # Add info text
            cv2.putText(annotated_frame, "YOLOv11 PCB Detection - Press 'q' to quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Count detections
            detections = len(results[0].boxes) if results[0].boxes is not None else 0
            cv2.putText(annotated_frame, f"Detections: {detections}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('YOLOv11 PCB Component Detection', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("👋 Quitting detection...")
                break
            elif key == ord('s'):
                # Save screenshot
                filename = f"detection_screenshot_{len(os.listdir('.'))}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"📸 Screenshot saved: {filename}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Camera detection completed!")
        
    except ImportError as e:
        print(f"❌ Failed to import ultralytics: {e}")
        print("🔄 Trying to install ultralytics...")
        try:
            import subprocess
            subprocess.run([
                "C:\\Users\\vrira\\AppData\\Local\\Programs\\Python\\Python313\\python.exe", 
                "-m", "pip", "install", "ultralytics>=8.0.0"
            ], check=True)
            print("✅ Ultralytics installed! Please run the script again.")
        except Exception as e2:
            print(f"❌ Failed to install ultralytics: {e2}")
            
    except Exception as e:
        print(f"❌ Camera detection failed: {e}")

if __name__ == "__main__":
    test_camera_with_model()
