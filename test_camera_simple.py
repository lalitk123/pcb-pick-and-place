#!/usr/bin/env python3
"""
Simple camera test to find working camera
"""

import cv2

def test_cameras():
    print("📷 Testing available cameras...")
    
    for i in range(5):  # Test cameras 0-4
        print(f"Testing camera {i}...")
        cap = cv2.VideoCapture(i)
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"✅ Camera {i} is working!")
                cap.release()
                return i
            else:
                print(f"❌ Camera {i} opened but can't read frames")
        else:
            print(f"❌ Camera {i} failed to open")
        
        cap.release()
    
    print("❌ No working cameras found!")
    return None

if __name__ == "__main__":
    working_camera = test_cameras()
    if working_camera is not None:
        print(f"\n🎯 Use camera {working_camera} for detection!")
    else:
        print("\n❌ No cameras available. Check your camera connection.")
