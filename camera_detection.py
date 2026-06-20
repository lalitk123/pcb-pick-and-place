#!/usr/bin/env python3
"""
Camera-based Component Detection and G-code Generator
Detects components one at a time using YOLOv8 model and generates G-code commands
Includes camera calibration for lens distortion correction
"""

import cv2
import torch
from ultralytics import YOLO
import numpy as np
from pathlib import Path
import argparse
from datetime import datetime
import glob
import os

# ================== CALIBRATION CONFIG ==================
CHECKERBOARD_SIZE = (9, 6)  # Inner corners (columns, rows)
SQUARE_SIZE = 25.0          # Size of each square in mm
CALIBRATION_DIR = "calibration_images"
CALIBRATION_FILE = "camera_calibration.npz"
DIGITAL_ZOOM = 3.0         # Digital zoom factor (1.0 = no zoom, 3.0 = 3x zoom) - crops blurry edges
IGNORED_CLASSES = {'Test Point', 'Ferrite Bead', 'Switch', 'Inductor'}  # Classes to skip (not picked up by the machine)
# ========================================================

# ================== COORDINATE TRANSFORM CONFIG ==================
# Homography matrix (3x3) maps pixel coords → printer coords (mm)
# Computed via 4-point calibration: --calibrate-coords
# Handles perspective distortion from angled camera mounting
TRANSFORM_FILE = "coordinate_transform.npz"
# =================================================================


def apply_digital_zoom(frame, zoom_factor=DIGITAL_ZOOM):
    """Crop the center of the frame to simulate digital zoom."""
    if zoom_factor <= 1.0:
        return frame
    h, w = frame.shape[:2]
    new_w = int(w / zoom_factor)
    new_h = int(h / zoom_factor)
    x1 = (w - new_w) // 2
    y1 = (h - new_h) // 2 - 800  # Shift camera view up by 800 pixels
    y1 = max(0, y1)              # Clamp to top edge
    cropped = frame[y1:y1+new_h, x1:x1+new_w]
    return cropped


def enhance_contrast(frame, clip_limit=3.0, grid_size=8):
    """Apply CLAHE contrast enhancement to improve detection on low-contrast PCBs."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def load_calibration():
    """Load camera calibration if it exists."""
    if not os.path.exists(CALIBRATION_FILE):
        return None, None, None
    data = np.load(CALIBRATION_FILE)
    return data['camera_matrix'], data['dist_coeffs'], tuple(data['img_size'])


def load_coordinate_transform():
    """
    Load coordinate transform from file.

    Supports two formats:
    - Polynomial coefficients (poly_coeffs_x, poly_coeffs_y) for nonlinear mapping
    - Legacy homography matrix (3x3) for backward compatibility

    Returns:
        dict or None: {'type': 'poly', 'coeffs_x': ..., 'coeffs_y': ..., 'degree': ...}
                  or  {'type': 'homography', 'H': ...}
                  or  None if not calibrated
    """
    if os.path.exists(TRANSFORM_FILE):
        try:
            data = np.load(TRANSFORM_FILE)
            if 'poly_coeffs_x' in data:
                result = {
                    'type': 'poly',
                    'coeffs_x': data['poly_coeffs_x'],
                    'coeffs_y': data['poly_coeffs_y'],
                    'degree': int(data['poly_degree']),
                }
                print(f"Coordinate transform loaded from {TRANSFORM_FILE}")
                print(f"  Polynomial fit (degree {result['degree']}) — handles lens distortion")
                return result
            elif 'homography' in data:
                result = {
                    'type': 'homography',
                    'H': data['homography'],
                }
                print(f"Coordinate transform loaded from {TRANSFORM_FILE}")
                print(f"  Homography matrix (3x3) — legacy format")
                return result
            else:
                print(f"WARNING: Unknown format in {TRANSFORM_FILE}")
                return None
        except Exception as e:
            print(f"WARNING: Failed to load {TRANSFORM_FILE}: {e}")
            return None
    else:
        print(f"No {TRANSFORM_FILE} found — coordinates will be in pixels")
        print(f"  Run --calibrate-coords to calibrate camera → printer mapping")
        return None


def compute_drift_offset(cap):
    """Compute camera drift offset using phase correlation with the calibration reference frame.

    Compares the current camera view to the reference frame saved during calibration.
    Returns (dx, dy) pixel offset to subtract from detected pixel coordinates.
    """
    if not os.path.exists(TRANSFORM_FILE):
        return (0.0, 0.0)

    data = np.load(TRANSFORM_FILE)
    if 'reference_frame' not in data:
        print("  No reference frame in calibration — drift compensation disabled")
        return (0.0, 0.0)

    ref_gray = data['reference_frame'].astype(np.float32)

    # Capture current frame and apply same pipeline as calibration
    ret, frame = cap.read()
    if not ret:
        print("  WARNING: Failed to capture frame for drift computation")
        return (0.0, 0.0)

    frame = apply_digital_zoom(frame)
    cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Resize if dimensions don't match (e.g. different zoom)
    if ref_gray.shape != cur_gray.shape:
        print(f"  WARNING: Reference frame size {ref_gray.shape} != current {cur_gray.shape}")
        print("  Drift compensation disabled — recalibrate with --calibrate-coords")
        return (0.0, 0.0)

    (dx, dy), response = cv2.phaseCorrelate(ref_gray, cur_gray)

    if response < 0.1:
        print(f"  WARNING: Low drift correlation confidence ({response:.3f})")
        print("  Scene may have changed significantly — consider recalibrating")

    print(f"  Drift offset: dx={dx:.1f}px, dy={dy:.1f}px (confidence={response:.3f})")
    return (dx, dy)


def undistort_frame(frame, camera_matrix, dist_coeffs, img_size):
    """Apply lens distortion correction to a frame.

    Uses alpha=0 to remove black borders, but does NOT crop to the ROI.
    The ROI crop shifts the image center off the optical axis, which makes
    the camera appear to point somewhere other than straight down.
    """
    if camera_matrix is None:
        return frame
    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, img_size, 0, img_size
    )
    undistorted = cv2.undistort(frame, camera_matrix, dist_coeffs, None, new_camera_matrix)
    return undistorted


class ComponentDetector:
    """Detects components using YOLOv8 and generates G-code commands"""

    def __init__(self, model_path, camera_id=0, focus=80):
        """
        Initialize the component detector

        Args:
            model_path: Path to the YOLOv8 model (.pt file)
            camera_id: Camera device ID (default: 0)
            focus: Manual focus value (default: 40)
        """
        self.model = YOLO(model_path)
        self.camera_id = camera_id
        self.focus = focus
        self.cap = None
        self.gcode_commands = []
        self.detected_components = []  # List of detected component dicts

        # G-code parameters
        self.z_pickup_height = 2.0  # Z height for pickup (mm)
        self.z_safe_height = 10.0   # Z safe travel height (mm)
        self.feed_rate = 1000        # Feed rate (mm/min)

        # Load coordinate transform for pixel → printer coordinate mapping
        self.coord_transform = load_coordinate_transform()

    def initialize_camera(self):
        """Initialize camera capture"""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id}")

        # Set camera resolution to 4K for maximum sharpness
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)

        # Set focus mode
        if self.focus is not None:
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            self.cap.set(cv2.CAP_PROP_FOCUS, self.focus)
            focus_msg = f"manual focus={self.focus}"
        else:
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            focus_msg = "autofocus on"

        # Discard initial frames while camera settles
        import time
        time.sleep(2.0)
        for _ in range(10):
            self.cap.read()

        print(f"Camera initialized: {self.camera_id} ({focus_msg})")

    def release_camera(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()

    def pixel_to_mm(self, x_pixel, y_pixel, frame_width, frame_height):
        """
        Convert pixel coordinates to absolute printer coordinates (mm).

        Uses either a polynomial fit (handles lens distortion) or a legacy
        homography matrix for the transform.

        Args:
            x_pixel: X coordinate in pixels
            y_pixel: Y coordinate in pixels
            frame_width: Frame width in pixels (unused, kept for API compat)
            frame_height: Frame height in pixels (unused, kept for API compat)

        Returns:
            tuple: (x_printer, y_printer) absolute printer coordinates in mm
        """
        if self.coord_transform is None:
            return x_pixel, y_pixel

        # Apply drift correction — shift pixels back to calibration reference
        x_pixel -= self.drift_offset[0]
        y_pixel -= self.drift_offset[1]

        if self.coord_transform['type'] == 'poly':
            # Polynomial fit — build feature vector for this point
            from numpy.polynomial.polynomial import polyval2d
            degree = self.coord_transform['degree']
            coeffs_x = self.coord_transform['coeffs_x']
            coeffs_y = self.coord_transform['coeffs_y']

            # Build polynomial features: 1, x, y, x^2, xy, y^2, ...
            features = []
            for total in range(degree + 1):
                for iy in range(total + 1):
                    ix = total - iy
                    features.append((x_pixel ** ix) * (y_pixel ** iy))
            features = np.array(features)

            x_printer = float(np.dot(coeffs_x, features))
            y_printer = float(np.dot(coeffs_y, features)) - 9.0
            return x_printer, y_printer

        else:
            # Legacy homography
            H = self.coord_transform['H']
            pts = np.array([[[x_pixel, y_pixel]]], dtype=np.float32)
            transformed = cv2.perspectiveTransform(pts, H)
            x_printer = float(transformed[0][0][0])
            y_printer = float(transformed[0][0][1]) - 9.0
            return x_printer, y_printer

    def generate_gcode_for_component(self, x_mm, y_mm, component_class, confidence):
        """
        Generate G-code commands for picking up a component

        Args:
            x_mm: X coordinate in millimeters
            y_mm: Y coordinate in millimeters
            component_class: Detected component class name
            confidence: Detection confidence score

        Returns:
            list: G-code command strings
        """
        gcode = []

        # Add comment with component info
        gcode.append(f"; Component: {component_class} (confidence: {confidence:.2f})")
        gcode.append(f"; Position: X={x_mm:.2f} Y={y_mm:.2f}")

        # Move to safe height
        gcode.append(f"G0 Z{self.z_safe_height:.2f} F{self.feed_rate}")

        # Move to component XY position
        gcode.append(f"G0 X{x_mm:.2f} Y{y_mm:.2f} F{self.feed_rate}")

        # Lower to pickup height
        gcode.append(f"G1 Z{self.z_pickup_height:.2f} F{self.feed_rate/2:.0f}")

        # Activate vacuum/gripper (M3 - spindle on, or custom M-code)
        gcode.append("M3 S1000 ; Activate pickup")

        # Wait for pickup
        gcode.append("G4 P500 ; Wait 500ms")

        # Raise to safe height
        gcode.append(f"G0 Z{self.z_safe_height:.2f} F{self.feed_rate}")

        # Add blank line for readability
        gcode.append("")

        return gcode

    def detect_components_live(self, confidence_threshold=0.5, show_video=True):
        """
        Detect components from live camera feed

        Args:
            confidence_threshold: Minimum confidence for detection
            show_video: Whether to display video feed
        """
        self.initialize_camera()

        print("\nStarting component detection...")
        print("Press 'c' to capture and process current frame")
        print("Press 'q' to quit\n")

        component_count = 0

        try:
            while True:
                if self.cap is None:
                    print("Camera not initialized")
                    break

                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to read frame")
                    break

                # Apply digital zoom and contrast enhancement
                frame = apply_digital_zoom(frame)
                frame = enhance_contrast(frame)

                # Run inference
                results = self.model(frame, verbose=False)

                # Filter out ignored classes before plotting
                r = results[0]
                if r.boxes is not None and len(r.boxes) > 0:
                    keep = [i for i, cls in enumerate(r.boxes.cls) if self.model.names[int(cls)] not in IGNORED_CLASSES]
                    r = r[keep]
                annotated_frame = r.plot()

                # Draw mask centroids as cyan dots on annotated frame
                if r.masks is not None and r.boxes is not None:
                    for idx in range(len(r.boxes)):
                        if idx < len(r.masks):
                            m = r.masks[idx].data[0].cpu().numpy()
                            mh, mw = m.shape
                            fh, fw = annotated_frame.shape[:2]
                            if mh != fh or mw != fw:
                                m = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST)
                            M = cv2.moments(m.astype(np.uint8))
                            if M["m00"] > 0:
                                cx = int(M["m10"] / M["m00"])
                                cy = int(M["m01"] / M["m00"])
                                cv2.circle(annotated_frame, (cx, cy), 12, (255, 255, 0), -1)
                                cv2.circle(annotated_frame, (cx, cy), 14, (0, 0, 0), 2)

                # Display side-by-side: original (left) and annotated (right)
                if show_video:
                    h, w = frame.shape[:2]
                    # Target ~3600px total width so each panel is ~1800px wide
                    max_total_w = 3600
                    scale = max_total_w / (w * 2)
                    disp_w = int(w * scale)
                    disp_h = int(h * scale)
                    original_small = cv2.resize(frame, (disp_w, disp_h))
                    annotated_small = cv2.resize(annotated_frame, (disp_w, disp_h))
                    cv2.putText(original_small, "Original", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(annotated_small, "Detected", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    combined = np.hstack([original_small, annotated_small])
                    cv2.imshow('Component Detection (Press c to capture, q to quit)', combined)

                key = cv2.waitKey(1) & 0xFF

                if key == ord('c'):
                    # Compute drift offset for this capture
                    self.drift_offset = compute_drift_offset(self.cap)

                    # Capture the sharpest frame out of 30 attempts
                    print("  Finding sharpest frame (sampling 30 frames)...")
                    best_frame = None
                    best_sharpness = -1
                    for i in range(30):
                        ret2, f = self.cap.read()
                        if not ret2:
                            continue
                        # Compute sharpness using Laplace variance
                        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
                        if sharpness > best_sharpness:
                            best_sharpness = sharpness
                            best_frame = f
                    print(f"  Best sharpness score: {best_sharpness:.1f}")

                    if best_frame is not None:
                        frame = apply_digital_zoom(best_frame)
                        frame = enhance_contrast(frame)
                        results = self.model(frame, verbose=False)

                    # Process detections from stabilized frame
                    r = results[0]
                    boxes = r.boxes
                    masks = r.masks

                    if boxes is None or len(boxes) == 0:
                        print("No components detected in frame")
                        continue

                    # Process each detection
                    for i, box in enumerate(boxes):
                        conf = float(box.conf[0])

                        if conf < confidence_threshold:
                            continue

                        # Get class name
                        cls_id = int(box.cls[0])
                        class_name = self.model.names[cls_id]

                        # Skip ignored classes
                        if class_name in IGNORED_CLASSES:
                            continue

                        # Get center from mask centroid if available, else bounding box center
                        if masks is not None and i < len(masks):
                            mask = masks[i].data[0].cpu().numpy()
                            # Resize mask to frame size if needed
                            mask_h, mask_w = mask.shape
                            frame_height, frame_width = frame.shape[:2]
                            if mask_h != frame_height or mask_w != frame_width:
                                mask = cv2.resize(mask, (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)
                            # Compute centroid using image moments
                            M = cv2.moments(mask.astype(np.uint8))
                            if M["m00"] > 0:
                                x_center = M["m10"] / M["m00"]
                                y_center = M["m01"] / M["m00"]
                            else:
                                # Fallback to bounding box center
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                x_center = (x1 + x2) / 2
                                y_center = (y1 + y2) / 2
                        else:
                            # No mask available, use bounding box center
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            x_center = (x1 + x2) / 2
                            y_center = (y1 + y2) / 2

                        # Convert to mm coordinates
                        frame_height, frame_width = frame.shape[:2]
                        x_mm, y_mm = self.pixel_to_mm(x_center, y_center, frame_width, frame_height)

                        # Store component data for workflow
                        self.detected_components.append({
                            'x': x_mm,
                            'y': y_mm,
                            'type': class_name,
                            'confidence': conf
                        })

                        # Generate G-code
                        gcode = self.generate_gcode_for_component(x_mm, y_mm, class_name, conf)
                        self.gcode_commands.extend(gcode)

                        component_count += 1
                        print(f"Component {component_count}: {class_name} at X={x_mm:.2f}mm, Y={y_mm:.2f}mm (conf: {conf:.2f})")

                    print(f"Captured {len(boxes)} component(s) from frame\n")

                elif key == ord('q'):
                    break

        finally:
            self.release_camera()

        return component_count

    def detect_components_from_image(self, image_path, confidence_threshold=0.5):
        """
        Detect components from a static image

        Args:
            image_path: Path to image file
            confidence_threshold: Minimum confidence for detection

        Returns:
            int: Number of components detected
        """
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise ValueError(f"Failed to load image: {image_path}")

        # Apply digital zoom and contrast enhancement
        frame = apply_digital_zoom(frame)
        frame = enhance_contrast(frame)

        # Apply lens distortion correction if calibration exists
        if self.camera_matrix is not None:
            frame = undistort_frame(frame, self.camera_matrix, self.dist_coeffs, self.calib_img_size)

        # Run inference
        results = self.model(frame, verbose=False)
        r = results[0]
        boxes = r.boxes
        masks = r.masks

        print(f"\nProcessing image: {image_path}")

        if boxes is None or len(boxes) == 0:
            print("No components detected in image\n")
            return 0

        print(f"Found {len(boxes)} detection(s)\n")

        component_count = 0

        # Process each detection
        for i, box in enumerate(boxes):
            conf = float(box.conf[0])

            if conf < confidence_threshold:
                continue

            # Get class name
            cls_id = int(box.cls[0])
            class_name = self.model.names[cls_id]

            # Skip ignored classes
            if class_name in IGNORED_CLASSES:
                continue

            # Get center from mask centroid if available, else bounding box center
            if masks is not None and i < len(masks):
                mask = masks[i].data[0].cpu().numpy()
                mask_h, mask_w = mask.shape
                frame_height, frame_width = frame.shape[:2]
                if mask_h != frame_height or mask_w != frame_width:
                    mask = cv2.resize(mask, (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)
                M = cv2.moments(mask.astype(np.uint8))
                if M["m00"] > 0:
                    x_center = M["m10"] / M["m00"]
                    y_center = M["m01"] / M["m00"]
                else:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x_center = (x1 + x2) / 2
                    y_center = (y1 + y2) / 2
            else:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x_center = (x1 + x2) / 2
                y_center = (y1 + y2) / 2

            # Convert to mm coordinates
            frame_height, frame_width = frame.shape[:2]
            x_mm, y_mm = self.pixel_to_mm(x_center, y_center, frame_width, frame_height)

            # Store component data for workflow
            self.detected_components.append({
                'x': x_mm,
                'y': y_mm,
                'type': class_name,
                'confidence': conf
            })

            # Generate G-code
            gcode = self.generate_gcode_for_component(x_mm, y_mm, class_name, conf)
            self.gcode_commands.extend(gcode)

            component_count += 1
            print(f"Component {component_count}: {class_name} at X={x_mm:.2f}mm, Y={y_mm:.2f}mm (conf: {conf:.2f})")

        # Filter out ignored classes before plotting
        r = results[0]
        if r.boxes is not None and len(r.boxes) > 0:
            keep = [i for i, cls in enumerate(r.boxes.cls) if self.model.names[int(cls)] not in IGNORED_CLASSES]
            r = r[keep]

        # Display side-by-side: original (left) and annotated (right)
        annotated_frame = r.plot()
        h, w = frame.shape[:2]
        # Target ~1800px total width so each panel is ~900px wide
        max_total_w = 1400
        scale = max_total_w / (w * 2)
        disp_w = int(w * scale)
        disp_h = int(h * scale)
        original_small = cv2.resize(frame, (disp_w, disp_h))
        annotated_small = cv2.resize(annotated_frame, (disp_w, disp_h))
        cv2.putText(original_small, "Original", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_small, "Detected", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        combined = np.hstack([original_small, annotated_small])
        cv2.imshow('Detection Results (Press any key to close)', combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        return component_count

    def get_detected_components(self):
        """
        Get list of detected components for workflow integration.

        Returns:
            List of dicts with keys: 'x', 'y', 'type', 'confidence'
        """
        return self.detected_components

    def get_components_by_type(self, component_type: str):
        """
        Get components filtered by type.

        Args:
            component_type: Type to filter (e.g., 'capacitor')

        Returns:
            List of matching component dicts
        """
        return [c for c in self.detected_components
                if c['type'].lower() == component_type.lower()]

    def clear_detections(self):
        """Clear stored detections"""
        self.detected_components = []
        self.gcode_commands = []

    def save_gcode(self, output_path=None):
        """
        Save generated G-code to file

        Args:
            output_path: Output file path (default: auto-generated)

        Returns:
            str: Path to saved file
        """
        if not self.gcode_commands:
            print("No G-code commands to save")
            return None

        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"component_pickup_{timestamp}.gcode"

        # Add G-code header
        header = [
            "; G-code generated by Component Detection System",
            f"; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"; Total components: {len([cmd for cmd in self.gcode_commands if cmd.startswith('; Component:')])}",
            "",
            "G21 ; Set units to millimeters",
            "G90 ; Absolute positioning",
            "G28 ; Home all axes",
            f"G0 Z{self.z_safe_height:.2f} F{self.feed_rate} ; Move to safe height",
            "",
        ]

        # Add footer
        footer = [
            "",
            "; Return to home",
            "M5 ; Deactivate pickup",
            "G28 ; Home all axes",
            "M2 ; Program end",
        ]

        # Combine all parts
        full_gcode = header + self.gcode_commands + footer

        # Write to file
        with open(output_path, 'w') as f:
            f.write('\n'.join(full_gcode))

        print(f"\nG-code saved to: {output_path}")
        print(f"Total lines: {len(full_gcode)}")

        return output_path


def capture_calibration_images(camera_id=0, num_images=20):
    """Capture calibration images from the camera."""
    os.makedirs(CALIBRATION_DIR, exist_ok=True)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {camera_id}")
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)

    print(f"\n=== Camera Calibration Image Capture ===")
    print(f"Checkerboard size: {CHECKERBOARD_SIZE[0]}x{CHECKERBOARD_SIZE[1]} inner corners")
    print(f"Need {num_images} images from different angles")
    print(f"\nControls:")
    print(f"  SPACE - Capture image (only if checkerboard detected)")
    print(f"  Q     - Quit and proceed to calibration")
    print(f"\nTips:")
    print(f"  - Hold checkerboard at different angles")
    print(f"  - Move it to different positions in the frame")
    print(f"  - Include corners and edges of the frame")

    captured = 0

    while captured < num_images:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD_SIZE, None)

        display = frame.copy()

        if found:
            cv2.drawChessboardCorners(display, CHECKERBOARD_SIZE, corners, found)
            cv2.putText(display, "CHECKERBOARD DETECTED - Press SPACE to capture",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(display, "Checkerboard not detected",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(display, f"Captured: {captured}/{num_images}",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Calibration", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord(' ') and found:
            filename = os.path.join(CALIBRATION_DIR, f"calib_{captured:02d}.png")
            cv2.imwrite(filename, frame)
            print(f"Captured: {filename}")
            captured += 1
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\nCaptured {captured} images")
    return captured > 0


def run_calibration():
    """Run calibration on captured images."""
    images = glob.glob(os.path.join(CALIBRATION_DIR, "*.png"))

    if len(images) < 5:
        print(f"ERROR: Need at least 5 calibration images, found {len(images)}")
        return None

    print(f"\n=== Running Calibration on {len(images)} images ===")

    objp = np.zeros((CHECKERBOARD_SIZE[0] * CHECKERBOARD_SIZE[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD_SIZE[0], 0:CHECKERBOARD_SIZE[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    obj_points = []
    img_points = []
    img_size = None

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_size = gray.shape[::-1]

        found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD_SIZE, None)

        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners)
            print(f"  OK: {os.path.basename(fname)}")
        else:
            print(f"  SKIP: {os.path.basename(fname)} (checkerboard not found)")

    if len(obj_points) < 5:
        print("ERROR: Not enough valid images for calibration")
        return None

    print(f"\nCalibrating with {len(obj_points)} valid images...")

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )

    print(f"\nCalibration RMS error: {ret:.4f}")
    print(f"(Lower is better, < 1.0 is good)")

    np.savez(CALIBRATION_FILE,
             camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs,
             img_size=img_size)

    print(f"\nCalibration saved to: {CALIBRATION_FILE}")
    return camera_matrix, dist_coeffs, img_size


def test_calibration(camera_id=0):
    """Test the calibration by showing live undistorted feed."""
    camera_matrix, dist_coeffs, img_size = load_calibration()
    if camera_matrix is None:
        print(f"ERROR: Calibration file {CALIBRATION_FILE} not found. Run calibration first.")
        return

    new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix, dist_coeffs, img_size, 0, img_size
    )

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {camera_id}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, img_size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, img_size[1])

    print("\n=== Testing Undistortion ===")
    print("Left: Original | Right: Undistorted")
    print("Press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        undistorted = cv2.undistort(frame, camera_matrix, dist_coeffs, None, new_camera_matrix)

        x, y, w, h = roi
        if w > 0 and h > 0:
            undistorted_cropped = undistorted[y:y+h, x:x+w]
            frame_resized = cv2.resize(frame, (w, h))
            combined = np.hstack([frame_resized, undistorted_cropped])
        else:
            combined = np.hstack([frame, undistorted])

        cv2.putText(combined, "Original", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, "Undistorted", (combined.shape[1]//2 + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Calibration Test", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def calibrate_coordinates(camera_id=0, focus=40):
    """
    Interactive coordinate calibration using polynomial fit.

    Collects 9+ point pairs (pixel → printer coords) and fits a 2nd-degree
    polynomial that handles both perspective and lens distortion.

    Procedure:
    1. Place a visible target (e.g., tape mark) on the printer bed
    2. Jog the printer nozzle directly over the target
    3. Note the printer's X, Y coordinates (from Klipper/Mainsail)
    4. Click the target in the camera image
    5. Enter the printer coordinates when prompted
    6. Repeat for at least 9 points (more = better). Press 'f' when done.
    """
    MIN_POINTS = 10
    POLY_DEGREE = 3

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {camera_id}")
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, focus)

    # Discard initial frames while camera settles focus
    import time
    time.sleep(1.0)
    for _ in range(10):
        cap.read()
    # Re-assert focus after warmup (some cameras reset on first frames)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, focus)
    print(f"Camera focus set to {focus} (autofocus off)")

    # State for mouse clicks
    current_click = [None]  # Mutable container for callback

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current_click[0] = (x, y)

    cv2.namedWindow("Coordinate Calibration")
    cv2.setMouseCallback("Coordinate Calibration", mouse_callback)

    print("\n" + "=" * 60)
    print("COORDINATE CALIBRATION (POLYNOMIAL FIT)")
    print("=" * 60)
    print("\nThis computes a polynomial transform from camera → printer.")
    print("Handles both perspective and lens distortion.\n")
    print(f"You need at least {MIN_POINTS} reference points (more = better).")
    print("Spread them across the ENTIRE work area — corners, edges, and center.\n")
    print("For each point:")
    print("  1. Place a visible mark on the bed (tape, pen dot, etc.)")
    print("  2. Jog the nozzle directly over the mark")
    print("  3. Note the printer X, Y (from Klipper/Mainsail)")
    print("  4. Click the mark in the camera image")
    print("  5. Enter the printer coordinates when prompted")
    print("\nControls:")
    print("  LEFT CLICK  - Select a point")
    print("  F           - Finish and compute (when >= 9 points)")
    print("  U           - Undo last point")
    print("  Q           - Quit without saving")
    print("  R           - Reset and start over")

    printer_points = []  # List of (printer_x, printer_y)
    pixel_points = []    # List of (pixel_x, pixel_y) in ORIGINAL frame coords

    point_num = 1
    waiting_for_input = False

    def build_poly_features(x, y, degree):
        """Build polynomial feature vector: 1, x, y, x^2, xy, y^2, ..."""
        features = []
        for total in range(degree + 1):
            for iy in range(total + 1):
                ix = total - iy
                features.append((x ** ix) * (y ** iy))
        return features

    def fit_and_verify():
        """Fit polynomial and print verification results."""
        src = np.array(pixel_points, dtype=np.float64)
        dst = np.array(printer_points, dtype=np.float64)
        n = len(src)

        # Build feature matrix
        A = np.array([build_poly_features(px, py, POLY_DEGREE) for px, py in src])

        # Fit X and Y separately using least squares
        coeffs_x, res_x, _, _ = np.linalg.lstsq(A, dst[:, 0], rcond=None)
        coeffs_y, res_y, _, _ = np.linalg.lstsq(A, dst[:, 1], rcond=None)

        # Verify on all points
        predicted = A @ np.column_stack([coeffs_x, coeffs_y])

        print("\n" + "=" * 50)
        print(f"CALIBRATION RESULTS (DEGREE-{POLY_DEGREE} POLYNOMIAL, {n} POINTS)")
        print("=" * 50)
        print(f"\n  Point verification:")
        max_err = 0
        total_err = 0
        for i in range(n):
            ex, ey = printer_points[i]
            gx, gy = predicted[i]
            err = np.sqrt((ex - gx)**2 + (ey - gy)**2)
            max_err = max(max_err, err)
            total_err += err
            print(f"    P{i+1}: expected ({ex:.1f}, {ey:.1f}) → got ({gx:.1f}, {gy:.1f})  err={err:.2f}mm")

        avg_err = total_err / n
        print(f"\n  Max error: {max_err:.2f} mm")
        print(f"  Avg error: {avg_err:.2f} mm")
        if max_err < 1.0:
            print("  Accuracy: EXCELLENT")
        elif max_err < 3.0:
            print("  Accuracy: GOOD")
        else:
            print("  Accuracy: POOR — try adding more points or spreading them out more")

        # Save to file (including raw point pairs and zoom for recalibration)
        np.savez(TRANSFORM_FILE,
                 poly_coeffs_x=coeffs_x,
                 poly_coeffs_y=coeffs_y,
                 poly_degree=POLY_DEGREE,
                 pixel_points=np.array(pixel_points),
                 printer_points=np.array(printer_points),
                 zoom_factor=DIGITAL_ZOOM,
                 frame_size=np.array([3840, 2160]))

        print(f"\nPolynomial transform saved to: {TRANSFORM_FILE}")
        print("This will be automatically loaded when running detection.")
        return True

    while True:
        # Re-assert focus every frame to prevent camera from changing it
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_FOCUS, focus)

        ret, frame = cap.read()
        if not ret:
            continue

        # Apply digital zoom (same as detection pipeline)
        frame = apply_digital_zoom(frame)

        frame_h, frame_w = frame.shape[:2]

        # Draw display frame
        display = frame.copy()

        # Draw crosshair at center
        cx, cy = frame_w // 2, frame_h // 2
        cv2.line(display, (cx - 40, cy), (cx + 40, cy), (0, 255, 255), 2)
        cv2.line(display, (cx, cy - 40), (cx, cy + 40), (0, 255, 255), 2)

        # Draw grid overlay
        for gx in range(0, frame_w, 200):
            cv2.line(display, (gx, 0), (gx, frame_h), (50, 50, 50), 1)
        for gy in range(0, frame_h, 200):
            cv2.line(display, (0, gy), (frame_w, gy), (50, 50, 50), 1)

        # Draw previously clicked points
        for i, (px, py) in enumerate(pixel_points):
            color = (0, 0, 255)  # Red
            cv2.circle(display, (int(px), int(py)), 20, color, 3)
            label = f"P{i+1} ({int(px)},{int(py)})"
            cv2.putText(display, label, (int(px) + 25, int(py) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 4)
            cv2.putText(display, label, (int(px) + 25, int(py) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 2)
            if i > 0:
                prev_px, prev_py = pixel_points[i-1]
                cv2.line(display, (int(prev_px), int(prev_py)), (int(px), int(py)), (0, 100, 255), 1)

        # Status text
        n = len(pixel_points)
        if n < MIN_POINTS:
            status = f"Click point {point_num} (need at least {MIN_POINTS - n} more)"
        else:
            status = f"{n} points captured. Click more or press F to finish."
        cv2.putText(display, status, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, f"Points: {n} (min {MIN_POINTS})", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Scale for display
        scale = 1400 / frame_w
        disp_w = int(frame_w * scale)
        disp_h = int(frame_h * scale)
        display_small = cv2.resize(display, (disp_w, disp_h))
        cv2.imshow("Coordinate Calibration", display_small)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\nCalibration cancelled.")
            break

        if key == ord('u'):
            if pixel_points:
                removed_px = pixel_points.pop()
                removed_pr = printer_points.pop()
                point_num -= 1
                current_click[0] = None
                waiting_for_input = False
                print(f"\nUndid point {point_num} — pixel ({int(removed_px[0])},{int(removed_px[1])}), printer ({removed_pr[0]},{removed_pr[1]})")
            else:
                print("\nNothing to undo.")
            continue

        if key == ord('r'):
            pixel_points.clear()
            printer_points.clear()
            point_num = 1
            current_click[0] = None
            waiting_for_input = False
            print("\nReset — start over.")
            continue

        if key == ord('f') and len(pixel_points) >= MIN_POINTS:
            fit_and_verify()
            print("\nPress any key to exit...")
            cv2.waitKey(0)
            break

        # Handle mouse click (scale back from display coords to frame coords)
        if current_click[0] is not None and not waiting_for_input:
            click_x, click_y = current_click[0]
            orig_x = click_x / scale
            orig_y = click_y / scale
            current_click[0] = None
            waiting_for_input = True

            print(f"\nPoint {point_num} clicked at pixel ({orig_x:.0f}, {orig_y:.0f})")
            print(f"Now enter the printer coordinates for this point.")

            try:
                printer_x = float(input(f"  Printer X (mm): "))
                printer_y = float(input(f"  Printer Y (mm): "))
            except (ValueError, EOFError):
                print("  Invalid input, try again.")
                waiting_for_input = False
                continue

            pixel_points.append((orig_x, orig_y))
            printer_points.append((printer_x, printer_y))
            point_num += 1
            waiting_for_input = False

            print(f"  Saved: pixel ({orig_x:.0f}, {orig_y:.0f}) → printer ({printer_x:.1f}, {printer_y:.1f})")

    cap.release()
    cv2.destroyAllWindows()
    return len(pixel_points) >= MIN_POINTS


def test_coordinate_transform(camera_id=0, focus=40):
    """
    Interactive tool to test coordinate calibration accuracy.
    Click any point in the camera view and it prints the predicted printer coordinates.
    Jog the nozzle to that spot and compare with M114.
    """
    coord_transform = load_coordinate_transform()
    if coord_transform is None:
        print("ERROR: No coordinate transform found. Run --calibrate-coords first.")
        return

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {camera_id}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, focus)

    # Discard initial frames while camera settles focus
    import time
    time.sleep(1.0)
    for _ in range(10):
        cap.read()
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, focus)
    print(f"Camera focus set to {focus} (autofocus off)")

    current_click = [None]

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current_click[0] = (x, y)

    cv2.namedWindow("Test Coordinate Transform")
    cv2.setMouseCallback("Test Coordinate Transform", mouse_callback)

    print("\n" + "=" * 60)
    print("TEST COORDINATE TRANSFORM")
    print("=" * 60)
    print("\nClick any point in the camera view to see predicted printer coords.")
    print("Then jog the nozzle there and run M114 to check accuracy.")
    print("\nControls:")
    print("  LEFT CLICK  - Predict printer coordinates for that point")
    print("  Q           - Quit")

    # Build pixel_to_mm function from loaded transform
    def pixel_to_mm(x_pixel, y_pixel):
        if coord_transform['type'] == 'poly':
            degree = coord_transform['degree']
            coeffs_x = coord_transform['coeffs_x']
            coeffs_y = coord_transform['coeffs_y']
            features = []
            for total in range(degree + 1):
                for iy in range(total + 1):
                    ix = total - iy
                    features.append((x_pixel ** ix) * (y_pixel ** iy))
            features = np.array(features)
            return float(np.dot(coeffs_x, features)), float(np.dot(coeffs_y, features))
        else:
            H = coord_transform['H']
            pts = np.array([[[x_pixel, y_pixel]]], dtype=np.float32)
            transformed = cv2.perspectiveTransform(pts, H)
            return float(transformed[0][0][0]), float(transformed[0][0][1])

    clicked_points = []  # List of (pixel_x, pixel_y, printer_x, printer_y)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = apply_digital_zoom(frame)
        frame_h, frame_w = frame.shape[:2]

        display = frame.copy()

        # Draw crosshair at center
        cx, cy = frame_w // 2, frame_h // 2
        cv2.line(display, (cx - 40, cy), (cx + 40, cy), (0, 255, 255), 1)
        cv2.line(display, (cx, cy - 40), (cx, cy + 40), (0, 255, 255), 1)

        # Draw all clicked points with predicted coords
        for px, py, mx, my in clicked_points:
            cv2.circle(display, (int(px), int(py)), 8, (0, 255, 0), 2)
            cv2.putText(display, f"({mx:.1f}, {my:.1f})",
                       (int(px) + 12, int(py) - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.putText(display, "Click to predict printer coords | Q to quit", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Scale for display
        scale = 1400 / frame_w
        disp_w = int(frame_w * scale)
        disp_h = int(frame_h * scale)
        display_small = cv2.resize(display, (disp_w, disp_h))
        cv2.imshow("Test Coordinate Transform", display_small)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if current_click[0] is not None:
            click_x, click_y = current_click[0]
            orig_x = click_x / scale
            orig_y = click_y / scale
            current_click[0] = None

            printer_x, printer_y = pixel_to_mm(orig_x, orig_y)
            clicked_points.append((orig_x, orig_y, printer_x, printer_y))

            print(f"\nPixel ({orig_x:.0f}, {orig_y:.0f}) → Printer X={printer_x:.2f} Y={printer_y:.2f}")
            print(f"  Jog nozzle there and run M114 to compare.")

    cap.release()
    cv2.destroyAllWindows()


def recalibrate_for_zoom():
    """
    Recalibrate coordinate transform after changing DIGITAL_ZOOM.

    Loads the old pixel_points and printer_points from coordinate_transform.npz,
    transforms the pixel coordinates from the old zoom crop to the new zoom crop,
    and refits the polynomial.
    """
    if not os.path.exists(TRANSFORM_FILE):
        print(f"ERROR: No calibration file found at {TRANSFORM_FILE}")
        print("Run --calibrate-coords first.")
        return False

    data = np.load(TRANSFORM_FILE)

    if 'pixel_points' not in data or 'printer_points' not in data:
        print("ERROR: Calibration file does not contain raw point pairs.")
        print("You need to recalibrate from scratch with --calibrate-coords.")
        return False

    pixel_points = data['pixel_points']
    printer_points = data['printer_points']
    poly_degree = int(data['poly_degree']) if 'poly_degree' in data else 3

    # Get old zoom factor (default to 2.0 if not stored)
    old_zoom = float(data['zoom_factor']) if 'zoom_factor' in data else 2.0
    new_zoom = DIGITAL_ZOOM

    # Frame size (full resolution before any zoom)
    if 'frame_size' in data:
        W, H = int(data['frame_size'][0]), int(data['frame_size'][1])
    else:
        W, H = 3840, 2160

    print(f"\nRecalibrating: zoom {old_zoom}x → {new_zoom}x")
    print(f"Full frame: {W}x{H}")
    print(f"Old points: {len(pixel_points)}")

    # Compute old crop parameters
    old_w = int(W / old_zoom)
    old_h = int(H / old_zoom)
    old_x1 = (W - old_w) // 2
    old_y1 = max(0, (H - old_h) // 2 - 800)

    # Compute new crop parameters
    new_w = int(W / new_zoom)
    new_h = int(H / new_zoom)
    new_x1 = (W - new_w) // 2
    new_y1 = max(0, (H - new_h) // 2 - 800)

    print(f"Old crop: ({old_x1}, {old_y1}) size {old_w}x{old_h}")
    print(f"New crop: ({new_x1}, {new_y1}) size {new_w}x{new_h}")

    # Transform each pixel point from old zoom to new zoom
    new_pixel_points = []
    new_printer_points = []
    dropped = 0

    for i in range(len(pixel_points)):
        px, py = pixel_points[i]

        # Old zoomed pixel → full frame pixel
        full_x = px + old_x1
        full_y = py + old_y1

        # Full frame pixel → new zoomed pixel
        new_px = full_x - new_x1
        new_py = full_y - new_y1

        # Check if point is within new crop bounds
        if new_px < 0 or new_py < 0 or new_px >= new_w or new_py >= new_h:
            dropped += 1
            prx, pry = printer_points[i]
            print(f"  DROPPED point {i+1}: printer ({prx:.1f}, {pry:.1f}) — outside new crop")
            continue

        new_pixel_points.append((new_px, new_py))
        new_printer_points.append(printer_points[i])

    if dropped > 0:
        print(f"\nDropped {dropped} points outside new crop area")

    if len(new_pixel_points) < 4:
        print("ERROR: Too few points remain after zoom change. Recalibrate from scratch.")
        return False

    print(f"Remaining points: {len(new_pixel_points)}")

    # Refit polynomial
    src = np.array(new_pixel_points, dtype=np.float64)
    dst = np.array(new_printer_points, dtype=np.float64)

    def build_poly_features(x, y, degree):
        features = []
        for total in range(degree + 1):
            for iy in range(total + 1):
                ix = total - iy
                features.append((x ** ix) * (y ** iy))
        return features

    A = np.array([build_poly_features(px, py, poly_degree) for px, py in src])
    coeffs_x, _, _, _ = np.linalg.lstsq(A, dst[:, 0], rcond=None)
    coeffs_y, _, _, _ = np.linalg.lstsq(A, dst[:, 1], rcond=None)

    # Verify
    predicted = A @ np.column_stack([coeffs_x, coeffs_y])
    print(f"\n{'='*50}")
    print(f"RECALIBRATION RESULTS (zoom {old_zoom}x → {new_zoom}x)")
    print(f"{'='*50}")

    max_err = 0
    total_err = 0
    for i in range(len(src)):
        ex, ey = new_printer_points[i]
        gx, gy = predicted[i]
        err = np.sqrt((ex - gx)**2 + (ey - gy)**2)
        max_err = max(max_err, err)
        total_err += err
        print(f"  P{i+1}: expected ({ex:.1f}, {ey:.1f}) → got ({gx:.1f}, {gy:.1f})  err={err:.2f}mm")

    avg_err = total_err / len(src)
    print(f"\n  Max error: {max_err:.2f} mm")
    print(f"  Avg error: {avg_err:.2f} mm")

    # Save
    np.savez(TRANSFORM_FILE,
             poly_coeffs_x=coeffs_x,
             poly_coeffs_y=coeffs_y,
             poly_degree=poly_degree,
             pixel_points=np.array(new_pixel_points),
             printer_points=np.array(new_printer_points),
             zoom_factor=new_zoom,
             frame_size=np.array([W, H]))

    print(f"\nRecalibrated transform saved to: {TRANSFORM_FILE}")
    return True


def main():
    parser = argparse.ArgumentParser(description='Component Detection and G-code Generator')
    parser.add_argument('--model', type=str, default='~/Downloads/best-4.pt',
                        help='Path to YOLOv8 model file (default: ~/Downloads/best-4.pt)')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera device ID (default: 0)')
    parser.add_argument('--image', type=str, default=None,
                        help='Process static image instead of live camera')
    parser.add_argument('--confidence', type=float, default=0.3,
                        help='Detection confidence threshold (default: 0.3)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output G-code file path (default: auto-generated)')
    parser.add_argument('--no-display', action='store_true',
                        help='Disable video display (for headless operation)')
    parser.add_argument('--calibrate', action='store_true',
                        help='Run lens calibration (capture images + calibrate)')
    parser.add_argument('--calibrate-coords', action='store_true',
                        help='Run interactive coordinate calibration (camera → printer transform)')
    parser.add_argument('--test-calibration', action='store_true',
                        help='Test calibration with live side-by-side comparison')
    parser.add_argument('--test-coords', action='store_true',
                        help='Test coordinate transform — click points to see predicted printer coords')
    parser.add_argument('--calib-images', type=int, default=20,
                        help='Number of calibration images to capture (default: 20)')
    parser.add_argument('--focus', type=int, default=80,
                        help='Manual focus value, 0=closest, higher=farther (default: 80)')
    parser.add_argument('--recalibrate', action='store_true',
                        help='Recalibrate coordinate transform for current DIGITAL_ZOOM using saved points')

    args = parser.parse_args()

    # Handle calibration modes
    if args.calibrate:
        print("=== Camera Calibration Mode ===")
        print("You need a printed checkerboard pattern (9x6 inner corners)")
        if capture_calibration_images(args.camera, args.calib_images):
            run_calibration()
        return 0

    if args.test_calibration:
        test_calibration(args.camera)
        return 0

    if args.calibrate_coords:
        calibrate_coordinates(args.camera, focus=args.focus)
        return 0

    if args.test_coords:
        test_coordinate_transform(args.camera, focus=args.focus)
        return 0

    if args.recalibrate:
        recalibrate_for_zoom()
        return 0

    # Expand user path
    model_path = Path(args.model).expanduser()

    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        return 1

    # Initialize detector (loads coordinate transform automatically)
    detector = ComponentDetector(str(model_path), camera_id=args.camera, focus=args.focus)

    # Process image or live camera
    if args.image:
        image_path = Path(args.image).expanduser()
        if not image_path.exists():
            print(f"Error: Image file not found: {image_path}")
            return 1

        detector.detect_components_from_image(image_path, confidence_threshold=args.confidence)
    else:
        detector.detect_components_live(
            confidence_threshold=args.confidence,
            show_video=not args.no_display
        )

    # Save G-code
    detector.save_gcode(args.output)

    return 0


if __name__ == '__main__':
    exit(main())
