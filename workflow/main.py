#!/usr/bin/env python3
"""
Main Workflow Controller
Integrates camera detection, touch probing, and stepper control

Workflow:
1. Camera detects components → outputs (x, y) coordinates by type
2. For capacitors: probe each to get Z height (stepper in MIDDLE)
3. After all capacitors measured → switch stepper to RIGHT
4. Continue with other components...
"""

import sys
import time
from pathlib import Path
from typing import List, Dict

# Add parent directory to path to import camera_detection
sys.path.insert(0, str(Path(__file__).parent.parent))

from workflow.arduino_control import ArduinoController
from workflow.printer_control import PrinterController
from workflow.prober import Component, ComponentProber, print_component_table, components_to_xyz

# ================== CONFIG ==================
MOONRAKER_WS_URL = "ws://10.0.0.132/websocket"
ARDUINO_PORT = "/dev/cu.usbserial-BG02C0DD"
BAUD_RATE = 115200

SAFE_Z = 130.0        # mm - safe travel height
LOWER_BOUND = 90.0    # mm - safety limit for probing
DROP_LOWER_BOUND = 49.0  # mm - lower bound during dropoff
Z_STEP = -0.05        # mm per probe step
PROBE_FEEDRATE = 300  # mm/min

# Probe-to-nozzle offset (mm)
# To calibrate: jog nozzle over a mark, note (Xn, Yn).
# Then jog probe over same mark, note (Xp, Yp).
# PROBE_OFFSET_X = Xp - Xn, PROBE_OFFSET_Y = Yp - Yn
PROBE_OFFSET_X = 9.2   # Calibrated: probe is 10mm right of nozzle
PROBE_OFFSET_Y = 7.5     # Calibrated: probe is 9.5mm behind nozzle
PROBE_OFFSET_Z = -17.5   # Calibrated: nozzle tip is 6mm above probe tip

# Nozzle pickup position correction (mm)
NOZZLE_OFFSET_X = 1.0   # X correction for nozzle pickup position
NOZZLE_OFFSET_Y = 9.5    # Y correction for nozzle pickup position
# ============================================


class WorkflowController:
    """Main workflow controller that orchestrates everything"""

    def __init__(self):
        self.arduino: ArduinoController = None
        self.printer: PrinterController = None
        self.prober: ComponentProber = None

        self.capacitors: List[Component] = []
        self.ics: List[Component] = []
        self.other_components: List[Component] = []

    def initialize(self):
        """Initialize all connections"""
        print("\n" + "="*50)
        print("INITIALIZING WORKFLOW")
        print("="*50)

        # Connect to Arduino
        self.arduino = ArduinoController(ARDUINO_PORT, BAUD_RATE)

        # Connect to printer
        self.printer = PrinterController(MOONRAKER_WS_URL)
        self.printer.connect()

        # Create prober
        self.prober = ComponentProber(
            arduino=self.arduino,
            printer=self.printer,
            safe_z=SAFE_Z,
            lower_bound=LOWER_BOUND,
            z_step=Z_STEP,
            probe_feedrate=PROBE_FEEDRATE,
            probe_offset_x=PROBE_OFFSET_X,
            probe_offset_y=PROBE_OFFSET_Y,
            probe_offset_z=PROBE_OFFSET_Z
        )

        # Home stepper to middle position (goes left first to ensure physical movement)
        print("\nHoming stepper to MIDDLE position...")
        self.arduino.set_stepper_mode()
        time.sleep(0.3)
        self.arduino.stepper_home_to_middle()
        time.sleep(0.5)
        print("Stepper ready in MIDDLE position")

        print("\nInitialization complete!")

    def shutdown(self):
        """Clean shutdown"""
        print("\n" + "="*50)
        print("SHUTTING DOWN")
        print("="*50)

        if self.arduino:
            self.arduino.vacuum_off()
            self.arduino.retract_probe()
            self.arduino.set_stepper_mode()
            time.sleep(0.3)
            self.arduino.stepper_right()
            time.sleep(1.0)
            print("Stepper moved to RIGHT position")
            self.arduino.close()
        if self.printer:
            self.printer.disconnect()

        print("Shutdown complete")

    def load_detection_results(self, detections: List[Dict]):
        """
        Load components from camera detection results.

        Args:
            detections: List of dicts with keys:
                - 'x': float (mm)
                - 'y': float (mm)
                - 'type': str (component type, e.g., 'capacitor', 'resistor')
                - 'confidence': float (optional)
        """
        self.capacitors = []
        self.ics = []
        self.other_components = []

        for det in detections:
            comp = Component(
                x=det['x'],
                y=det['y'],
                component_type=det['type'],
                confidence=det.get('confidence', 1.0)
            )

            if det['type'].lower() == 'electrolytic capacitor':
                self.capacitors.append(comp)
            elif det['type'].lower() == 'ic':
                self.ics.append(comp)
            else:
                self.other_components.append(comp)

        print(f"\nLoaded {len(self.capacitors)} capacitors")
        print(f"Loaded {len(self.ics)} ICs")
        print(f"Loaded {len(self.other_components)} other components")

    def home_and_calibrate(self):
        """Home the printer."""
        # Set stepper to middle position BEFORE any printer movement
        print("\nSetting stepper to MIDDLE position...")
        self.arduino.set_stepper_mode()
        time.sleep(0.3)
        self.arduino.stepper_middle()
        time.sleep(1.0)  # Wait for stepper to reach position
        print("Stepper in MIDDLE position")

        # Switch to BLTouch mode for probing
        print("Switching to BLTouch mode...")
        self.arduino.set_bltouch_mode()
        time.sleep(0.3)

        # Home printer (now safe since stepper is positioned)
        print("Homing printer...")
        self.printer.home()

    def probe_capacitors(self):
        """Phase 1: Probe all capacitors with stepper in middle"""
        print("\n" + "="*50)
        print("PHASE 1: PROBING CAPACITORS")
        print("Stepper position: MIDDLE")
        print("="*50)

        if not self.capacitors:
            print("No capacitors to probe!")
            return

        # Probe each capacitor
        self.prober.probe_list(self.capacitors)

        print("\n" + "="*50)
        print("CAPACITOR PROBING COMPLETE")
        print("="*50)
        print_component_table(self.capacitors)

    def probe_ics(self):
        """Probe all ICs with stepper in middle"""
        print("\n" + "="*50)
        print("PROBING ICs")
        print("Stepper position: MIDDLE")
        print("="*50)

        if not self.ics:
            print("No ICs to probe!")
            return

        # Probe each IC
        self.prober.probe_list(self.ics)

        print("\n" + "="*50)
        print("IC PROBING COMPLETE")
        print("="*50)
        print_component_table(self.ics)

    def switch_stepper_right(self):
        """Phase 2: Switch stepper to right position"""
        print("\n" + "="*50)
        print("PHASE 2: SWITCHING STEPPER TO RIGHT")
        print("="*50)

        # Wait for printer to finish all moves (reach safe Z) before switching
        print("Waiting for printer to reach safe height...")
        self.printer.send_gcode("M400", wait=True)

        self.arduino.set_stepper_mode()
        time.sleep(0.2)
        self.arduino.stepper_right()
        time.sleep(1.0)  # Wait for stepper movement
        print("Stepper now in RIGHT position")

    def pick_and_place(self):
        """Phase 3: Pick and place all probed components"""
        print("\n" + "="*50)
        print("PHASE 3: PICK AND PLACE")
        print("="*50)

        # Drop positions per component type
        DROP_CAPACITOR = (210.0, 21.0)  # Electrolytic capacitors
        DROP_IC = (340.0, 20.0)         # ICs

        # Combine capacitors and ICs into one pick list
        all_components = []
        for comp in self.capacitors:
            all_components.append(comp)
        for comp in self.ics:
            all_components.append(comp)

        for i, comp in enumerate(all_components):
            if comp.z is None:
                print(f"\nSkipping {comp.component_type} {i+1} - no Z measurement")
                continue

            # Choose drop position based on component type
            if comp.component_type.lower() == 'ic':
                drop_x, drop_y = DROP_IC
            else:
                drop_x, drop_y = DROP_CAPACITOR

            print(f"\n--- {comp.component_type} {i+1}/{len(all_components)} ---")
            print(f"Picking from X={comp.x:.2f} Y={comp.y:.2f} Z={comp.z:.2f}")
            print(f"  Drop box: X={drop_x} Y={drop_y}")

            # Turn on vacuum
            self.arduino.vacuum_on()
            time.sleep(0.3)

            # Move to safe Z
            self.printer.move_to_safe_z(SAFE_Z)

            # Move to component XY (with nozzle offset correction)
            self.printer.move_to_xy(comp.x + NOZZLE_OFFSET_X, comp.y + NOZZLE_OFFSET_Y)

            # Move down to component Z height and wait for move to complete
            self.printer.send_gcode(f"G90\nG0 Z{comp.z:.2f} F6000\nM400")

            # Wait 1 second to pick up component
            print("  Picking up component (1 second)...")
            time.sleep(1)

            # Move to safe Z and wait for move to complete
            self.printer.send_gcode(f"G90\nG0 Z{SAFE_Z:.2f} F6000\nM400", wait=True)

            # Move to drop position
            print(f"  Moving to drop position X={drop_x} Y={drop_y}")
            self.printer.send_gcode(f"G90\nG0 X{drop_x:.2f} Y{drop_y:.2f} F3000\nM400")

            # Turn off vacuum to release
            self.arduino.vacuum_off()

            # Scrape component off against box edge
            if comp.component_type.lower() == 'electrolytic capacitor':
                print("  Scraping capacitor off against box edge...")
                self.printer.send_gcode(f"G90\nG0 X210 Y15 F6000\nM400")
                self.printer.send_gcode(f"G90\nG0 Z51 F9000\nM400")
                self.printer.send_gcode(f"G90\nG0 X210 Y5 Z51 F9000\nM400")
            elif comp.component_type.lower() == 'ic':
                print("  Scraping IC off against box edge...")
                self.printer.send_gcode(f"G90\nG0 X340 Y20 F6000\nM400")
                self.printer.send_gcode(f"G90\nG0 Z41 F9000\nM400")
                self.printer.send_gcode(f"G90\nG0 X210 Y10 Z41 F9000\nM400")
                # Raise above capacitor box before traveling back
                self.printer.send_gcode(f"G90\nG0 Z{SAFE_Z:.2f} F6000\nM400")
            time.sleep(0.5)

            # Move back to safe Z
            self.printer.move_to_safe_z(SAFE_Z)

        print("\n" + "="*50)
        print("PICK AND PLACE COMPLETE")
        print("="*50)

    def get_results(self) -> Dict:
        """Get all measurement results"""
        return {
            'capacitors': components_to_xyz(self.capacitors),
            'ics': components_to_xyz(self.ics),
            'other': components_to_xyz(self.other_components)
        }

    def run(self, detections: List[Dict]):
        """
        Run the complete workflow.

        Args:
            detections: List of detection dicts from camera_detection.py

        Returns:
            Dict with 'capacitors' and 'other' lists of (x, y, z) tuples
        """
        try:
            self.initialize()

            # Load detection results
            self.load_detection_results(detections)

            # Home printer and calibrate probe height
            self.home_and_calibrate()

            # Phase 1: Probe capacitors (stepper middle)
            self.probe_capacitors()

            # Phase 2: Probe ICs (stepper middle)
            self.probe_ics()

            # Phase 3: Switch stepper to right
            self.switch_stepper_right()

            # Phase 4: Pick and place all components
            self.pick_and_place()

            # Get results
            results = self.get_results()

            print("\n" + "="*50)
            print("WORKFLOW COMPLETE")
            print("="*50)
            print(f"Capacitors picked and placed: {len(results['capacitors'])}")
            print(f"ICs picked and placed: {len(results['ics'])}")

            return results

        except Exception as e:
            print(f"\nERROR: {e}")
            raise

        finally:
            self.shutdown()


# ============================================
# Integration with camera_detection.py
# ============================================

def run_with_camera_detection(model_path: str = None, camera_id: int = 0):
    """
    Run full workflow starting with camera detection.

    This imports and uses camera_detection.py to get component coordinates,
    then probes them. Homography transform (perspective correction for angled camera)
    is loaded automatically from coordinate_transform.npz if calibrated.
    """
    from camera_detection import ComponentDetector

    if model_path is None:
        model_path = str(Path.home() / "Downloads" / "best-4.pt")

    print("\n" + "="*50)
    print("STEP 1: CAMERA DETECTION")
    print("="*50)

    # Initialize detector (coordinate transform loaded automatically)
    detector = ComponentDetector(model_path, camera_id=camera_id)

    # Run detection (press 'c' to capture, 'q' to quit)
    print("\nControls:")
    print("  'c' - Capture and detect components in current frame")
    print("  'q' - Quit and proceed to probing")
    print()

    detector.detect_components_live(confidence_threshold=0.3, show_video=True)

    # Get detected components
    detections = detector.get_detected_components()

    if not detections:
        print("No components detected! Exiting.")
        return None

    print(f"\nDetected {len(detections)} components:")
    capacitors = detector.get_components_by_type('electrolytic capacitor')
    ics = detector.get_components_by_type('IC')
    others = [c for c in detections if c['type'].lower() not in ('electrolytic capacitor', 'ic')]
    print(f"  - Electrolytic Capacitors: {len(capacitors)}")
    print(f"  - ICs: {len(ics)}")
    print(f"  - Other: {len(others)}")

    # Run probing workflow
    print("\n" + "="*50)
    print("STEP 2: PROBING WORKFLOW")
    print("="*50)

    workflow = WorkflowController()
    results = workflow.run(detections)

    return results


# ============================================
# Manual / Test Mode
# ============================================

def run_manual(detections: List[Dict] = None):
    """Run workflow with manual/test detection data"""

    if detections is None:
        # Example test data
        detections = [
            {"x": 50.0, "y": 30.0, "type": "electrolytic capacitor", "confidence": 0.95},
            {"x": 80.0, "y": 45.0, "type": "electrolytic capacitor", "confidence": 0.88},
            {"x": 120.0, "y": 60.0, "type": "electrolytic capacitor", "confidence": 0.92},
        ]

    workflow = WorkflowController()
    results = workflow.run(detections)

    print("\n=== FINAL RESULTS ===")
    print("\nCapacitor coordinates (X, Y, Z):")
    for i, (x, y, z) in enumerate(results['capacitors']):
        print(f"  {i+1}: ({x:.2f}, {y:.2f}, {z:.2f})")

    return results


# ============================================
# Entry Point
# ============================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='PCB Component Workflow')
    parser.add_argument('--test', action='store_true',
                        help='Run with test data (no camera)')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to YOLO model for camera detection')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera ID for detection')

    args = parser.parse_args()

    try:
        if args.test:
            run_manual()
        else:
            # Run full workflow with camera detection
            run_with_camera_detection(
                model_path=args.model,
                camera_id=args.camera
            )

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nFatal error: {e}")
        raise
