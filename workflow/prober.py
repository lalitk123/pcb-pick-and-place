"""
Component Prober
Handles Z-height probing for components
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .arduino_control import ArduinoController
from .printer_control import PrinterController


@dataclass
class Component:
    """Represents a detected component"""
    x: float  # mm
    y: float  # mm
    z: Optional[float] = None  # mm (measured by probe)
    component_type: str = ""
    confidence: float = 0.0


class ComponentProber:
    """Probes components to measure Z heights"""

    def __init__(
        self,
        arduino: ArduinoController,
        printer: PrinterController,
        safe_z: float = 50.0,
        lower_bound: float = 5.0,
        z_step: float = -0.05,
        probe_feedrate: float = 300,
        probe_offset_x: float = 0.0,
        probe_offset_y: float = 0.0,
        probe_offset_z: float = 0.0
    ):
        self.arduino = arduino
        self.printer = printer
        self.safe_z = safe_z
        self.lower_bound = lower_bound
        self.z_step = z_step
        self.probe_feedrate = probe_feedrate
        self.probe_offset_x = probe_offset_x
        self.probe_offset_y = probe_offset_y
        self.probe_offset_z = probe_offset_z
        self.slow_z_threshold = 115.0  # Default, can be overridden

    def probe_single(self, component: Component) -> float:
        """
        Probe a single component to measure its Z height.

        Uses chunked moves for smooth but stoppable probing.
        Each chunk is 1mm, sent without waiting, with trigger checks between.

        Returns:
            The measured Z height in mm
        """
        # Apply probe-to-nozzle offset so the probe (not nozzle) lands on the component
        # Offset = probe - nozzle, so nozzle needs to go to component - offset
        probe_x = component.x - self.probe_offset_x
        probe_y = component.y - self.probe_offset_y

        print(f"\nProbing {component.component_type} at X={component.x:.2f} Y={component.y:.2f}"
              f" (probe moves to X={probe_x:.2f} Y={probe_y:.2f})")

        # Move to safe Z first
        self.printer.move_to_safe_z(self.safe_z)

        # Move to offset position so probe is over the component
        self.printer.move_to_xy(probe_x, probe_y)

        # Clear any pending serial data
        self.arduino.flush_input()

        # Two-speed probing:
        # Phase 1: Normal descent (0.5mm chunks, F300) until Z=45
        # Phase 2: Slow descent (0.1mm chunks, F100) below Z=45 for precision
        SLOW_Z_THRESHOLD = self.slow_z_threshold
        FAST_CHUNK = 1.0
        FAST_FEEDRATE = 6000
        SLOW_CHUNK = 0.1
        SLOW_FEEDRATE = 150

        current_target = self.safe_z
        triggered = False
        trigger_z = None
        in_slow_mode = False

        print(f"  Probing: Z{self.safe_z:.1f} -> Z{self.lower_bound:.1f}")

        while current_target > self.lower_bound:
            # Switch speed based on current Z
            if current_target <= SLOW_Z_THRESHOLD:
                chunk = SLOW_CHUNK
                feedrate = SLOW_FEEDRATE
                if not in_slow_mode:
                    print(f"  Slow mode: 0.1mm chunks @ F100")
                    in_slow_mode = True
            else:
                chunk = FAST_CHUNK
                feedrate = FAST_FEEDRATE

            # Calculate next target
            current_target = max(current_target - chunk, self.lower_bound)

            # Send move and WAIT for it to complete
            self.printer.send_gcode(
                f"G90\nG0 Z{current_target:.2f} F{feedrate}", wait=True
            )

            # Check trigger after each chunk completes
            if self.arduino.check_trigger():
                triggered = True
                # Record position before raising
                x, y, trigger_z = self.printer.get_position()
                # Immediately raise Z
                self.printer.stop_and_raise(10.0)
                break

        if triggered:
            # Convert probe Z to nozzle Z for pickup
            # Probe tip is higher than nozzle, so nozzle needs to go lower
            nozzle_z = trigger_z - self.probe_offset_z
            component.z = nozzle_z
            print(f"  TRIGGERED at Z={trigger_z:.2f} mm (probe)")
            print(f"  Nozzle pickup Z={nozzle_z:.2f} mm (offset by {self.probe_offset_z:.1f})")
        else:
            print(f"  ERROR: Lower bound reached without trigger!")
            component.z = None  # Mark as failed — do not pick up

        # Move back to safe height
        self.printer.move_to_safe_z(self.safe_z)

        # Reset BLTouch and wait for ready confirmation
        self.arduino.reset_probe()

        return component.z

    def probe_list(self, components: List[Component]) -> List[Component]:
        """
        Probe a list of components.

        Returns:
            The same list with Z values filled in
        """
        for i, comp in enumerate(components):
            print(f"\n--- Component {i+1}/{len(components)} ---")
            self.probe_single(comp)

        return components


def components_to_xyz(components: List[Component]) -> List[Tuple[float, float, float]]:
    """Convert list of Components to list of (x, y, z) tuples"""
    return [(c.x, c.y, c.z) for c in components if c.z is not None]


def print_component_table(components: List[Component]):
    """Print a formatted table of component measurements"""
    print("\n=== Component Measurements ===")
    print(f"{'#':<4} {'Type':<15} {'X (mm)':<10} {'Y (mm)':<10} {'Z (mm)':<10}")
    print("-" * 55)
    for i, comp in enumerate(components):
        z_str = f"{comp.z:.2f}" if comp.z is not None else "N/A"
        print(f"{i+1:<4} {comp.component_type:<15} {comp.x:<10.2f} {comp.y:<10.2f} {z_str:<10}")
