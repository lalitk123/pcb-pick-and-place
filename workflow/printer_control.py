"""
Printer Controller
Handles 3D printer communication via Moonraker WebSocket
"""

import json
import websocket
from typing import Tuple


class PrinterController:
    """Controls the 3D printer via Moonraker WebSocket"""

    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self.ws = None
        self.message_id = 0
        self.connected = False

    def connect(self):
        """Connect to Moonraker"""
        self.ws = websocket.create_connection(self.ws_url)
        self.connected = True
        print(f"Connected to Moonraker at {self.ws_url}")

    def disconnect(self):
        """Disconnect from Moonraker"""
        if self.ws:
            self.ws.close()
            self.connected = False
            print("Disconnected from Moonraker")

    def send_gcode(self, gcode: str, wait: bool = True) -> dict:
        """Send G-code command and optionally wait for completion"""
        self.message_id += 1
        msg = {
            "jsonrpc": "2.0",
            "method": "printer.gcode.script",
            "params": {"script": gcode},
            "id": self.message_id
        }
        self.ws.send(json.dumps(msg))

        if wait:
            while True:
                response = json.loads(self.ws.recv())
                if response.get("id") == self.message_id:
                    return response
        return {}

    def home(self):
        """Home all axes"""
        print("Homing all axes...")
        self.send_gcode("G28")
        print("Homing complete")

    def move_to_safe_z(self, z_height: float, feedrate: float = 6750):
        """Move to safe Z height. Uses 1.5x feedrate when ascending."""
        _, _, current_z = self.get_position()
        if z_height > current_z:
            feedrate = feedrate * 1.5
        self.send_gcode(f"G90\nG0 Z{z_height:.2f} F{feedrate:.0f}")

    def move_to_xy(self, x: float, y: float, feedrate: float = 9000):
        """Move to XY position (assumes already at safe Z)"""
        print(f"Moving to X={x:.2f} Y={y:.2f}")
        self.send_gcode(f"G90\nG0 X{x:.2f} Y{y:.2f} F{feedrate}")

    def move_z_relative(self, dz: float, feedrate: float = 300):
        """Move Z axis relative"""
        self.send_gcode(f"G91\nG0 Z{dz:.2f} F{feedrate}")

    def move_z_continuous(self, target_z: float, feedrate: float = 300):
        """Move Z axis to absolute position without waiting (for probing)"""
        self.send_gcode(f"G90\nG0 Z{target_z:.2f} F{feedrate}", wait=False)

    def stop_and_raise(self, raise_mm: float = 10.0):
        """Stop downward motion and immediately raise Z"""
        # Send raise command - Klipper will finish current segment then execute this
        self.send_gcode(f"G91\nG0 Z{raise_mm:.1f} F6750\nG90", wait=True)

    def stop(self):
        """Stop all motion immediately by clearing move queue"""
        self.send_gcode("M400", wait=False)
        self.send_gcode("G4 P1", wait=False)

    def get_position(self) -> Tuple[float, float, float]:
        """Get current toolhead position"""
        self.message_id += 1
        msg = {
            "jsonrpc": "2.0",
            "method": "printer.objects.query",
            "params": {"objects": {"toolhead": ["position"]}},
            "id": self.message_id
        }
        self.ws.send(json.dumps(msg))

        while True:
            response = json.loads(self.ws.recv())
            if response.get("id") == self.message_id:
                pos = response["result"]["status"]["toolhead"]["position"]
                return pos[0], pos[1], pos[2]
