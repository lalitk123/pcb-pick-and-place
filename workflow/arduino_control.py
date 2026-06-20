"""
Arduino Controller
Handles stepper motor and BLTouch probe communication
"""

import serial
import time


class ArduinoController:
    """Controls the Arduino (stepper + BLTouch)"""

    def __init__(self, port: str, baud: int = 115200):
        self.ser = serial.Serial(port, baud, timeout=1, write_timeout=1)
        time.sleep(2)  # Wait for Arduino reset
        self.ser.reset_input_buffer()
        print(f"Arduino connected on {port}")

    def send_command(self, cmd: str) -> str:
        """Send command and wait for response"""
        self.ser.reset_input_buffer()
        self.ser.write(cmd.encode())
        time.sleep(0.1)
        response = ""
        while self.ser.in_waiting:
            response += self.ser.read(self.ser.in_waiting).decode(errors='ignore')
        return response.strip()

    def set_bltouch_mode(self):
        """Enable BLTouch probing mode"""
        response = self.send_command('b')
        print(f"BLTouch mode: {response}")
        return response

    def set_stepper_mode(self):
        """Enable stepper control mode"""
        response = self.send_command('s')
        print(f"Stepper mode: {response}")
        return response

    def stepper_left(self):
        """Move stepper to left position"""
        response = self.send_command('l')
        print(f"Stepper left: {response}")
        return response

    def stepper_middle(self):
        """Move stepper to middle position"""
        response = self.send_command('m')
        print(f"Stepper middle: {response}")
        return response

    def stepper_home_to_middle(self):
        """Home stepper from right position to middle"""
        print("Moving stepper from RIGHT to MIDDLE...")
        response = self.send_command('m')
        time.sleep(1.5)  # Wait for movement
        print(f"Stepper at middle: {response}")
        return response

    def stepper_right(self):
        """Move stepper to right position"""
        response = self.send_command('r')
        print(f"Stepper right: {response}")
        return response

    def stepper_step_up(self, count=5):
        """Step up N times (5 steps per command)"""
        for _ in range(count):
            self.send_command('+')
        print(f"Stepper stepped up {count * 5} steps")

    def stepper_step_down(self, count=5):
        """Step down N times (5 steps per command)"""
        for _ in range(count):
            self.send_command('-')
        print(f"Stepper stepped down {count * 5} steps")

    def deploy_probe(self):
        """Deploy BLTouch probe"""
        response = self.send_command('d')
        print(f"Probe deployed: {response}")
        return response

    def retract_probe(self):
        """Retract BLTouch probe"""
        response = self.send_command('u')
        print(f"Probe retracted: {response}")
        return response

    def reset_probe(self, timeout: float = 5.0):
        """Reset BLTouch probe and wait for ready confirmation from Arduino"""
        self.ser.reset_input_buffer()
        self.ser.write(b'p')
        # Wait for 'R' confirmation byte
        start = time.time()
        while time.time() - start < timeout:
            if self.ser.in_waiting:
                b = self.ser.read(1)
                if b == b'R':
                    # Clear any remaining bytes
                    time.sleep(0.1)
                    self.ser.reset_input_buffer()
                    print("Probe reset and ready")
                    return True
            time.sleep(0.01)
        print("WARNING: Probe reset timeout - no ready signal received")
        return False

    def vacuum_on(self):
        """Turn vacuum ON"""
        response = self.send_command('v')
        print(f"Vacuum: {response}")
        return response

    def vacuum_off(self):
        """Turn vacuum OFF"""
        response = self.send_command('x')
        print(f"Vacuum: {response}")
        return response

    def check_trigger(self) -> bool:
        """Check if trigger byte received (non-blocking)"""
        if self.ser.in_waiting:
            b = self.ser.read(1)
            if b == b'T':
                return True
        return False

    def wait_for_trigger(self, timeout: float = 30.0) -> bool:
        """Wait for BLTouch trigger signal"""
        start = time.time()
        while time.time() - start < timeout:
            if self.check_trigger():
                return True
            time.sleep(0.001)
        return False

    def flush_input(self):
        """Clear serial input buffer"""
        self.ser.reset_input_buffer()

    def close(self):
        """Close serial connection"""
        self.ser.close()
        print("Arduino disconnected")
