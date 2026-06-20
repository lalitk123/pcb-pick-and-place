import websocket
import json
import serial
import time
import threading

# ================== CONFIG ==================
MOONRAKER_WS_URL = "ws://a.local/websocket"  # Pi hostname or IP
ARDUINO_PORT = "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG02C0DD-if00-port0"  # macOS serial port
BAUD_RATE = 115200

Z_STEP = -0.05        # mm per step
FEEDRATE = 300        # mm/min
UP_DISTANCE = 50.0    # mm
LOWER_BOUND = 10.0    # mm safety limit
# Command to send when sensor triggers. Default is a non-emergency quick-stop (`M410`).
# Change to `M112` only if you explicitly want an emergency stop.
STOP_COMMAND = "M400\nM80"
# ============================================

current_step = -1
sensor_triggered = False
trigger_height = None
probing_state = "home"
bg_running = False
ws = None  # <<< added so listener can stop printer immediately

# ---------- Serial ----------
ser = serial.Serial(
    ARDUINO_PORT,
    BAUD_RATE,
    timeout=0,
    write_timeout=0
)
time.sleep(2)  # allow Arduino auto-reset
ser.reset_input_buffer()  # flush any garbage from Arduino boot

# ---------- G-code helpers ----------
def z_move_command(step_id):
    return {
        "jsonrpc": "2.0",
        "method": "printer.gcode.script",
        "params": {
            "script": f"G91\nG0 Z{Z_STEP} F{FEEDRATE}"
        },
        "id": step_id
    }

home_command = {
    "jsonrpc": "2.0",
    "method": "printer.gcode.script",
    "params": {"script": "G28"},
    "id": 0
}

# ---------- Background serial listener ----------
def serial_listener():
    global sensor_triggered, bg_running, ws

    while bg_running:
        if ser.in_waiting:
            b = ser.read(1)
            if b == b'T':
                print(">>> SENSOR TRIGGER RECEIVED")
                sensor_triggered = True

                # <<< STOP - clear movement queue >>>
                if ws is not None:
                    ws.send(json.dumps({
                        "jsonrpc": "2.0",
                        "method": "printer.gcode.script",
                        "params": {"script": STOP_COMMAND}
                    }))

                break

        # removed 2 ms delay for max responsiveness


# ---------- WebSocket callbacks ----------
def on_open(sock):
    global bg_running, current_step, ws
    ws = sock

    print("Connected to Moonraker")

    # Flush any triggers that occurred before we're ready
    ser.reset_input_buffer()

    bg_running = True
    current_step = -1

    threading.Thread(
        target=serial_listener,
        daemon=True
    ).start()

    ws.send(json.dumps(home_command))

def on_message(ws, message):
    global current_step, probing_state, trigger_height

    try:
        data = json.loads(message)
    except:
        return

    if "id" not in data:
        return

    if data["id"] == 0:
        print("Homed. Moving up.")
        probing_state = "up"
        current_step = 1

        ws.send(json.dumps({
            "jsonrpc": "2.0",
            "method": "printer.gcode.script",
            "params": {
                "script": f"G90\nG0 Z{UP_DISTANCE} F{FEEDRATE}"
            },
            "id": current_step
        }))
        return

    if data["id"] == current_step:

        if probing_state == "up":
            probing_state = "probe"
            current_step = 1
            ws.send(json.dumps(z_move_command(current_step)))
            return

        if probing_state == "probe":
            if sensor_triggered:
                current_z = UP_DISTANCE + current_step * Z_STEP
                trigger_height = current_z
                print(f"\n=== PROBE TRIGGERED ===")
                print(f"Height: {trigger_height:.2f} mm")
                ws.close()
                return

            current_step += 1
            current_z = UP_DISTANCE + current_step * Z_STEP

            if current_z <= LOWER_BOUND:
                print("ERROR: Lower bound reached")
                ws.close()
                return

            ws.send(json.dumps(z_move_command(current_step)))

def on_close(ws, code, msg):
    global bg_running
    bg_running = False
    ser.close()
    print("WebSocket closed")

def on_error(ws, error):
    print("WebSocket error:", error)

# ---------- Run ----------
if __name__ == "__main__":
    ws = websocket.WebSocketApp(
        MOONRAKER_WS_URL,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close
    )
    ws.run_forever()
