import asyncio
import json
import math
import socket
from lighttrack_control.domain.events import Event
import time
from lighttrack_control.domain.geometry import adjust_bbox_to_16_9

class JsonUDPListener(asyncio.DatagramProtocol):
    def __init__(self, bus):
        self.bus = bus
        print("nsu listener init")

    def datagram_received(self, data, addr):
        try:
            message = data.decode('utf-8')
            parsed = json.loads(message)

            print(parsed)
            
            # A zero x-coordinate is valid, including for an empty stop ROI.
            keys = ("squareX", "squareY", "squareWidth", "squareHeight",
                    "windowWidth", "windowHeight")
            if not isinstance(parsed, dict):
                return
            if parsed.get("label") == "Zoom":
                # Preserve the packet for a future camera-specific subscriber.
                asyncio.create_task(
                    self.bus.publish("zoom_request", Event(time.monotonic(), parsed))
                )
                return
            if all(key in parsed for key in keys):
                if any(isinstance(parsed[key], bool) or not math.isfinite(float(parsed[key]))
                       for key in keys):
                    return
                # Create the event and push to bus immediately
                # We use create_task to ensure the listener stays non-blocking
                asyncio.create_task(
                    self.bus.publish("roi_update", Event(time.monotonic(), parsed))
                )
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError, OverflowError):
            pass

def send_json_to_server(json_data, server_address, server_port):
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.sendto(json_data.encode('utf-8'), (server_address, server_port))
        sock.close()
    except Exception as e:
        print(f"An error occurred: {e}")
