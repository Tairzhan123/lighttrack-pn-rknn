"""Serial output for the analog zoom camera using Pelco-D, 8N1."""
import logging
import threading

from lighttrack_control.infrastructure.ptz.pelco_d import zoom_packet

logger = logging.getLogger(__name__)


class AnalogZoomCamera:
    def __init__(self, config):
        self.config = config
        self._serial = None
        self._lock = threading.Lock()

    def open(self):
        # The optional camera never imports pySerial or opens a port when disabled.
        import serial

        self._serial = serial.Serial(self.config.device, baudrate=self.config.baud,
            bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE, timeout=0, write_timeout=0.2)
        logger.info('Analog zoom camera: %s, %s baud, Pelco-D address %s',
                    self.config.device, self.config.baud, self.config.address)

    def zoom(self, direction):
        packet = zoom_packet(self.config.address, direction)
        with self._lock:
            if self._serial is None:
                raise RuntimeError('PTZ serial port is not open')
            written = self._serial.write(packet)
            if written != len(packet):
                raise OSError(f'Incomplete Pelco-D write: {written}/{len(packet)} bytes')

    def close(self):
        with self._lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                finally:
                    self._serial = None
