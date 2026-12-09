"""Pelco-D 5.0.1, sections 2 and 3.1: seven-byte motion commands."""


def zoom_packet(address, direction):
    """Encode tele (+1), wide (-1), or motion stop (0)."""
    if type(address) is not int or not 1 <= address <= 255:
        raise ValueError('Pelco-D address must be from 1 to 255')
    if isinstance(direction, bool) or direction not in (-1, 0, 1):
        raise ValueError('Zoom direction must be -1, 0, or 1')
    command = {1: 0x20, -1: 0x40, 0: 0x00}[direction]
    payload = bytes((address, 0x00, command, 0x00, 0x00))
    return b'\xff' + payload + bytes((sum(payload) & 0xff,))
