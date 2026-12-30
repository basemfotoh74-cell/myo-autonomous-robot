#!/usr/bin/env python3
"""Pulse the ESP32 EN line over USB, like pressing EN. It always boots disarmed."""
import fcntl
import os
import struct
import sys
import termios
import time

DTR = struct.pack('I', termios.TIOCM_DTR)
RTS = struct.pack('I', termios.TIOCM_RTS)
fd = os.open(sys.argv[1], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
try:
    # DTR stays released so the ESP32 starts its program, not its flash loader.
    fcntl.ioctl(fd, termios.TIOCMBIC, DTR)
    fcntl.ioctl(fd, termios.TIOCMBIS, RTS)
    time.sleep(0.15)
    fcntl.ioctl(fd, termios.TIOCMBIC, RTS)
finally:
    os.close(fd)
