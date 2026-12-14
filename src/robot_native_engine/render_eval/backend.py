"""Renderer contract: capture returns a calibrated CameraFrame in optical coordinates."""
from abc import ABC, abstractmethod

class Renderer(ABC):
    @abstractmethod
    def capture(self, name, timestamp): ...
