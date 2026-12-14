"""Backend contract. Raycasts return distance in metres, or None for a miss."""
from abc import ABC, abstractmethod

class PhysicsBackend(ABC):
    @abstractmethod
    def step(self, dt: float) -> None: ...

    @abstractmethod
    def raycast(self, origin, direction) -> float | None: ...
