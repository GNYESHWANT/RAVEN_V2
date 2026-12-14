"""Fixed-step simulation clock."""
class EntityWorld:
    def __init__(self, backend, dt=0.01):
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.backend, self.dt, self.tick = backend, dt, 0
        self.pollers = []

    @property
    def time(self):
        return self.tick * self.dt

    def step(self):
        self.backend.step(self.dt)
        self.tick += 1
        return [poll(self.time) for poll in self.pollers]
