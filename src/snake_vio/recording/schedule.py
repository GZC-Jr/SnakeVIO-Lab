"""Exact integer scheduling; nanosecond rounding error is at most 0.5 ns."""
from fractions import Fraction


class Schedule:
    def __init__(self, physics_hz, rates, duration_s, physics_dt_s=None, phases=None):
        self.hz = int(physics_hz)
        if self.hz != physics_hz or self.hz <= 0:
            raise ValueError("Physics frequency must be a positive integer")
        self.clock_dt = Fraction(str(physics_dt_s)) if physics_dt_s is not None else Fraction(1, self.hz)
        if self.clock_dt <= 0:
            raise ValueError("Physics clock step must be positive")
        self.periods = {}
        self.phases = phases or {}
        for name, rate in rates.items():
            if int(rate) != rate or rate <= 0 or self.hz % int(rate):
                raise ValueError(f"{name}: frequency must divide physics frequency")
            self.periods[name] = self.hz // int(rate)
        steps = Fraction(str(duration_s)) * self.hz
        if steps.denominator != 1 or steps <= 0:
            raise ValueError("Duration must contain a positive integral number of physics steps")
        self.steps = int(steps)
        if any(self.steps % period for period in self.periods.values()):
            raise ValueError("Duration must contain complete sample periods")

    def due(self, name, step):
        return step > 0 and (step - self.phases.get(name, 0)) % self.periods[name] == 0

    def sample_steps(self, name):
        first = self.phases.get(name, 0) % self.periods[name] or self.periods[name]
        return range(first, self.steps + 1, self.periods[name])

    def timestamp_ns(self, step):
        value = int(step) * self.clock_dt * 1_000_000_000
        return (2 * value.numerator + value.denominator) // (2 * value.denominator)

    def count(self, name):
        return len(self.sample_steps(name))
