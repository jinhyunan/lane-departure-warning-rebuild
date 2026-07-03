from dataclasses import dataclass

from ldw_rebuild.geometry import Point


@dataclass
class FadingMemory1D:
    position: float = 0.0
    velocity: float = 0.0

    def predict(self, ts_ms: int) -> float:
        return self.position + self.velocity * ts_ms

    def update(self, measurement: float, beta: float, epsilon: float, ts_ms: int) -> tuple[float, bool]:
        previous_position = self.position
        predicted = self.predict(ts_ms)
        innovation = measurement - predicted
        valid = abs(innovation) <= epsilon
        if valid:
            gain_g = 1 - beta * beta
            gain_h = (1 - beta) * (1 - beta)
            self.position = predicted + gain_g * innovation
            self.velocity = self.velocity + (gain_h / ts_ms) * innovation
        else:
            self.position = measurement
            self.velocity = (measurement - previous_position) / ts_ms
        return self.position, valid


@dataclass
class VanishingPointFilter:
    initial: Point | None = None

    def __post_init__(self) -> None:
        point = self.initial or Point(0.0, 0.0)
        self.x_filter = FadingMemory1D(point.x, 0.0)
        self.y_filter = FadingMemory1D(point.y, 0.0)
        self.initialized = self.initial is not None

    def update(
        self,
        measurement: Point,
        beta_x: float,
        beta_y: float,
        epsilon: float,
        ts_ms: int,
    ) -> tuple[Point, bool]:
        if not self.initialized:
            self.x_filter = FadingMemory1D(measurement.x, 0.0)
            self.y_filter = FadingMemory1D(measurement.y, 0.0)
            self.initialized = True
            return measurement, True

        x, valid_x = self.x_filter.update(measurement.x, beta_x, epsilon, ts_ms)
        y, valid_y = self.y_filter.update(measurement.y, beta_y, epsilon, ts_ms)
        return Point(x, y), valid_x and valid_y

