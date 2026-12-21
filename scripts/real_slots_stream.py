"""Один прогноз в полёте. Фоновый поток не получает ни шины, ни камеры, ни окна."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

MAX_AGE = 0.45


class Inference:
    """Один запрос в полёте. Исполнитель может ждать прогноз только до MAX_AGE."""

    def __init__(self, enabled, clock=perf_counter):
        self.clock = clock
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="slots-rtc") if enabled else None
        self.future = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.pool:
            # Владелец Model закрывает отдельный процесс, в том числе при обрыве IPC.
            self.pool.shutdown(wait=False, cancel_futures=True)

    def start(self, model, img, q, tick, loc, stamp, *, prefix=None, delay=0):
        if self.future is not None or not self.pool:
            raise RuntimeError("Повторный запуск запроса RTC")
        self.stamp = stamp
        self.started = self.clock()
        # Снимок наблюдения должен оставаться неизменным до отправки в GPU-процесс.
        frame, state = img.copy(), q.copy()
        params = dict(prefix=prefix.copy(), delay=delay) if delay else {}

        def infer():
            result = model.query(frame, state, tick, loc, **params)
            return result, self.clock()

        self.future = self.pool.submit(infer)

    def poll(self):
        """Вызывать и на удержании цели. Ошибки передаются до следующей записи."""
        if self.future is None:
            return True
        ready = self.future.done()
        end = self.future.result()[1] if ready else self.clock()
        if not 0 <= end - self.stamp < MAX_AGE:
            raise RuntimeError("Запоздал прогноз slots-4")
        return ready

    def take(self, pump):
        boundary = self.clock()
        while not self.poll():
            pump()
        pred, finished = self.future.result()
        self.future = None
        return pred, dict(
            latency_ms=round(1000 * (finished - self.started), 3),
            wait_ms=round(1000 * max(0.0, finished - boundary), 3),
            margin_ms=round(1000 * (boundary - finished), 3),
            age_ms=round(1000 * (self.clock() - self.stamp), 3),
        )
