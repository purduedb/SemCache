import random
import threading

from semcache.cache.catalog.store import StatefulStore
from semcache.cache.core.config import StatefulConfig
from semcache.cache.execution.execute import PlanInput, PlannedOp, Speculation, StatefulExecutor
from semcache.cache.execution.verify import SelfCheck
from semcache.cache.judging.judge import make_judge
from semcache.models.models import ModelConfig, OperatorResult, TableData


class StatefulCache:
    def __init__(self, cfg: StatefulConfig | None = None):
        self.cfg = cfg or StatefulConfig()
        self.store = StatefulStore(self.cfg.db_path)
        self.judge = make_judge(self.cfg)
        self._executor = StatefulExecutor(self.store, self.cfg, self.judge)
        self.lock = threading.RLock()

    def filter(self, model_config: ModelConfig, inst: str, data: TableData) -> OperatorResult:
        with self.lock:
            return self._executor.run(PlanInput("filter", model_config, inst, data))

    def project(
        self, model_config: ModelConfig, inst: str, data: TableData, output_schema: dict[str, str]
    ) -> OperatorResult:
        with self.lock:
            return self._executor.run(PlanInput("project", model_config, inst, data, output_schema))

    def start_check(self, inp: PlanInput) -> SelfCheck | None:
        with self.lock:
            return self._executor.start_check(inp)

    def plan(self, inp: PlanInput, spec: Speculation | None = None) -> PlannedOp:
        with self.lock:
            return self._executor.plan(inp, spec)

    def speculate(
        self,
        inputs: list[PlanInput],
        wrap=None,
        workers: int | None = None,
        mode: str = "parallel",
        wrap_window=None,
        order: bool = False,
    ) -> list[Speculation | None]:
        with self.lock:
            return self._executor.speculate(inputs, wrap, workers, mode, wrap_window, order)

    def remaining(self, planned: PlannedOp) -> dict[str, int]:
        with self.lock:
            return self._executor.remaining(planned)

    def pending_work(self, planned: PlannedOp) -> tuple[set, set]:
        with self.lock:
            return self._executor.pending_work(planned)

    def execute(self, planned: PlannedOp) -> OperatorResult:
        with self.lock:
            return self._executor.execute(planned)

    def clear(self) -> None:
        with self.lock:
            self.store.reset()
            self._executor.rng = random.Random(self.cfg.seed)
            self.judge.model_version = None


stateful_cache = StatefulCache()

__all__ = ["PlanInput", "PlannedOp", "Speculation", "StatefulCache", "StatefulConfig", "stateful_cache"]
