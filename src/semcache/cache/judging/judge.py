from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from typesafe_sdk import Choice

from semcache.cache.core.config import StatefulConfig
from semcache.cache.core.llm import UsageMeter
from semcache.models.models import ModelConfig


class Judge:
    name = "judge"

    def __init__(self, cfg: StatefulConfig):
        self.cfg = cfg
        self.available = False
        self.model_version: str | None = None

    @property
    def label(self) -> str:
        raise NotImplementedError

    def bind(self, model_config: ModelConfig | None) -> "Judge":
        return self

    def ask(self, state: dict, questions: dict[str, str], meter: UsageMeter) -> dict[str, float] | None:
        raise NotImplementedError

    def ask_choice(
        self, state: dict, questions: dict[str, Choice], meter: UsageMeter
    ) -> dict[str, dict[str, float]] | None:
        raise NotImplementedError

    def _parallel(self, fn: Callable, jobs: list[tuple[dict, Any]], meter: UsageMeter) -> list:
        if not jobs:
            return []
        if not self.available:
            return [None] * len(jobs)
        with ThreadPoolExecutor(max_workers=self.cfg.jev_workers) as pool:
            return list(pool.map(lambda job: fn(job[0], job[1], meter), jobs))

    def ask_many(self, jobs: list[tuple[dict, dict[str, str]]], meter: UsageMeter) -> list[dict[str, float] | None]:
        return self._parallel(self.ask, jobs, meter)

    def ask_choice_many(
        self,
        jobs: list[tuple[dict, dict[str, Choice]]],
        meter: UsageMeter,
    ) -> list[dict[str, dict[str, float]] | None]:
        return self._parallel(self.ask_choice, jobs, meter)


def make_judge(cfg: StatefulConfig) -> Judge:
    if cfg.judge == "llm":
        from semcache.cache.judging.llm_judge import LLMJudge

        return LLMJudge(cfg)
    from semcache.cache.judging.jev import JevJudge

    return JevJudge(cfg)
