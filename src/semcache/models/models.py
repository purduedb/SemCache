from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_core.core_schema import ValidationInfo


class ModelConfig(BaseModel):
    base_url: str
    model: str
    secret: str


class RowData(BaseModel):
    id: str
    data: dict[str, str]


class TableData(BaseModel):
    attributes: list[str]
    ids: Optional[list[str]] = None
    data: list[list[Any]]

    @field_validator("data")
    @classmethod
    def check_shape(cls, v, info: ValidationInfo):
        ids = info.data.get("ids")
        if ids is not None and len(v) != len(ids):
            raise ValueError(f"length {len(ids)} of ids should match with data")
        attributes = info.data.get("attributes")
        if attributes is not None and any(len(row) != len(attributes) for row in v):
            raise ValueError(f"each data item must have length {len(attributes)}")
        return v

    @classmethod
    def from_rows(cls, rows: list[RowData]) -> "TableData":
        if not rows:
            return cls(attributes=[], ids=[], data=[])
        attributes = list(rows[0].data.keys())
        return cls(
            attributes=attributes,
            ids=[row.id for row in rows],
            data=[[row.data[attr] for attr in attributes] for row in rows],
        )


Rows = list[RowData] | TableData


def as_table(rows: Rows) -> TableData:
    return rows if isinstance(rows, TableData) else TableData.from_rows(rows)


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    calls: int
    is_cached: bool = False


class OperatorResult(BaseModel):
    data: TableData
    usage: Usage
    details: Optional[dict[str, Any]] = None


class FilterRequest(BaseModel):
    model: ModelConfig
    inst: str
    rows: Rows
    forced: bool = False

    @property
    def table(self) -> TableData:
        return as_table(self.rows)


class ProjectRequest(FilterRequest):
    output_schema: dict[str, str]


class JoinRequest(BaseModel):
    model: ModelConfig
    inst: str
    pairs: Rows
    forced: bool = False

    def as_filter(self) -> FilterRequest:
        return FilterRequest(model=self.model, inst=self.inst, rows=self.pairs, forced=self.forced)


class BatchFilterOp(FilterRequest):
    op: Literal["filter"] = "filter"
    model: Optional[ModelConfig] = None


class BatchProjectOp(ProjectRequest):
    op: Literal["project"] = "project"
    model: Optional[ModelConfig] = None


class BatchJoinOp(JoinRequest):
    op: Literal["join"] = "join"
    model: Optional[ModelConfig] = None


BatchOp = Annotated[Union[BatchFilterOp, BatchProjectOp, BatchJoinOp], Field(discriminator="op")]


class BatchMode(str, Enum):
    serial = "serial"
    batched = "batched"


class BatchSchedule(str, Enum):
    arrival = "arrival"
    smith = "smith"
    llm = "llm"


class BatchPlanning(str, Enum):
    sequential = "sequential"
    parallel = "parallel"
    rule = "rule"
    joint = "joint"
    hybrid = "hybrid"


class BatchRequest(BaseModel):
    ops: list[BatchOp]
    mode: BatchMode = BatchMode.serial
    window: int = Field(4, ge=1)
    planning: BatchPlanning = BatchPlanning.sequential
    schedule: BatchSchedule = BatchSchedule.arrival
    planning_workers: Optional[int] = Field(None, ge=1)
    stream: bool = False
    model: Optional[ModelConfig] = None

    @model_validator(mode="after")
    def check_schedule(self):
        joint = self.mode == BatchMode.batched and self.planning in (BatchPlanning.joint, BatchPlanning.hybrid)
        if self.schedule == BatchSchedule.llm and not joint:
            raise ValueError('schedule="llm" needs mode="batched" and planning="joint" or "hybrid"')
        return self

    @model_validator(mode="after")
    def fill_models(self):
        for i, op in enumerate(self.ops):
            if op.model is None:
                if self.model is None:
                    raise ValueError(f"ops[{i}] has no model and the batch sets no default model")
                op.model = self.model
        return self
