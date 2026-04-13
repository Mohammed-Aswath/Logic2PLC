from __future__ import annotations

import re
from enum import Enum
from typing import List, Union

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr
from pydantic import field_validator, model_validator


IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class VariableType(str, Enum):
    BOOL = "BOOL"
    REAL = "REAL"
    INT = "INT"
    DINT = "DINT"
    TIME = "TIME"


class VariableRole(str, Enum):
    INPUT = "input"
    OUTPUT = "output"
    INTERNAL = "internal"


class ComparisonOperator(str, Enum):
    GT = "GT"
    GE = "GE"
    LT = "LT"
    LE = "LE"
    EQ = "EQ"
    NE = "NE"


class ConditionType(str, Enum):
    SIMPLE = "SIMPLE"


class JoinOperator(str, Enum):
    AND = "AND"
    OR = "OR"


class Variable(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str
    type: VariableType
    role: VariableRole

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid variable name '{value}'")
        return value


class Operand(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    var: str
    op: ComparisonOperator
    value: Union[StrictBool, StrictInt, StrictFloat, StrictStr]

    @field_validator("var")
    @classmethod
    def validate_var_name(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid operand variable name '{value}'")
        return value


class Condition(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str
    type: ConditionType = ConditionType.SIMPLE
    operands: List[Operand] = Field(min_length=1)
    join: JoinOperator = JoinOperator.AND

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid condition id '{value}'")
        return value


class LogicAction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    set: str
    to: Union[StrictBool, StrictInt, StrictFloat, StrictStr]

    @field_validator("set")
    @classmethod
    def validate_target_name(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid assignment target '{value}'")
        return value


class LogicRule(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        populate_by_name=True,
    )

    if_condition: str = Field(alias="if")
    then_action: LogicAction = Field(alias="then")

    @field_validator("if_condition")
    @classmethod
    def validate_if_reference(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid condition reference '{value}'")
        return value


class PLCProgram(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    program_name: str
    variables: List[Variable] = Field(min_length=1)
    conditions: List[Condition] = Field(min_length=1)
    logic: List[LogicRule] = Field(min_length=1)

    @field_validator("program_name")
    @classmethod
    def validate_program_name(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid program name '{value}'")
        return value

    @model_validator(mode="after")
    def validate_references(self) -> "PLCProgram":
        variable_map = {}
        for variable in self.variables:
            if variable.name in variable_map:
                raise ValueError(f"Duplicate variable name '{variable.name}'")
            variable_map[variable.name] = variable

        condition_ids = set()
        for condition in self.conditions:
            if condition.id in condition_ids:
                raise ValueError(f"Duplicate condition id '{condition.id}'")
            condition_ids.add(condition.id)

            for operand in condition.operands:
                if operand.var not in variable_map:
                    raise ValueError(
                        f"Condition '{condition.id}' references unknown variable '{operand.var}'"
                    )

        for rule in self.logic:
            if rule.if_condition not in condition_ids:
                raise ValueError(
                    f"Logic rule references unknown condition '{rule.if_condition}'"
                )

            if rule.then_action.set not in variable_map:
                raise ValueError(
                    f"Logic rule assigns to unknown variable '{rule.then_action.set}'"
                )

            if variable_map[rule.then_action.set].role == VariableRole.INPUT:
                raise ValueError(
                    f"Logic rule cannot assign to input variable '{rule.then_action.set}'"
                )

        return self


def validate_ir(data: dict) -> PLCProgram:
    """Validate and normalize IR payload into PLCProgram."""
    return PLCProgram.model_validate(data)
