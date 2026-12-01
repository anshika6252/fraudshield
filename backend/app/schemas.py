from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]
NonNegativeNumber = Annotated[FiniteNumber, Field(ge=0)]


class TransactionInput(BaseModel):
    """Feature values from a creditcard.csv row, with the label removed."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    Time: NonNegativeNumber
    Amount: NonNegativeNumber
    V1: FiniteNumber
    V2: FiniteNumber
    V3: FiniteNumber
    V4: FiniteNumber
    V5: FiniteNumber
    V6: FiniteNumber
    V7: FiniteNumber
    V8: FiniteNumber
    V9: FiniteNumber
    V10: FiniteNumber
    V11: FiniteNumber
    V12: FiniteNumber
    V13: FiniteNumber
    V14: FiniteNumber
    V15: FiniteNumber
    V16: FiniteNumber
    V17: FiniteNumber
    V18: FiniteNumber
    V19: FiniteNumber
    V20: FiniteNumber
    V21: FiniteNumber
    V22: FiniteNumber
    V23: FiniteNumber
    V24: FiniteNumber
    V25: FiniteNumber
    V26: FiniteNumber
    V27: FiniteNumber
    V28: FiniteNumber
