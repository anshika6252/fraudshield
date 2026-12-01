import json

import pytest
from pydantic import ValidationError

from app.schemas import TransactionInput


@pytest.fixture
def transaction() -> dict[str, float]:
    return {"Time": 0, "Amount": 12.5, **{f"V{i}": -0.25 for i in range(1, 29)}}


def test_accepts_dataset_features_in_json(transaction: dict[str, float]) -> None:
    transaction["Amount"] = 0
    validated = TransactionInput.model_validate_json(json.dumps(transaction))
    assert validated.model_dump() == transaction


@pytest.mark.parametrize("field", ["Time", "Amount", *(f"V{i}" for i in range(1, 29))])
def test_all_features_are_required(transaction: dict[str, float], field: str) -> None:
    del transaction[field]
    with pytest.raises(ValidationError) as error:
        TransactionInput.model_validate(transaction)
    assert error.value.errors()[0]["type"] == "missing"


@pytest.mark.parametrize("field", ["Class", "unexpected"])
def test_rejects_extra_fields(transaction: dict[str, float], field: str) -> None:
    with pytest.raises(ValidationError) as error:
        TransactionInput.model_validate({**transaction, field: 0})
    assert error.value.errors()[0]["type"] == "extra_forbidden"


@pytest.mark.parametrize("field", ["Time", "Amount", "V1", "V28"])
@pytest.mark.parametrize(
    "invalid", [True, False, "bad", "1.5", None, float("nan"), float("inf"), -float("inf")]
)
def test_rejects_non_numeric_or_non_finite_values(
    transaction: dict[str, float], field: str, invalid: object
) -> None:
    with pytest.raises(ValidationError) as error:
        TransactionInput.model_validate({**transaction, field: invalid})
    assert error.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize("field", ["Time", "Amount"])
def test_rejects_negative_time_or_amount(
    transaction: dict[str, float], field: str
) -> None:
    with pytest.raises(ValidationError) as error:
        TransactionInput.model_validate({**transaction, field: -0.01})
    assert error.value.errors()[0]["type"] == "greater_than_equal"
