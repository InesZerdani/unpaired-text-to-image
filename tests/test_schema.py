import pytest

import configurations
from multi_llm import schema

SHEET = {
    "object_color": "red",
    "object_shape": "cylinder",
    "object_size": "small",
    "camera_height": "top",
    "background_color": "purple",
}


def test_complete_sheet_is_a_configuration():
    assert schema.decide(SHEET) == "generate"
    caption = configurations.caption(schema.to_config(SHEET))
    assert caption == "a small red cylinder, camera at the top, on a purple background"


def test_a_status_asks_or_refuses():
    assert schema.decide(SHEET | {"object_size": "absent"}) == "ask"
    refused = SHEET | {"object_size": "absent", "object_color": "out_of_catalogue"}
    assert schema.decide(refused) == "refuse"
    with pytest.raises(ValueError, match="not complete"):
        schema.to_config(refused)


def test_unknown_label_is_rejected():
    with pytest.raises(ValueError, match="yellow"):
        schema.check(SHEET | {"object_color": "yellow"})
