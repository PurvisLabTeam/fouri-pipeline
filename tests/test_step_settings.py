from fouri import step_settings


def test_the_step_settings_page_matches_the_step_functions() -> None:
    assert step_settings.main(["--check"]) == 0
