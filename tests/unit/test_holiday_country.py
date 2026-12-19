"""HolidayCalendar rejects country codes it cannot serve instead of using US holidays."""

import pandas as pd
import pytest

from autoxgb.temporal import holidays as holidays_module
from autoxgb.temporal.holidays import HolidayCalendar

requires_holidays = pytest.mark.skipif(
    not holidays_module.HOLIDAYS_AVAILABLE, reason="needs the holidays package"
)


@requires_holidays
def test_unknown_country_raises_value_error_naming_it():
    with pytest.raises(ValueError, match="'XX'"):
        HolidayCalendar(country="XX", years=[2024])


@requires_holidays
def test_supported_country_uses_its_own_holidays():
    calendar = HolidayCalendar(country="GB", years=[2024])

    assert calendar.is_holiday("2024-12-26")  # Boxing Day
    assert not calendar.is_holiday("2024-07-04")  # US Independence Day
    assert not calendar.is_holiday("2024-11-28")  # US Thanksgiving


@requires_holidays
def test_widening_years_keeps_a_valid_country_working():
    calendar = HolidayCalendar(country="US", years=[2024])
    dates = pd.date_range("2030-07-01", "2030-07-10", freq="D")

    features = calendar.generate_features(dates)

    assert len(features) == len(dates)
    assert 2030 in calendar.years
    assert calendar.is_holiday("2030-07-04")


def test_without_library_us_falls_back_to_basic_holidays(monkeypatch):
    monkeypatch.setattr(holidays_module, "HOLIDAYS_AVAILABLE", False)

    calendar = HolidayCalendar(country="US", years=[2024])

    assert calendar.is_holiday("2024-07-04")
    assert calendar.is_holiday("2024-11-28")  # Thanksgiving


def test_without_library_us_fallback_survives_widening_years(monkeypatch):
    monkeypatch.setattr(holidays_module, "HOLIDAYS_AVAILABLE", False)
    calendar = HolidayCalendar(country="US", years=[2024])

    features = calendar.generate_features(pd.date_range("2030-07-01", "2030-07-10", freq="D"))

    assert features["is_holiday"].sum() == 1
    assert calendar.is_holiday("2030-07-04")


def test_without_library_other_country_asks_to_install_holidays(monkeypatch):
    monkeypatch.setattr(holidays_module, "HOLIDAYS_AVAILABLE", False)

    with pytest.raises(ValueError, match="'GB'.*pip install holidays"):
        HolidayCalendar(country="GB", years=[2024])
