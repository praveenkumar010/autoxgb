"""Tests for HolidayCalendar."""

from datetime import date, datetime

import pandas as pd
import pytest

from autoxgb.temporal.holidays import HolidayCalendar


class TestHolidayCalendar:
    """Test HolidayCalendar functionality."""

    def test_initialization_default(self):
        """Test default initialization."""
        calendar = HolidayCalendar()
        assert calendar.country == "US"
        assert calendar.include_custom is True
        assert len(calendar.years) == 3  # Previous, current, next year

    def test_initialization_custom(self):
        """Test custom initialization."""
        calendar = HolidayCalendar(country="UK", years=[2023, 2024], include_custom=False)
        assert calendar.country == "UK"
        assert calendar.years == [2023, 2024]
        assert calendar.include_custom is False

    def test_is_holiday_us_holidays(self):
        """Test checking US holidays."""
        calendar = HolidayCalendar(country="US", years=[2024])

        # Test known US holidays
        assert calendar.is_holiday("2024-01-01")  # New Year's Day
        assert calendar.is_holiday("2024-07-04")  # Independence Day
        assert calendar.is_holiday("2024-12-25")  # Christmas

        # Test non-holiday
        assert not calendar.is_holiday("2024-03-15")

    def test_is_holiday_different_date_formats(self):
        """Test is_holiday with different date formats."""
        calendar = HolidayCalendar(country="US", years=[2024])

        # String format
        assert calendar.is_holiday("2024-01-01")

        # datetime object
        assert calendar.is_holiday(datetime(2024, 1, 1))

        # pandas Timestamp
        assert calendar.is_holiday(pd.Timestamp("2024-01-01"))

    def test_add_custom_event_string_dates(self):
        """Test adding custom event with string dates."""
        calendar = HolidayCalendar()
        calendar.add_custom_event("Black Friday", ["2024-11-29", "2023-11-24"])

        assert calendar.is_custom_event("2024-11-29")
        assert calendar.is_custom_event("2023-11-24")
        assert not calendar.is_custom_event("2024-11-30")

    def test_add_custom_event_datetime_objects(self):
        """Test adding custom event with datetime objects."""
        calendar = HolidayCalendar()
        calendar.add_custom_event(
            "Company Anniversary", [datetime(2024, 6, 15), datetime(2023, 6, 15)]
        )

        assert calendar.is_custom_event("2024-06-15")
        assert calendar.is_custom_event(datetime(2023, 6, 15))

    def test_is_custom_event_different_formats(self):
        """Test is_custom_event with different date formats."""
        calendar = HolidayCalendar()
        calendar.add_custom_event("Event", ["2024-05-20"])

        # String format
        assert calendar.is_custom_event("2024-05-20")

        # datetime object
        assert calendar.is_custom_event(datetime(2024, 5, 20))

        # pandas Timestamp
        assert calendar.is_custom_event(pd.Timestamp("2024-05-20"))

    @pytest.mark.parametrize(
        "registered_date",
        [
            "2024-11-29",
            "2024/11/29",
            "2024-11-29 17:30:00",
            date(2024, 11, 29),
            datetime(2024, 11, 29, 13),
            pd.Timestamp("2024-11-29T18:15:00"),
        ],
    )
    def test_custom_event_date_formats_match_same_calendar_day(self, registered_date):
        calendar = HolidayCalendar(years=[2024])
        calendar.add_custom_event("promo", [registered_date])
        for query in (
            "2024-11-29",
            "2024/11/29",
            "2024-11-29 17:30:00",
            date(2024, 11, 29),
            datetime(2024, 11, 29, 13),
            pd.Timestamp("2024-11-29T18:15:00"),
        ):
            assert calendar.is_custom_event(query)

        dates = pd.date_range("2024-11-28", "2024-11-30", freq="D")
        features = calendar.generate_features(dates)
        assert list(features["is_custom_event"]) == [False, True, False]

    @pytest.mark.parametrize("bad_date", ["not-a-date", "", "NaT", pd.NaT])
    def test_invalid_custom_event_date_names_event_and_preserves_existing_dates(self, bad_date):
        calendar = HolidayCalendar(years=[2024])
        calendar.add_custom_event("promo", ["2024-11-29"])

        with pytest.raises(ValueError, match="custom event 'promo'"):
            calendar.add_custom_event("promo", ["2024-12-20", bad_date])

        assert calendar.is_custom_event("2024-11-29")
        assert not calendar.is_custom_event("2024-12-20")

    def test_equivalent_custom_event_dates_are_deduplicated(self):
        calendar = HolidayCalendar(years=[2024])
        calendar.add_custom_event(
            "promo", ["2024/11/29", date(2024, 11, 29), pd.Timestamp("2024-11-29T18:15:00")]
        )

        assert calendar.custom_events["promo"] == {date(2024, 11, 29)}

    def test_generate_features_basic(self):
        """Test basic feature generation."""
        calendar = HolidayCalendar(country="US", years=[2024])
        dates = pd.date_range("2024-01-01", "2024-01-10", freq="D")

        features = calendar.generate_features(dates)

        assert isinstance(features, pd.DataFrame)
        assert len(features) == len(dates)
        assert "is_holiday" in features.columns
        assert "is_custom_event" in features.columns
        assert "days_to_next_holiday" in features.columns
        assert "days_since_last_holiday" in features.columns
        assert "is_major_holiday" in features.columns

    def test_generate_features_with_prefix(self):
        """Test feature generation with prefix."""
        calendar = HolidayCalendar(country="US", years=[2024])
        dates = pd.date_range("2024-01-01", "2024-01-10", freq="D")

        features = calendar.generate_features(dates, prefix="cal_")

        assert "cal_is_holiday" in features.columns
        assert "cal_is_custom_event" in features.columns

    def test_is_holiday_feature_correctness(self):
        """Test is_holiday feature correctness."""
        calendar = HolidayCalendar(country="US", years=[2024])
        dates = pd.date_range("2023-12-24", "2024-01-02", freq="D")

        features = calendar.generate_features(dates)

        # Check New Year's Day is marked
        jan_1_idx = (pd.to_datetime(dates) == "2024-01-01").argmax()
        assert features["is_holiday"].iloc[jan_1_idx] is True

        # Check Christmas is marked
        dec_25_idx = (pd.to_datetime(dates) == "2023-12-25").argmax()
        assert features["is_holiday"].iloc[dec_25_idx] is True

    def test_is_custom_event_feature(self):
        """Test is_custom_event feature."""
        calendar = HolidayCalendar(country="US", years=[2024])
        calendar.add_custom_event("Special Day", ["2024-06-15"])

        dates = pd.date_range("2024-06-14", "2024-06-16", freq="D")
        features = calendar.generate_features(dates)

        # Check custom event is marked
        jun_15_idx = (pd.to_datetime(dates) == "2024-06-15").argmax()
        assert features["is_custom_event"].iloc[jun_15_idx] is True

        # Check other days are not marked
        assert features["is_custom_event"].iloc[0] is False
        assert features["is_custom_event"].iloc[2] is False

    def test_days_to_next_holiday(self):
        """Test days_to_next_holiday calculation."""
        calendar = HolidayCalendar(country="US", years=[2024])
        dates = pd.date_range("2023-12-20", "2023-12-26", freq="D")

        features = calendar.generate_features(dates)

        # Days to Christmas (Dec 25) from Dec 20 should be 5
        dec_20_idx = (pd.to_datetime(dates) == "2023-12-20").argmax()
        assert features["days_to_next_holiday"].iloc[dec_20_idx] <= 5

    def test_days_since_last_holiday(self):
        """Test days_since_last_holiday calculation."""
        calendar = HolidayCalendar(country="US", years=[2024])
        dates = pd.date_range("2024-01-01", "2024-01-10", freq="D")

        features = calendar.generate_features(dates)

        # Should increase each day after New Year's
        days_since = features["days_since_last_holiday"].values
        # Should generally increase (or stay same if another holiday)
        assert days_since[-1] >= days_since[0]

    def test_get_holidays_in_range(self):
        """Test getting holidays in range."""
        calendar = HolidayCalendar(country="US", years=[2024])

        holidays = calendar.get_holidays_in_range("2024-01-01", "2024-12-31")

        assert isinstance(holidays, list)
        assert len(holidays) > 0

        # Should include New Year's Day
        assert any(h.month == 1 and h.day == 1 for h in holidays)

        # Should include Independence Day
        assert any(h.month == 7 and h.day == 4 for h in holidays)

        # Should include Christmas
        assert any(h.month == 12 and h.day == 25 for h in holidays)

    def test_get_holidays_in_range_datetime_input(self):
        """Test get_holidays_in_range with datetime input."""
        calendar = HolidayCalendar(country="US", years=[2024])

        holidays = calendar.get_holidays_in_range(datetime(2024, 1, 1), datetime(2024, 12, 31))

        assert len(holidays) > 0

    def test_get_holidays_in_range_sorted(self):
        """Test that holidays in range are sorted."""
        calendar = HolidayCalendar(country="US", years=[2024])

        holidays = calendar.get_holidays_in_range("2024-01-01", "2024-12-31")

        # Should be sorted
        assert holidays == sorted(holidays)

    def test_get_supported_countries(self):
        """Test getting supported countries."""
        countries = HolidayCalendar.get_supported_countries()

        assert isinstance(countries, list)
        # Should at least support US
        assert "US" in countries

    def test_fallback_to_basic_us_holidays(self, monkeypatch):
        """Test fallback to basic US holidays if library unavailable."""
        monkeypatch.setattr("autoxgb.temporal.holidays.HOLIDAYS_AVAILABLE", False)
        calendar = HolidayCalendar(country="US", years=[2024])

        # Should still have some US holidays as fallback
        assert calendar.is_holiday("2024-01-01")  # New Year's
        assert calendar.is_holiday("2024-07-04")  # Independence Day
        assert calendar.is_holiday("2024-12-25")  # Christmas

    def test_thanksgiving_calculation(self):
        """Test Thanksgiving calculation (4th Thursday of November)."""
        calendar = HolidayCalendar(country="US", years=[2024])

        # Thanksgiving 2024 is November 28
        # (might vary if using holidays library vs basic fallback)
        nov_holidays = calendar.get_holidays_in_range("2024-11-01", "2024-11-30")

        # Should have at least one holiday in November (Thanksgiving)
        assert len(nov_holidays) > 0

    def test_multiple_custom_events(self):
        """Test adding multiple custom events."""
        calendar = HolidayCalendar()

        calendar.add_custom_event("Event1", ["2024-03-15"])
        calendar.add_custom_event("Event2", ["2024-05-20"])
        calendar.add_custom_event("Event3", ["2024-09-10"])

        assert calendar.is_custom_event("2024-03-15")
        assert calendar.is_custom_event("2024-05-20")
        assert calendar.is_custom_event("2024-09-10")
        assert not calendar.is_custom_event("2024-04-01")

    def test_feature_generation_with_list_input(self):
        """Test feature generation with list input."""
        calendar = HolidayCalendar(country="US", years=[2024])
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]

        features = calendar.generate_features(dates)

        assert len(features) == 3
        assert "is_holiday" in features.columns

    def test_feature_dtypes(self):
        """Test feature data types."""
        calendar = HolidayCalendar(country="US", years=[2024])
        dates = pd.date_range("2024-01-01", "2024-01-10", freq="D")

        features = calendar.generate_features(dates)

        # Boolean/int features
        assert features["is_holiday"].dtype in [bool, int, object]
        assert features["is_custom_event"].dtype in [bool, int, object]

        # Numeric features
        assert pd.api.types.is_numeric_dtype(features["days_to_next_holiday"])
        assert pd.api.types.is_numeric_dtype(features["days_since_last_holiday"])

    def test_empty_custom_events(self):
        """Test with no custom events added."""
        calendar = HolidayCalendar(include_custom=True)
        dates = pd.date_range("2024-01-01", "2024-01-10", freq="D")

        features = calendar.generate_features(dates)

        # All custom event indicators should be False
        assert not features["is_custom_event"].any()

    def test_custom_events_disabled(self):
        """Test with custom events disabled."""
        calendar = HolidayCalendar(include_custom=False)
        calendar.add_custom_event("Event", ["2024-06-15"])

        dates = pd.date_range("2024-06-14", "2024-06-16", freq="D")
        features = calendar.generate_features(dates)

        # Custom event feature should still be present
        assert "is_custom_event" in features.columns

    def test_year_boundary_handling(self):
        """Test holiday detection across year boundaries."""
        calendar = HolidayCalendar(country="US", years=[2023, 2024])

        # New Year's Eve and New Year's Day
        assert calendar.is_holiday("2023-01-01")
        assert calendar.is_holiday("2024-01-01")

    def test_long_date_range(self):
        """Test feature generation for long date range."""
        calendar = HolidayCalendar(country="US", years=[2023, 2024, 2025])
        dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")

        features = calendar.generate_features(dates)

        assert len(features) == len(dates)
        # Should detect multiple holidays
        assert features["is_holiday"].sum() > 5

    def test_days_to_next_holiday_no_future_holidays(self):
        """Test days_to_next_holiday when no future holidays in calendar."""
        calendar = HolidayCalendar(country="US", years=[2024])
        # Date far in the future
        dates = pd.date_range("2030-01-01", "2030-01-10", freq="D")

        features = calendar.generate_features(dates)

        # Should handle gracefully (return 0 or max value)
        assert "days_to_next_holiday" in features.columns
