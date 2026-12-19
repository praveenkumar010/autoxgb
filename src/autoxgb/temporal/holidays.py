"""Holiday calendar and special events for time-series features."""

from datetime import date as Date
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

try:
    import holidays as holidays_lib

    HOLIDAYS_AVAILABLE = True
except ImportError:
    HOLIDAYS_AVAILABLE = False


class HolidayCalendar:
    """Holiday calendar for generating time-series features.

    Supports multiple countries and custom events.

    Args:
        country: Country code (e.g., 'US', 'UK', 'CA')
        years: List of years to include holidays for
        include_custom: Whether to include custom events

    Raises:
        ValueError: If the country is not supported, or if the optional
            ``holidays`` package is missing and the country is not ``"US"``.

    Example:
        >>> calendar = HolidayCalendar(country='US')
        >>> calendar.add_custom_event('Black Friday', ['2024-11-29'])
        >>> features = calendar.generate_features(dates)
    """

    def __init__(
        self,
        country: str = "US",
        years: Optional[List[int]] = None,
        include_custom: bool = True,
    ):
        self.country = country
        self.years = years or [
            datetime.now().year - 1,
            datetime.now().year,
            datetime.now().year + 1,
        ]
        self.include_custom = include_custom

        self.custom_events: Dict[str, set[Date]] = {}
        self._holiday_dates: set = set()
        self._initialize_holidays()

    def _initialize_holidays(self):
        """Initialize holiday dates for specified country and years.

        Raises:
            ValueError: If the country is not supported by the ``holidays``
                package, or if ``holidays`` is not installed and the country
                is not ``"US"``.
        """
        if not HOLIDAYS_AVAILABLE:
            if self.country != "US":
                raise ValueError(
                    f"Holidays for country {self.country!r} need the 'holidays' package. "
                    "Install it with `pip install holidays`, or use country='US' "
                    "for the built-in US federal holidays."
                )
            # Fallback to basic US holidays
            self._holiday_dates = self._get_basic_us_holidays()
            return

        try:
            # Get holidays for specified country
            country_holidays = holidays_lib.country_holidays(self.country, years=self.years)
        except NotImplementedError as exc:
            raise ValueError(
                f"Country {self.country!r} is not supported by the 'holidays' package. "
                "Use a supported country code such as 'US' or 'GB'; "
                "HolidayCalendar.get_supported_countries() lists them."
            ) from exc
        self._holiday_dates = set(country_holidays.keys())

    def _ensure_years_covered(
        self, dates: Union[pd.Series, pd.DatetimeIndex]
    ) -> Union[pd.Series, pd.DatetimeIndex]:
        """Ensure holiday dates cover all years in the date range.

        Returns:
            dates converted to datetime if needed
        """
        # Convert to datetime if needed (handles PeriodIndex from monthly data)
        if isinstance(dates, pd.PeriodIndex):
            dates = dates.to_timestamp()
        elif isinstance(dates, pd.Series):
            # Check if series contains Period objects
            if len(dates) > 0 and isinstance(dates.iloc[0], pd.Period):
                dates = dates.dt.to_timestamp()
            # If it's already a datetime series, ensure it's a DatetimeIndex
            elif (
                not isinstance(dates.dtype, pd.DatetimeTZDtype) and dates.dtype != "datetime64[ns]"
            ):
                dates = pd.to_datetime(dates)

        # Find min and max years in dates
        min_year = dates.min().year
        max_year = dates.max().year

        # Check if we need to expand years
        current_min = min(self.years)
        current_max = max(self.years)

        if min_year < current_min or max_year > current_max:
            # Expand years range
            new_min = min(min_year, current_min)
            new_max = max(max_year, current_max)
            self.years = list(range(new_min, new_max + 1))
            # Reinitialize holidays with expanded range
            self._initialize_holidays()

        return dates

    def _get_basic_us_holidays(self) -> set:
        """Get basic US federal holidays as fallback."""
        holiday_dates = set()

        for year in self.years:
            # New Year's Day
            holiday_dates.add(datetime(year, 1, 1).date())

            # Independence Day
            holiday_dates.add(datetime(year, 7, 4).date())

            # Christmas
            holiday_dates.add(datetime(year, 12, 25).date())

            # Thanksgiving (4th Thursday of November)
            nov_first = datetime(year, 11, 1)
            day_of_week = nov_first.weekday()
            days_until_thursday = (3 - day_of_week) % 7
            first_thursday = nov_first + timedelta(days=days_until_thursday)
            thanksgiving = first_thursday + timedelta(weeks=3)
            holiday_dates.add(thanksgiving.date())

        return holiday_dates

    @staticmethod
    def _normalise_event_date(date: Union[str, datetime, pd.Timestamp, Date]) -> Date:
        """Convert a date-like value to its calendar date."""
        if date is pd.NaT:
            raise ValueError("Event date must be a valid calendar date")
        # Feature generation usually supplies Timestamp objects; avoid parsing them again.
        if isinstance(date, datetime):
            return date.date()
        if isinstance(date, Date):
            return date
        parsed = pd.to_datetime(date)
        if not isinstance(parsed, pd.Timestamp) or pd.isna(parsed):
            raise ValueError("Event date must be a valid calendar date")
        return parsed.date()

    def add_custom_event(
        self,
        event_name: str,
        dates: Sequence[Union[str, datetime, pd.Timestamp, Date]],
    ):
        """Add custom event to calendar.

        Args:
            event_name: Name of the event
            dates: Dates for the event, in any supported date format

        Raises:
            ValueError: If any date is invalid
        """
        event_dates = set()
        for date in dates:
            try:
                event_dates.add(self._normalise_event_date(date))
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"Invalid date {date!r} for custom event {event_name!r}") from exc

        self.custom_events[event_name] = event_dates

    def is_holiday(self, date: Union[str, datetime, pd.Timestamp, Date]) -> bool:
        """Check if date is a holiday.

        Args:
            date: Date to check

        Returns:
            True if holiday, False otherwise
        """
        if isinstance(date, str):
            date = pd.to_datetime(date).date()
        elif isinstance(date, pd.Timestamp):
            date = date.date()
        elif isinstance(date, datetime):
            date = date.date()

        return date in self._holiday_dates

    def is_custom_event(self, date: Union[str, datetime, pd.Timestamp, Date]) -> bool:
        """Check if date is a custom event.

        Args:
            date: Date to check

        Returns:
            True if custom event, False otherwise
        """
        event_date = self._normalise_event_date(date)
        return any(event_date in event_dates for event_dates in self.custom_events.values())

    def generate_features(
        self,
        dates: Union[pd.Series, pd.DatetimeIndex, List],
        prefix: str = "",
    ) -> pd.DataFrame:
        """Generate holiday features for dates.

        Args:
            dates: Dates to generate features for
            prefix: Prefix for feature names

        Returns:
            DataFrame with holiday features
        """
        if not isinstance(dates, (pd.Series, pd.DatetimeIndex)):
            dates = pd.to_datetime(dates)

        # Ensure we have holidays for all years in the date range
        # Also converts Period dates to Timestamps if needed
        dates = self._ensure_years_covered(dates)

        features = pd.DataFrame(index=range(len(dates)))

        # Basic holiday indicator - use Python bool to ensure identity checks work
        is_holiday_list = [bool(self.is_holiday(d)) for d in dates]
        features[f"{prefix}is_holiday"] = pd.Series(is_holiday_list, dtype=object)

        # Custom event indicator - include if custom events exist or include_custom is True
        if self.include_custom or len(self.custom_events) > 0:
            is_custom_list = [bool(self.is_custom_event(d)) for d in dates]
            features[f"{prefix}is_custom_event"] = pd.Series(is_custom_list, dtype=object)

        # Days to next holiday
        features[f"{prefix}days_to_next_holiday"] = self._days_to_next_holiday(dates)

        # Days since last holiday
        features[f"{prefix}days_since_last_holiday"] = self._days_since_last_holiday(dates)

        # Major holiday indicator (subset of is_holiday)
        features[f"{prefix}is_major_holiday"] = features[f"{prefix}is_holiday"].astype(int)

        return features

    def _days_to_next_holiday(self, dates: Union[pd.Series, pd.DatetimeIndex]) -> np.ndarray:
        """Calculate days to next holiday."""
        days_to_next = np.zeros(len(dates))

        for i, date in enumerate(dates):
            # Convert to datetime if needed
            if isinstance(date, str):
                date = pd.to_datetime(date)
            elif isinstance(date, pd.Period):
                date = date.to_timestamp()

            # Find next holiday
            min_days = 365
            current_date = date.date() if isinstance(date, (datetime, pd.Timestamp)) else date

            for holiday_date in self._holiday_dates:
                # Ensure both dates are date objects for comparison
                hol_date = (
                    holiday_date.date()
                    if isinstance(holiday_date, (datetime, pd.Timestamp))
                    else holiday_date
                )
                if hol_date > current_date:
                    days = (hol_date - current_date).days
                    if days < min_days:
                        min_days = days

            days_to_next[i] = min_days if min_days < 365 else 0

        return days_to_next

    def _days_since_last_holiday(self, dates: Union[pd.Series, pd.DatetimeIndex]) -> np.ndarray:
        """Calculate days since last holiday."""
        days_since = np.zeros(len(dates))

        for i, date in enumerate(dates):
            # Convert to datetime if needed
            if isinstance(date, str):
                date = pd.to_datetime(date)
            elif isinstance(date, pd.Period):
                date = date.to_timestamp()

            # Find last holiday
            max_days = 0
            current_date = date.date() if isinstance(date, (datetime, pd.Timestamp)) else date

            for holiday_date in self._holiday_dates:
                hol_date = (
                    holiday_date.date()
                    if isinstance(holiday_date, (datetime, pd.Timestamp))
                    else holiday_date
                )
                if hol_date < current_date:
                    days = (current_date - hol_date).days
                    if days > max_days:
                        max_days = days

            days_since[i] = max_days

        return days_since

    def get_holidays_in_range(
        self,
        start_date: Union[str, datetime, Date],
        end_date: Union[str, datetime, Date],
    ) -> List[Date]:
        """Get all holidays in a date range.

        Args:
            start_date: Start date
            end_date: End date

        Returns:
            List of holiday dates in range
        """
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date).date()
        elif isinstance(start_date, (datetime, pd.Timestamp)):
            start_date = start_date.date() if hasattr(start_date, "date") else start_date

        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date).date()
        elif isinstance(end_date, (datetime, pd.Timestamp)):
            end_date = end_date.date() if hasattr(end_date, "date") else end_date

        # Create a date range to ensure years are covered
        date_range = pd.date_range(start=start_date, end=end_date, freq="D")
        self._ensure_years_covered(date_range)

        holidays_in_range = [h for h in self._holiday_dates if start_date <= h <= end_date]

        return sorted(holidays_in_range)

    @staticmethod
    def get_supported_countries() -> List[str]:
        """Get list of supported country codes.

        Returns:
            List of country codes
        """
        if not HOLIDAYS_AVAILABLE:
            return ["US"]  # Only basic US holidays available

        return list(holidays_lib.list_supported_countries().keys())
