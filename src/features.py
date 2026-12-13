"""A positive list keeps new database columns out of both supervised tasks."""

NUMERIC = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
]
CATEGORICAL = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "CustomerType",
]
# H2 does not establish when prior bookings' outcomes became known.
FEATURES = NUMERIC + CATEGORICAL
