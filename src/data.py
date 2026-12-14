"""Verify the source and split by what the models can see at booking time."""

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .config import DATA, SEED
from .features import FEATURES

SOURCE_COLUMNS = """
IsCanceled LeadTime ArrivalDateYear ArrivalDateMonth ArrivalDateWeekNumber
ArrivalDateDayOfMonth StaysInWeekendNights StaysInWeekNights Adults Children
Babies Meal Country MarketSegment DistributionChannel IsRepeatedGuest
PreviousCancellations PreviousBookingsNotCanceled ReservedRoomType AssignedRoomType
BookingChanges DepositType Agent Company DaysInWaitingList CustomerType ADR
RequiredCarParkingSpaces TotalOfSpecialRequests ReservationStatus ReservationStatusDate
""".split()


def load_h2():
    # The source has space-padded codes and literal NULLs, including in ID fields.
    df = pd.read_csv(DATA, skipinitialspace=True, dtype={"Agent": str, "Company": str})
    if df.shape != (79330, 31) or set(df.columns) != set(SOURCE_COLUMNS):
        raise ValueError("Expected the original City Hotel H2.csv with 79,330 rows and 31 source fields.")
    for column in df.select_dtypes(include=["object", "string"]):
        df[column] = df[column].str.strip().replace(["", "NULL"], float("nan"))
    if not df.IsCanceled.isin([0, 1]).all() or df.ADR.isna().any():
        raise ValueError("H2 must have binary IsCanceled and complete ADR labels.")
    if df.ArrivalDateYear.value_counts().to_dict() != {2015: 13682, 2016: 38140, 2017: 27508}:
        raise ValueError("Arrival year counts do not match City Hotel H2.")
    return df


def adr_inliers(adr):
    """Exclude only H2's single flagged rate, after fixing the original split."""
    return adr.ne(5400)


def split_bookings(df):
    # Never use outcomes to group rows. Identical inputs stay together even if labels differ.
    groups = pd.util.hash_pandas_object(df[FEATURES], index=False)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(split.split(df, groups=groups))
    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    cv = list(GroupKFold(n_splits=3).split(train, groups=groups.iloc[train_idx]))
    return train, test, cv
