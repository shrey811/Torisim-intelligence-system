import pandas as pd

def load_and_clean_data(file_path):
    df = pd.read_csv(file_path)

    # clean column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # month mapping
    month_map = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
        "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
        "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12
    }

    df["month_num"] = df["month"].map(month_map)

    # create date column
    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-" +
        df["month_num"].astype(int).astype(str) + "-01"
    )

    # sort
    df = df.sort_values("date").reset_index(drop=True)

    # keep only required columns
    df = df[["date", "year", "month", "value"]]

    # set index
    df = df.set_index("date")

    return df