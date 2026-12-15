"""Run python app.py to try a booking with the saved City Hotel models."""

import calendar
import json
import tkinter as tk
from tkinter import messagebox, ttk

from src.config import ROOT
from src.features import NUMERIC
from src.inference import load_model, prepare_booking


# Only store differences from the original example. Predictions always come from the models.
SAMPLES = {
    "1. Group booking": {"LeadTime": 180, "MarketSegment": "Groups"},
    "2. Direct booking": {"LeadTime": 2, "Country": "GBR", "MarketSegment": "Direct",
                          "DistributionChannel": "Direct"},
    "3. Family booking": {"LeadTime": 14, "Country": "FRA", "Children": 2, "ReservedRoomType": "F"},
    "4. Default booking": {},
    "5. Last-minute booking": {"LeadTime": 5},
}

FIELDS = [
    ("ArrivalDateYear", "Arrival year", [2015, 2016, 2017]),
    ("ArrivalDateMonth", "Month", list(calendar.month_name)[1:]),
    ("ArrivalDateDayOfMonth", "Day of month", range(1, 32)),
    ("LeadTime", "Days booked in advance", None),
    ("StaysInWeekNights", "Weekday nights", None),
    ("StaysInWeekendNights", "Weekend nights", None),
    ("Adults", "Adults", None),
    ("Children", "Children", None),
    ("Babies", "Babies", None),
    ("Country", "Country code (e.g. PRT)", None),
    ("ReservedRoomType", "Reserved room", list("ABCDEFGP")),
    ("Meal", "Meal plan", ["BB", "HB", "FB", "SC"]),
    ("MarketSegment", "Market segment", ["Online TA", "Offline TA/TO", "Direct",
        "Groups", "Corporate", "Complementary", "Aviation", "Undefined"]),
    ("DistributionChannel", "Booking channel", ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]),
    ("CustomerType", "Customer type", ["Transient", "Transient-Party", "Group", "Contract"]),
]


def form_booking(fields):
    values = {key: field.get().strip() for key, field in fields.items()}
    for key in NUMERIC:
        if key == "Children" and not values[key]:
            values[key] = None
        elif not values[key].isdecimal() or len(values[key]) > 6:
            raise ValueError(f"Enter a non-negative whole number for {key} (up to six digits).")
        else:
            values[key] = int(values[key])
    values["Country"] = values["Country"].upper() or None
    return prepare_booking(values)


def build_form(root, regression, classification):
    root.title("City Hotel | Booking predictions")
    root.option_add("*Font", ("Segoe UI", 10))
    panel = tk.Frame(root, bg="white", padx=24, pady=18)
    panel.pack(fill="both", expand=True)
    panel.columnconfigure((0, 1, 2), weight=1, uniform="field")
    tk.Label(panel, text="City Hotel", font=("Segoe UI", 19, "bold"),
             fg="#18374b", bg="white").grid(row=0, columnspan=3, sticky="w")
    tk.Label(panel, text="Sample booking", bg="white", fg="#18374b",
             font=("Segoe UI", 10, "bold")).grid(row=1, column=0, sticky="w")
    picker = ttk.Combobox(panel, values=list(SAMPLES), state="readonly")
    picker.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(0, 12), pady=10, ipady=3)
    picker.set("4. Default booking")

    result = tk.StringVar()
    fields = {}
    for i, (key, label, options) in enumerate(FIELDS):
        row, col = 2 + 2 * (i // 3), i % 3
        field = fields[key] = tk.StringVar()
        field.trace_add("write", lambda *_: result.set("Select Predict for the updated booking."))
        tk.Label(panel, text=label, bg="white", fg="#18374b").grid(
            row=row, column=col, sticky="w", pady=(8, 2))
        if options:
            widget = ttk.Combobox(panel, textvariable=field, values=list(options), state="readonly")
        else:
            widget = ttk.Entry(panel, textvariable=field)
        widget.grid(row=row + 1, column=col, sticky="ew", padx=(0, 12), ipady=3)

    original = json.loads((ROOT / "examples/booking.json").read_text())

    def reset(event=None):
        sample = original | SAMPLES[picker.get()]
        for key, field in fields.items():
            field.set(sample[key])
        result.set("Select Predict to see the nightly rate and cancellation risk.")

    def submit():
        try:
            booking = form_booking(fields)
            rate = regression.predict(booking)[0]
            label = "Canceled" if classification.predict(booking)[0] else "Kept"
            risk = classification.predict_proba(booking)[0, 1]
            result.set(f"ADR   €{rate:,.2f} / night     •     {label}     •     Cancellation risk   {risk:.1%}")
        except ValueError as error:
            result.set(f"Check the booking details. {error}")

    tk.Button(panel, text="Predict", command=submit, bg="#08695f", fg="white",
              relief="flat", pady=6).grid(row=12, column=0, sticky="ew", padx=(0, 12), pady=18)
    ttk.Button(panel, text="Reset sample", command=reset).grid(row=12, column=1, sticky="w")
    tk.Label(panel, textvariable=result, bg="#e4f4f0", fg="#124c49", pady=14,
             font=("Segoe UI", 11, "bold"), wraplength=620).grid(row=13, columnspan=3, sticky="ew")
    picker.bind("<<ComboboxSelected>>", reset)
    root.bind("<Return>", lambda event: submit())
    reset()


if __name__ == "__main__":
    window = tk.Tk()
    window.withdraw()
    try:
        build_form(window, load_model("regression"), load_model("classification"))
    except FileNotFoundError as error:
        messagebox.showerror("Missing model", f"{error}\nRun python main.py tune to prepare both models.")
        window.destroy()
    else:
        window.deiconify()
        window.mainloop()
