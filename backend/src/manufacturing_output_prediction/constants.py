"""Shared constants for the manufacturing output prediction project."""

TARGET_COLUMN = "Parts_Per_Hour"
TIMESTAMP_COLUMN = "Timestamp"

NUMERIC_FEATURES = [
    "Injection_Temperature",
    "Injection_Pressure",
    "Cycle_Time",
    "Cooling_Time",
    "Material_Viscosity",
    "Ambient_Temperature",
    "Machine_Age",
    "Operator_Experience",
    "Maintenance_Hours",
    "Temperature_Pressure_Ratio",
    "Total_Cycle_Time",
    "Efficiency_Score",
    "Machine_Utilization",
]

CATEGORICAL_FEATURES = [
    "Shift",
    "Machine_Type",
    "Material_Grade",
    "Day_of_Week",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

REQUIRED_COLUMNS = [TIMESTAMP_COLUMN] + MODEL_FEATURES + [TARGET_COLUMN]

SHIFT_VALUES = ("Day", "Night", "Evening")
MACHINE_TYPE_VALUES = ("Type_A", "Type_B")
MATERIAL_GRADE_VALUES = ("Economy", "Standard", "Premium")
DAY_VALUES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

MODEL_VERSION = "1.0.0"
