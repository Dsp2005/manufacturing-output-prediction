from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def tmp_path() -> Path:
    base_dir = Path("test_artifacts")
    base_dir.mkdir(parents=True, exist_ok=True)
    path = base_dir / str(uuid.uuid4())
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def sample_dataset() -> pd.DataFrame:
    rows = []
    shifts = ["Day", "Night", "Evening"]
    machine_types = ["Type_A", "Type_B"]
    grades = ["Economy", "Standard", "Premium"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    for index in range(60):
        injection_temperature = 210 + index * 0.3
        injection_pressure = 88 + (index % 9) * 1.5
        cycle_time = 24 + (index % 5)
        cooling_time = 9 + (index % 4)
        material_viscosity = None if index % 10 == 0 else 1.2 + (index % 6) * 0.15
        ambient_temperature = None if index % 12 == 0 else 22 + (index % 5)
        machine_age = 2 + (index % 8)
        operator_experience = None if index % 11 == 0 else 1 + (index % 10)
        maintenance_hours = 8 + (index % 7)
        temperature_pressure_ratio = injection_temperature / injection_pressure
        total_cycle_time = cycle_time + cooling_time
        efficiency_score = 74 + (index % 10) * 2.4
        machine_utilization = 0.68 + (index % 7) * 0.03
        parts_per_hour = (
            460
            + 1.4 * injection_temperature
            + 0.8 * injection_pressure
            - 6.8 * total_cycle_time
            + 3.5 * efficiency_score
            + 95 * machine_utilization
            - 1.2 * maintenance_hours
        )
        rows.append(
            {
                "Timestamp": f"2026-01-{(index % 28) + 1:02d} 08:00:00",
                "Injection_Temperature": injection_temperature,
                "Injection_Pressure": injection_pressure,
                "Cycle_Time": cycle_time,
                "Cooling_Time": cooling_time,
                "Material_Viscosity": material_viscosity,
                "Ambient_Temperature": ambient_temperature,
                "Machine_Age": machine_age,
                "Operator_Experience": operator_experience,
                "Maintenance_Hours": maintenance_hours,
                "Shift": shifts[index % len(shifts)],
                "Machine_Type": machine_types[index % len(machine_types)],
                "Material_Grade": grades[index % len(grades)],
                "Day_of_Week": days[index % len(days)],
                "Temperature_Pressure_Ratio": temperature_pressure_ratio,
                "Total_Cycle_Time": total_cycle_time,
                "Efficiency_Score": efficiency_score,
                "Machine_Utilization": machine_utilization,
                "Parts_Per_Hour": parts_per_hour,
            }
        )

    return pd.DataFrame(rows)
