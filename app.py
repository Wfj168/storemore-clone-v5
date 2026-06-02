import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from io import BytesIO
import zipfile
import time

st.set_page_config(
    page_title="StoreMore Clone V11",
    layout="wide"
)

st.title("StoreMore")
st.subheader("Energy system modelling software")
st.caption("V11: source-load-storage optimization with flexible demand response")


# =========================================================
# 1. 基础工具函数
# =========================================================

def fig_to_bytes(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    buffer.seek(0)
    image_bytes = buffer.getvalue()
    plt.close(fig)
    return image_bytes


def safe_name(name):
    return (
        str(name)
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
    )


def get_table_value(df, unit_name, column_name, default_value=0.0):
    try:
        value = df.loc[df["Unit Name"] == unit_name, column_name].iloc[0]
        return float(value)
    except Exception:
        return float(default_value)


def get_named_value(df, name_column, name_value, value_column, default_value=0.0):
    try:
        value = df.loc[df[name_column] == name_value, value_column].iloc[0]
        return float(value)
    except Exception:
        return float(default_value)


def build_sparse_matrix(row_entries, n_rows, n_cols):
    rows = []
    cols = []
    data = []
    for r, entries in enumerate(row_entries):
        for c, v in entries:
            if abs(v) > 1e-12:
                rows.append(r)
                cols.append(c)
                data.append(v)
    if n_rows == 0:
        return None
    return coo_matrix((data, (rows, cols)), shape=(n_rows, n_cols)).tocsr()


def calculate_crf(discount_rate_percent, service_life_years):
    r = max(float(discount_rate_percent), 0.0) / 100
    n = max(float(service_life_years), 1.0)
    if abs(r) < 1e-12:
        return 1 / n
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def get_power_per_energy_ratio(storage_ratio):
    ratio = max(float(storage_ratio), 1e-9)
    if ratio <= 1:
        return ratio
    return 1 / ratio


# =========================================================
# 2. 默认时序数据生成
# =========================================================

def generate_profiles(total_demand, import_price, export_price, hours=768):
    rng = np.random.default_rng(1)
    t = np.arange(hours)

    average_load = total_demand / 8760

    demand = average_load * (
        1.0
        + 0.18 * np.sin(2 * np.pi * (t % 24 - 8) / 24)
        + 0.04 * rng.normal(size=hours)
    )
    demand = np.maximum(demand, average_load * 0.55)

    solar_cf = np.maximum(0, np.sin(np.pi * ((t % 24) - 6) / 12))

    wind_cf = np.clip(
        0.35
        + 0.15 * np.sin(2 * np.pi * t / 72)
        + 0.06 * rng.normal(size=hours),
        0,
        0.85
    )

    price = import_price * (
        1.0
        + 0.18 * np.sin(2 * np.pi * (t % 24 - 17) / 24)
    )
    price = np.maximum(price, 1)

    return pd.DataFrame({
        "Period": t + 1,
        "Demand": demand,
        "Solar CF": solar_cf,
        "Wind CF": wind_cf,
        "Import price": price,
        "Export price": export_price
    })


# =========================================================
# 3. 用户上传 CSV 读取
# =========================================================

def load_profiles_from_csv(uploaded_file, country_code, total_demand, import_price, export_price, required_hours):
    if uploaded_file is None:
        profiles = generate_profiles(
            total_demand=total_demand,
            import_price=import_price,
            export_price=export_price,
            hours=required_hours
        )
        return profiles, "Using internally generated default profiles."

    uploaded_file.seek(0)
    raw = pd.read_csv(uploaded_file)
    raw.columns = [str(c).strip() for c in raw.columns]

    normalized_columns = {
        c.lower().replace(" ", "_").replace("-", "_"): c
        for c in raw.columns
    }

    def find_column(possible_names):
        for name in possible_names:
            key = name.lower().replace(" ", "_").replace("-", "_")
            if key in normalized_columns:
                return normalized_columns[key]
        return None

    period_col = find_column(["period", "hour", "time"])
    demand_col = find_column(["demand", "electricity_demand", "load"])
    solar_col = find_column(["solar_cf", "solar availability", "solar_availability", "pv_cf"])
    wind_col = find_column(["wind_cf", "wind availability", "wind_availability"])
    import_price_col = find_column(["import_price", "electricity_price", "price"])
    export_price_col = find_column(["export_price"])

    if demand_col is not None and solar_col is not None and wind_col is not None and import_price_col is not None:
        if len(raw) < required_hours:
            raise ValueError(
                f"Uploaded CSV has only {len(raw)} rows, but {required_hours} rows are required for current rolling days."
            )

        profiles = pd.DataFrame()
        profiles["Period"] = pd.to_numeric(raw[period_col], errors="coerce") if period_col is not None else np.arange(1, len(raw) + 1)
        profiles["Demand"] = pd.to_numeric(raw[demand_col], errors="coerce")
        profiles["Solar CF"] = pd.to_numeric(raw[solar_col], errors="coerce")
        profiles["Wind CF"] = pd.to_numeric(raw[wind_col], errors="coerce")
        profiles["Import price"] = pd.to_numeric(raw[import_price_col], errors="coerce")
        profiles["Export price"] = pd.to_numeric(raw[export_price_col], errors="coerce") if export_price_col is not None else export_price

        profiles = profiles.iloc[:required_hours].copy()
        profiles["Period"] = np.arange(1, required_hours + 1)
        profiles["Demand"] = profiles["Demand"].ffill().bfill()
        profiles["Solar CF"] = profiles["Solar CF"].fillna(0).clip(0, 1)
        profiles["Wind CF"] = profiles["Wind CF"].fillna(0).clip(0, 1)
        profiles["Import price"] = profiles["Import price"].fillna(import_price).clip(lower=1)
        profiles["Export price"] = profiles["Export price"].fillna(export_price).clip(lower=0)

        return profiles, "Using uploaded full profile CSV."

    price_col = None
    for col in raw.columns:
        if col.strip().upper() == country_code.upper():
            price_col = col
            break

    if price_col is not None:
        if len(raw) < required_hours:
            raise ValueError(
                f"Uploaded price CSV has only {len(raw)} rows, but {required_hours} rows are required for current rolling days."
            )

        profiles = generate_profiles(
            total_demand=total_demand,
            import_price=import_price,
            export_price=export_price,
            hours=required_hours
        )

        price_multiplier = pd.to_numeric(raw[price_col], errors="coerce").fillna(1).values[:required_hours]
        profiles["Import price"] = import_price * price_multiplier

        return profiles, f"Using uploaded StoreMore-style price distribution CSV with country code {country_code}."

    raise ValueError("CSV format not recognized. Please upload either a full profile CSV or a StoreMore-style price distribution CSV.")


# =========================================================
# 4. 预测数据生成
# =========================================================

def make_forecast_profiles(real_next_day, seed):
    rng = np.random.default_rng(seed)
    forecast = real_next_day.copy()

    forecast["Demand"] = forecast["Demand"] * (1 + rng.normal(0, 0.06, len(forecast)))
    forecast["Solar CF"] = forecast["Solar CF"] * (1 + rng.normal(0, 0.10, len(forecast)))
    forecast["Wind CF"] = forecast["Wind CF"] * (1 + rng.normal(0, 0.12, len(forecast)))
    forecast["Import price"] = forecast["Import price"] * (1 + rng.normal(0, 0.05, len(forecast)))

    forecast["Demand"] = np.maximum(forecast["Demand"], 0)
    forecast["Solar CF"] = np.clip(forecast["Solar CF"], 0, 1)
    forecast["Wind CF"] = np.clip(forecast["Wind CF"], 0, 1)
    forecast["Import price"] = np.maximum(forecast["Import price"], 1)

    return forecast


# =========================================================
# 5. 储能技术解析
# =========================================================

def get_selected_storage_units(storage_selected, storage_df, capex_df, service_life, discount_rate_percent, fixed_om_rate_percent):
    ui_to_table = {
        "Li-ion storage": "Liion storage",
        "Gravity storage": "Gravity storage",
        "CAES": "CAES",
        "LAES": "LAES",
        "VRFB": "VRFB",
        "SMES": "SMES",
        "Flywheel storage": "Flywheel storage",
        "Ultracapacitor": "Ultracapacitor"
    }

    crf = calculate_crf(discount_rate_percent, service_life)
    fixed_om_rate = max(float(fixed_om_rate_percent), 0.0) / 100

    units = []

    for ui_name, selected in storage_selected.items():
        if not selected:
            continue

        unit_name = ui_to_table.get(ui_name, ui_name)

        installed_energy = get_table_value(storage_df, unit_name, "Installed Capacity [MWh]", 0.0)
        max_energy_invest = get_table_value(storage_df, unit_name, "Max Investment [MWh]", 0.0)
        efficiency = get_table_value(storage_df, unit_name, "Efficiency [-]", 0.9)
        ratio = get_table_value(storage_df, unit_name, "Storage Ratio [-]", 0.5)
        variable_cost = get_table_value(storage_df, unit_name, "Variable Cost [EUR/MWh]", 1.0)
        existing_power = get_table_value(storage_df, unit_name, "Input/output capacity [MW]", 0.0)
        max_power_invest = get_table_value(storage_df, unit_name, "Maximum investment into input/output system [MW]", 0.0)
        loss = get_table_value(storage_df, unit_name, "Hourly storage loss as a share of SOC [-]", 0.00002)
        energy_capex_meur_per_mwh = get_named_value(capex_df, "Technology", unit_name, "Investment Cost", 1.0)

        power_per_energy = get_power_per_energy_ratio(ratio)

        if existing_power <= 0:
            existing_power = installed_energy * power_per_energy

        if max_power_invest <= 0:
            max_power_invest = max_energy_invest * power_per_energy

        power_capex_meur_per_mw = 0.15
        energy_capex_eur_per_mwh = energy_capex_meur_per_mwh * 1_000_000
        power_capex_eur_per_mw = power_capex_meur_per_mw * 1_000_000

        units.append({
            "ui_name": ui_name,
            "unit_name": unit_name,
            "safe": safe_name(unit_name),
            "installed_energy": installed_energy,
            "max_energy_invest": max_energy_invest,
            "existing_power": existing_power,
            "max_power_invest": max_power_invest,
            "efficiency": max(efficiency, 1e-6),
            "ratio": ratio,
            "power_per_energy": power_per_energy,
            "variable_cost": variable_cost,
            "loss": loss,
            "energy_capex_eur_per_mwh": energy_capex_eur_per_mwh,
            "power_capex_eur_per_mw": power_capex_eur_per_mw,
            "annual_energy_capex": energy_capex_eur_per_mwh * (crf + fixed_om_rate),
            "annual_power_capex": power_capex_eur_per_mw * (crf + fixed_om_rate),
            "crf": crf,
            "fixed_om_rate": fixed_om_rate
        })

    return units


# =========================================================
# 6. 第一阶段：容量规划优化 + 多储能 + 柔性负荷
# =========================================================

def solve_capacity_planning_optimization(
    planning_profiles,
    generator_df,
    storage_units,
    fuel_df,
    service_life,
    discount_rate_percent,
    fixed_om_rate_percent,
    import_export_capacity,
    rps_constraint,
    min_res_share,
    co2_constraint,
    max_co2,
    ceep_constraint,
    max_ceep,
    optimize_capacity,
    soc_min_percent,
    soc_max_percent,
    terminal_soc_percent,
    enable_flexible_load,
    shiftable_load_ratio,
    curtailable_load_ratio,
    load_shifting_cost,
    load_curtailment_cost
):
    H = len(planning_profiles)
    S = len(storage_units)
    annual_scale = 8760 / H

    soc_min = max(float(soc_min_percent), 0.0) / 100
    soc_max = min(max(float(soc_max_percent), soc_min_percent), 100.0) / 100
    terminal_soc = min(max(float(terminal_soc_percent), soc_min_percent), soc_max_percent) / 100

    shift_ratio = max(float(shiftable_load_ratio), 0.0) / 100 if enable_flexible_load else 0.0
    curtail_ratio = max(float(curtailable_load_ratio), 0.0) / 100 if enable_flexible_load else 0.0

    crf = calculate_crf(discount_rate_percent, service_life)
    fixed_om_rate = max(float(fixed_om_rate_percent), 0.0) / 100

    solar_installed = get_table_value(generator_df, "solar", "Installed Capacity [MW]", 0.0)
    wind_installed = get_table_value(generator_df, "wind", "Installed Capacity [MW]", 0.0)
    gas_installed = get_table_value(generator_df, "PP gas", "Installed Capacity [MW]", 0.0)

    solar_max_invest = get_table_value(generator_df, "solar", "Max Investment [MW]", 0.0) if optimize_capacity else 0.0
    wind_max_invest = get_table_value(generator_df, "wind", "Max Investment [MW]", 0.0) if optimize_capacity else 0.0

    solar_capex_eur_per_mw = get_table_value(generator_df, "solar", "Capital Investment Cost [M EUR/MW]", 0.56) * 1_000_000
    wind_capex_eur_per_mw = get_table_value(generator_df, "wind", "Capital Investment Cost [M EUR/MW]", 1.10) * 1_000_000

    annual_solar_capex = solar_capex_eur_per_mw * (crf + fixed_om_rate)
    annual_wind_capex = wind_capex_eur_per_mw * (crf + fixed_om_rate)

    gas_cost = get_named_value(fuel_df, "Fuel", "Gas", "Cost", 60.0)
    gas_co2_intensity = get_table_value(generator_df, "PP gas", "CO₂ Intensity [tCO₂/MWh]", 0.398)

    average_load = planning_profiles["Demand"].mean()
    gas_capacity = max(gas_installed, average_load * 0.5)

    idx_inv_solar = 0
    idx_inv_wind = 1
    offset = 2

    inv_energy_idx = {}
    inv_power_idx = {}
    for s, unit in enumerate(storage_units):
        inv_energy_idx[s] = offset
        offset += 1
        inv_power_idx[s] = offset
        offset += 1

    idx_solar = slice(offset, offset + H); offset += H
    idx_wind = slice(offset, offset + H); offset += H
    idx_gas = slice(offset, offset + H); offset += H
    idx_import = slice(offset, offset + H); offset += H
    idx_export = slice(offset, offset + H); offset += H
    idx_excess = slice(offset, offset + H); offset += H
    idx_unmet = slice(offset, offset + H); offset += H
    idx_shift_in = slice(offset, offset + H); offset += H
    idx_shift_out = slice(offset, offset + H); offset += H
    idx_curtail = slice(offset, offset + H); offset += H

    charge_idx = {}
    discharge_idx = {}
    soc_idx = {}
    for s in range(S):
        charge_idx[s] = slice(offset, offset + H); offset += H
        discharge_idx[s] = slice(offset, offset + H); offset += H
        soc_idx[s] = slice(offset, offset + H); offset += H

    n_var = offset
    c = np.zeros(n_var)

    c[idx_inv_solar] = annual_solar_capex
    c[idx_inv_wind] = annual_wind_capex

    for s, unit in enumerate(storage_units):
        c[inv_energy_idx[s]] = unit["annual_energy_capex"]
        c[inv_power_idx[s]] = unit["annual_power_capex"]

    c[idx_gas] = gas_cost * annual_scale
    c[idx_import] = planning_profiles["Import price"].values * annual_scale
    c[idx_export] = -0.2 * planning_profiles["Export price"].values * annual_scale
    c[idx_excess] = 20.0 * annual_scale
    c[idx_unmet] = 100000.0 * annual_scale

    # Shift_in 和 Shift_out 表示同一批可转移电量的两个方向，所以各承担一半转移补偿成本。
    c[idx_shift_in] = 0.5 * float(load_shifting_cost) * annual_scale
    c[idx_shift_out] = 0.5 * float(load_shifting_cost) * annual_scale
    c[idx_curtail] = float(load_curtailment_cost) * annual_scale

    for s, unit in enumerate(storage_units):
        c[charge_idx[s]] = unit["variable_cost"] * annual_scale
        c[discharge_idx[s]] = unit["variable_cost"] * annual_scale

    bounds = []
    bounds.append((0, solar_max_invest))
    bounds.append((0, wind_max_invest))

    for unit in storage_units:
        bounds.append((0, unit["max_energy_invest"] if optimize_capacity else 0.0))
        bounds.append((0, unit["max_power_invest"] if optimize_capacity else 0.0))

    for _ in range(H): bounds.append((0, None))  # Solar
    for _ in range(H): bounds.append((0, None))  # Wind
    for _ in range(H): bounds.append((0, gas_capacity))
    for _ in range(H): bounds.append((0, import_export_capacity))
    for _ in range(H): bounds.append((0, import_export_capacity))
    for _ in range(H): bounds.append((0, None))  # Excess
    for _ in range(H): bounds.append((0, None))  # Unmet

    demand_values = planning_profiles["Demand"].values
    for t in range(H): bounds.append((0, shift_ratio * demand_values[t]))  # Shift in
    for t in range(H): bounds.append((0, shift_ratio * demand_values[t]))  # Shift out
    for t in range(H): bounds.append((0, curtail_ratio * demand_values[t]))  # Curtail

    for _ in range(S):
        for _ in range(H): bounds.append((0, None))  # Charge
        for _ in range(H): bounds.append((0, None))  # Discharge
        for _ in range(H): bounds.append((0, None))  # SOC, planning SOC bounds are enforced by inequalities

    eq_rows = []
    eq_b = []
    ub_rows = []
    ub_b = []

    # 电力平衡：
    # Solar + Wind + Gas + Import + Discharge + Shift_out + Curtail + Unmet
    # = Demand + Charge + Export + Excess + Shift_in
    for t in range(H):
        entries = [
            (idx_solar.start + t, 1),
            (idx_wind.start + t, 1),
            (idx_gas.start + t, 1),
            (idx_import.start + t, 1),
            (idx_unmet.start + t, 1),
            (idx_shift_out.start + t, 1),
            (idx_curtail.start + t, 1),
            (idx_export.start + t, -1),
            (idx_excess.start + t, -1),
            (idx_shift_in.start + t, -1)
        ]
        for s in range(S):
            entries.append((discharge_idx[s].start + t, 1))
            entries.append((charge_idx[s].start + t, -1))
        eq_rows.append(entries)
        eq_b.append(planning_profiles["Demand"].iloc[t])

    # 可转移负荷能量守恒：总转入 = 总转出
    entries = []
    for t in range(H):
        entries.append((idx_shift_in.start + t, 1))
        entries.append((idx_shift_out.start + t, -1))
    eq_rows.append(entries)
    eq_b.append(0.0)

    # 储能 SOC 动态 + 规划阶段终端 SOC 等式约束
    for s, unit in enumerate(storage_units):
        eta = unit["efficiency"]
        loss = unit["loss"]
        existing_energy = unit["installed_energy"]

        for t in range(H):
            entries = [
                (soc_idx[s].start + t, 1),
                (charge_idx[s].start + t, -eta),
                (discharge_idx[s].start + t, 1 / eta)
            ]
            if t == 0:
                entries.append((inv_energy_idx[s], -0.5 * (1 - loss)))
                b_value = 0.5 * existing_energy * (1 - loss)
            else:
                entries.append((soc_idx[s].start + t - 1, -(1 - loss)))
                b_value = 0
            eq_rows.append(entries)
            eq_b.append(b_value)

        entries = [
            (soc_idx[s].start + H - 1, 1),
            (inv_energy_idx[s], -terminal_soc)
        ]
        eq_rows.append(entries)
        eq_b.append(terminal_soc * existing_energy)

    # 光伏/风电出力上限
    for t in range(H):
        cf = planning_profiles["Solar CF"].iloc[t]
        ub_rows.append([(idx_solar.start + t, 1), (idx_inv_solar, -cf)])
        ub_b.append(cf * solar_installed)

        cf = planning_profiles["Wind CF"].iloc[t]
        ub_rows.append([(idx_wind.start + t, 1), (idx_inv_wind, -cf)])
        ub_b.append(cf * wind_installed)

    # 储能功率/容量上限 + SOC安全区间 + P/E比例约束
    for s, unit in enumerate(storage_units):
        existing_energy = unit["installed_energy"]
        existing_power = unit["existing_power"]
        p_over_e = unit["power_per_energy"]

        # existing_power + inv_power <= p/e * (existing_energy + inv_energy)
        ub_rows.append([(inv_power_idx[s], 1), (inv_energy_idx[s], -p_over_e)])
        ub_b.append(p_over_e * existing_energy - existing_power)

        for t in range(H):
            ub_rows.append([(charge_idx[s].start + t, 1), (inv_power_idx[s], -1)])
            ub_b.append(existing_power)

            ub_rows.append([(discharge_idx[s].start + t, 1), (inv_power_idx[s], -1)])
            ub_b.append(existing_power)

            ub_rows.append([(soc_idx[s].start + t, 1), (inv_energy_idx[s], -soc_max)])
            ub_b.append(soc_max * existing_energy)

            ub_rows.append([(soc_idx[s].start + t, -1), (inv_energy_idx[s], soc_min)])
            ub_b.append(-soc_min * existing_energy)

    if rps_constraint:
        r = min_res_share / 100
        entries = []
        for t in range(H):
            entries.append((idx_solar.start + t, r - 1))
            entries.append((idx_wind.start + t, r - 1))
            entries.append((idx_gas.start + t, r))
        ub_rows.append(entries)
        ub_b.append(0)

    if co2_constraint:
        entries = []
        for t in range(H):
            entries.append((idx_gas.start + t, gas_co2_intensity))
        ub_rows.append(entries)
        ub_b.append(max_co2 * H / 8760)

    if ceep_constraint:
        entries = []
        for t in range(H):
            entries.append((idx_excess.start + t, 1))
        ub_rows.append(entries)
        ub_b.append(max_ceep / 100 * planning_profiles["Demand"].sum())

    A_eq = build_sparse_matrix(eq_rows, len(eq_rows), n_var)
    A_ub = build_sparse_matrix(ub_rows, len(ub_rows), n_var)

    result = linprog(
        c=c,
        A_ub=A_ub if len(ub_rows) > 0 else None,
        b_ub=np.array(ub_b) if len(ub_rows) > 0 else None,
        A_eq=A_eq,
        b_eq=np.array(eq_b),
        bounds=bounds,
        method="highs"
    )

    if not result.success:
        return None, result.message

    x = result.x

    planning_dispatch = pd.DataFrame({
        "Period": planning_profiles["Period"].values,
        "Demand": planning_profiles["Demand"].values,
        "Solar": x[idx_solar],
        "Wind": x[idx_wind],
        "Gas": x[idx_gas],
        "Import": x[idx_import],
        "Export": x[idx_export],
        "Excess": x[idx_excess],
        "Unmet": x[idx_unmet],
        "Shift in": x[idx_shift_in],
        "Shift out": x[idx_shift_out],
        "Curtailment": x[idx_curtail]
    })

    total_charge = np.zeros(H)
    total_discharge = np.zeros(H)
    total_soc = np.zeros(H)

    storage_investments = {}
    for s, unit in enumerate(storage_units):
        charge = x[charge_idx[s]]
        discharge = x[discharge_idx[s]]
        soc = x[soc_idx[s]]
        total_charge += charge
        total_discharge += discharge
        total_soc += soc

        safe = unit["safe"]
        planning_dispatch[f"Charge_{safe}"] = charge
        planning_dispatch[f"Discharge_{safe}"] = discharge
        planning_dispatch[f"SOC_{safe}"] = soc

        storage_investments[unit["unit_name"]] = {
            "energy": float(x[inv_energy_idx[s]]),
            "power": float(x[inv_power_idx[s]])
        }

    planning_dispatch["Storage charge"] = total_charge
    planning_dispatch["Storage discharge"] = total_discharge
    planning_dispatch["SOC"] = total_soc
    planning_dispatch["Adjusted demand"] = (
        planning_dispatch["Demand"]
        + planning_dispatch["Shift in"]
        - planning_dispatch["Shift out"]
        - planning_dispatch["Curtailment"]
    )
    planning_dispatch["Served demand"] = planning_dispatch["Adjusted demand"] - planning_dispatch["Unmet"]
    planning_dispatch["Net supply"] = (
        planning_dispatch["Solar"]
        + planning_dispatch["Wind"]
        + planning_dispatch["Gas"]
        + planning_dispatch["Import"]
        + planning_dispatch["Storage discharge"]
        - planning_dispatch["Storage charge"]
        - planning_dispatch["Export"]
        - planning_dispatch["Excess"]
    )
    planning_dispatch["Balance error"] = planning_dispatch["Net supply"] - planning_dispatch["Served demand"]

    solar_invest = float(x[idx_inv_solar])
    wind_invest = float(x[idx_inv_wind])

    investment_annualized_cost = solar_invest * solar_capex_eur_per_mw * crf + wind_invest * wind_capex_eur_per_mw * crf
    fixed_om_cost = solar_invest * solar_capex_eur_per_mw * fixed_om_rate + wind_invest * wind_capex_eur_per_mw * fixed_om_rate

    storage_cost_rows = []
    for s, unit in enumerate(storage_units):
        energy_invest = float(x[inv_energy_idx[s]])
        power_invest = float(x[inv_power_idx[s]])

        energy_annualized = energy_invest * unit["energy_capex_eur_per_mwh"] * crf
        energy_om = energy_invest * unit["energy_capex_eur_per_mwh"] * fixed_om_rate
        power_annualized = power_invest * unit["power_capex_eur_per_mw"] * crf
        power_om = power_invest * unit["power_capex_eur_per_mw"] * fixed_om_rate

        investment_annualized_cost += energy_annualized + power_annualized
        fixed_om_cost += energy_om + power_om

        storage_cost_rows.append({
            "Technology": unit["unit_name"],
            "Annualized energy CAPEX [EUR/year]": energy_annualized,
            "Fixed O&M for energy capacity [EUR/year]": energy_om,
            "Annualized power CAPEX [EUR/year]": power_annualized,
            "Fixed O&M for power capacity [EUR/year]": power_om
        })

    total_annual_cost = float(result.fun)
    estimated_operating_cost = total_annual_cost - investment_annualized_cost - fixed_om_cost

    flexible_load_cost = (
        planning_dispatch["Shift in"].sum() * 0.5 * float(load_shifting_cost)
        + planning_dispatch["Shift out"].sum() * 0.5 * float(load_shifting_cost)
        + planning_dispatch["Curtailment"].sum() * float(load_curtailment_cost)
    ) * annual_scale

    planning_result = {
        "solar_invest": solar_invest,
        "wind_invest": wind_invest,
        "storage_investments": storage_investments,
        "planning_objective": total_annual_cost,
        "planning_status": "V11 source-load-storage capacity planning with flexible load solved successfully.",
        "planning_horizon_hours": H,
        "annual_scale": annual_scale,
        "gas_capacity": gas_capacity,
        "crf": crf,
        "discount_rate_percent": discount_rate_percent,
        "fixed_om_rate_percent": fixed_om_rate_percent,
        "annualized_investment_cost": investment_annualized_cost,
        "fixed_om_cost": fixed_om_cost,
        "estimated_operating_cost": estimated_operating_cost,
        "total_annual_cost": total_annual_cost,
        "storage_cost_rows": storage_cost_rows,
        "solar_annualized_capex": solar_invest * solar_capex_eur_per_mw * crf,
        "solar_fixed_om": solar_invest * solar_capex_eur_per_mw * fixed_om_rate,
        "wind_annualized_capex": wind_invest * wind_capex_eur_per_mw * crf,
        "wind_fixed_om": wind_invest * wind_capex_eur_per_mw * fixed_om_rate,
        "flexible_load_cost": flexible_load_cost
    }

    return planning_result, planning_dispatch


# =========================================================
# 7. 第二阶段：多储能 48h 调度优化 + 柔性负荷
# =========================================================

def solve_linear_dispatch_multi_storage(
    profiles,
    solar_capacity,
    wind_capacity,
    gas_capacity,
    storage_units,
    import_export_capacity,
    gas_cost,
    rps_constraint,
    min_res_share,
    co2_constraint,
    max_co2,
    gas_co2_intensity,
    ceep_constraint,
    max_ceep,
    initial_socs,
    soc_min_percent,
    soc_max_percent,
    terminal_soc_percent,
    enable_flexible_load,
    shiftable_load_ratio,
    curtailable_load_ratio,
    load_shifting_cost,
    load_curtailment_cost
):
    T = len(profiles)
    S = len(storage_units)

    soc_min = max(float(soc_min_percent), 0.0) / 100
    soc_max = min(max(float(soc_max_percent), soc_min_percent), 100.0) / 100
    terminal_soc = min(max(float(terminal_soc_percent), soc_min_percent), soc_max_percent) / 100

    shift_ratio = max(float(shiftable_load_ratio), 0.0) / 100 if enable_flexible_load else 0.0
    curtail_ratio = max(float(curtailable_load_ratio), 0.0) / 100 if enable_flexible_load else 0.0

    offset = 0
    idx_solar = slice(offset, offset + T); offset += T
    idx_wind = slice(offset, offset + T); offset += T
    idx_gas = slice(offset, offset + T); offset += T
    idx_import = slice(offset, offset + T); offset += T
    idx_export = slice(offset, offset + T); offset += T
    idx_excess = slice(offset, offset + T); offset += T
    idx_unmet = slice(offset, offset + T); offset += T
    idx_shift_in = slice(offset, offset + T); offset += T
    idx_shift_out = slice(offset, offset + T); offset += T
    idx_curtail = slice(offset, offset + T); offset += T

    charge_idx = {}
    discharge_idx = {}
    soc_idx = {}
    for s in range(S):
        charge_idx[s] = slice(offset, offset + T); offset += T
        discharge_idx[s] = slice(offset, offset + T); offset += T
        soc_idx[s] = slice(offset, offset + T); offset += T

    n_var = offset
    c = np.zeros(n_var)

    c[idx_gas] = gas_cost
    c[idx_import] = profiles["Import price"].values
    c[idx_export] = -0.2 * profiles["Export price"].values
    c[idx_excess] = 20.0
    c[idx_unmet] = 100000.0
    c[idx_shift_in] = 0.5 * float(load_shifting_cost)
    c[idx_shift_out] = 0.5 * float(load_shifting_cost)
    c[idx_curtail] = float(load_curtailment_cost)

    for s, unit in enumerate(storage_units):
        c[charge_idx[s]] = unit["variable_cost"]
        c[discharge_idx[s]] = unit["variable_cost"]

    bounds = []
    for t in range(T): bounds.append((0, solar_capacity * profiles["Solar CF"].iloc[t]))
    for t in range(T): bounds.append((0, wind_capacity * profiles["Wind CF"].iloc[t]))
    for _ in range(T): bounds.append((0, gas_capacity))
    for _ in range(T): bounds.append((0, import_export_capacity))
    for _ in range(T): bounds.append((0, import_export_capacity))
    for _ in range(T): bounds.append((0, None))  # Excess
    for _ in range(T): bounds.append((0, None))  # Unmet

    demand_values = profiles["Demand"].values
    for t in range(T): bounds.append((0, shift_ratio * demand_values[t]))
    for t in range(T): bounds.append((0, shift_ratio * demand_values[t]))
    for t in range(T): bounds.append((0, curtail_ratio * demand_values[t]))

    for unit in storage_units:
        energy_capacity = max(unit["final_energy"], 0.0)
        power_capacity = max(unit["final_power"], 0.0)
        soc_lower = soc_min * energy_capacity
        soc_upper = soc_max * energy_capacity
        for _ in range(T): bounds.append((0, power_capacity))
        for _ in range(T): bounds.append((0, power_capacity))
        for _ in range(T): bounds.append((soc_lower, soc_upper))

    eq_rows = []
    eq_b = []
    ub_rows = []
    ub_b = []

    for t in range(T):
        entries = [
            (idx_solar.start + t, 1),
            (idx_wind.start + t, 1),
            (idx_gas.start + t, 1),
            (idx_import.start + t, 1),
            (idx_unmet.start + t, 1),
            (idx_shift_out.start + t, 1),
            (idx_curtail.start + t, 1),
            (idx_export.start + t, -1),
            (idx_excess.start + t, -1),
            (idx_shift_in.start + t, -1)
        ]
        for s in range(S):
            entries.append((discharge_idx[s].start + t, 1))
            entries.append((charge_idx[s].start + t, -1))
        eq_rows.append(entries)
        eq_b.append(profiles["Demand"].iloc[t])

    # 可转移负荷守恒。为了滚动调度的可执行性，前24小时和后24小时分别守恒。
    if enable_flexible_load and T >= 48:
        ranges = [(0, 24), (24, T)]
    else:
        ranges = [(0, T)]

    for start, end in ranges:
        entries = []
        for t in range(start, end):
            entries.append((idx_shift_in.start + t, 1))
            entries.append((idx_shift_out.start + t, -1))
        eq_rows.append(entries)
        eq_b.append(0.0)

    # SOC动态 + 窗口末端SOC保留
    for s, unit in enumerate(storage_units):
        eta = unit["efficiency"]
        loss = unit["loss"]
        final_energy = max(unit["final_energy"], 0.0)
        initial_soc = initial_socs.get(unit["unit_name"], final_energy * 0.5)
        initial_soc = min(max(initial_soc, soc_min * final_energy), soc_max * final_energy) if final_energy > 0 else 0.0

        for t in range(T):
            entries = [
                (soc_idx[s].start + t, 1),
                (charge_idx[s].start + t, -eta),
                (discharge_idx[s].start + t, 1 / eta)
            ]
            if t == 0:
                b_value = initial_soc * (1 - loss)
            else:
                entries.append((soc_idx[s].start + t - 1, -(1 - loss)))
                b_value = 0
            eq_rows.append(entries)
            eq_b.append(b_value)

        ub_rows.append([(soc_idx[s].start + T - 1, -1)])
        ub_b.append(-terminal_soc * final_energy)

    if rps_constraint:
        r = min_res_share / 100
        entries = []
        for t in range(T):
            entries.append((idx_solar.start + t, r - 1))
            entries.append((idx_wind.start + t, r - 1))
            entries.append((idx_gas.start + t, r))
        ub_rows.append(entries)
        ub_b.append(0)

    if co2_constraint:
        entries = []
        for t in range(T):
            entries.append((idx_gas.start + t, gas_co2_intensity))
        ub_rows.append(entries)
        ub_b.append(max_co2 * T / 8760)

    if ceep_constraint:
        entries = []
        for t in range(T):
            entries.append((idx_excess.start + t, 1))
        ub_rows.append(entries)
        ub_b.append(max_ceep / 100 * profiles["Demand"].sum())

    A_eq = build_sparse_matrix(eq_rows, len(eq_rows), n_var)
    A_ub = build_sparse_matrix(ub_rows, len(ub_rows), n_var)

    result = linprog(
        c=c,
        A_ub=A_ub if len(ub_rows) > 0 else None,
        b_ub=np.array(ub_b) if len(ub_rows) > 0 else None,
        A_eq=A_eq,
        b_eq=np.array(eq_b),
        bounds=bounds,
        method="highs"
    )

    if not result.success:
        return None, result.message

    x = result.x

    dispatch_df = pd.DataFrame({
        "Period": profiles["Period"].values,
        "Demand": profiles["Demand"].values,
        "Solar": x[idx_solar],
        "Wind": x[idx_wind],
        "Gas": x[idx_gas],
        "Import": x[idx_import],
        "Export": x[idx_export],
        "Excess": x[idx_excess],
        "Unmet": x[idx_unmet],
        "Shift in": x[idx_shift_in],
        "Shift out": x[idx_shift_out],
        "Curtailment": x[idx_curtail]
    })

    total_charge = np.zeros(T)
    total_discharge = np.zeros(T)
    total_soc = np.zeros(T)

    for s, unit in enumerate(storage_units):
        safe = unit["safe"]
        charge = x[charge_idx[s]]
        discharge = x[discharge_idx[s]]
        soc = x[soc_idx[s]]

        dispatch_df[f"Charge_{safe}"] = charge
        dispatch_df[f"Discharge_{safe}"] = discharge
        dispatch_df[f"SOC_{safe}"] = soc

        total_charge += charge
        total_discharge += discharge
        total_soc += soc

    dispatch_df["Storage charge"] = total_charge
    dispatch_df["Storage discharge"] = total_discharge
    dispatch_df["SOC"] = total_soc
    dispatch_df["Adjusted demand"] = (
        dispatch_df["Demand"]
        + dispatch_df["Shift in"]
        - dispatch_df["Shift out"]
        - dispatch_df["Curtailment"]
    )
    dispatch_df["Served demand"] = dispatch_df["Adjusted demand"] - dispatch_df["Unmet"]
    dispatch_df["Net supply"] = (
        dispatch_df["Solar"]
        + dispatch_df["Wind"]
        + dispatch_df["Gas"]
        + dispatch_df["Import"]
        + dispatch_df["Storage discharge"]
        - dispatch_df["Storage charge"]
        - dispatch_df["Export"]
        - dispatch_df["Excess"]
    )
    dispatch_df["Balance error"] = dispatch_df["Net supply"] - dispatch_df["Served demand"]

    return dispatch_df, result.fun


# =========================================================
# 8. 第二阶段：多储能 48 小时滚动优化
# =========================================================

def solve_rolling_dispatch_multi_storage(
    full_profiles,
    rolling_days,
    solar_capacity,
    wind_capacity,
    gas_capacity,
    storage_units,
    import_export_capacity,
    gas_cost,
    rps_constraint,
    min_res_share,
    co2_constraint,
    max_co2,
    gas_co2_intensity,
    ceep_constraint,
    max_ceep,
    soc_min_percent,
    soc_max_percent,
    terminal_soc_percent,
    enable_flexible_load,
    shiftable_load_ratio,
    curtailable_load_ratio,
    load_shifting_cost,
    load_curtailment_cost
):
    all_saved_results = []
    rolling_logs = []

    soc_min = max(float(soc_min_percent), 0.0) / 100
    soc_max = min(max(float(soc_max_percent), soc_min_percent), 100.0) / 100

    current_socs = {}
    for unit in storage_units:
        final_energy = max(unit["final_energy"], 0.0)
        current_socs[unit["unit_name"]] = min(max(final_energy * 0.5, soc_min * final_energy), soc_max * final_energy) if final_energy > 0 else 0.0

    for day in range(rolling_days):
        start_hour = day * 24
        real_24h = full_profiles.iloc[start_hour:start_hour + 24].copy()
        real_next_24h = full_profiles.iloc[start_hour + 24:start_hour + 48].copy()

        forecast_24h = make_forecast_profiles(real_next_day=real_next_24h, seed=100 + day)
        window_48h = pd.concat([real_24h, forecast_24h], ignore_index=True)

        dispatch_48h, objective_value = solve_linear_dispatch_multi_storage(
            profiles=window_48h,
            solar_capacity=solar_capacity,
            wind_capacity=wind_capacity,
            gas_capacity=gas_capacity,
            storage_units=storage_units,
            import_export_capacity=import_export_capacity,
            gas_cost=gas_cost,
            rps_constraint=rps_constraint,
            min_res_share=min_res_share,
            co2_constraint=co2_constraint,
            max_co2=max_co2,
            gas_co2_intensity=gas_co2_intensity,
            ceep_constraint=ceep_constraint,
            max_ceep=max_ceep,
            initial_socs=current_socs,
            soc_min_percent=soc_min_percent,
            soc_max_percent=soc_max_percent,
            terminal_soc_percent=terminal_soc_percent,
            enable_flexible_load=enable_flexible_load,
            shiftable_load_ratio=shiftable_load_ratio,
            curtailable_load_ratio=curtailable_load_ratio,
            load_shifting_cost=load_shifting_cost,
            load_curtailment_cost=load_curtailment_cost
        )

        if dispatch_48h is None:
            return None, None, f"Rolling optimization failed on day {day + 1}: {objective_value}"

        saved_24h = dispatch_48h.iloc[:24].copy()
        saved_24h["Rolling day"] = day + 1
        saved_24h["Window type"] = "real 24h result"
        all_saved_results.append(saved_24h)

        log_item = {
            "Rolling day": day + 1,
            "Window start period": int(real_24h["Period"].iloc[0]),
            "Window end period": int(real_next_24h["Period"].iloc[-1]),
            "Saved periods": "first 24 hours",
            "Objective value of 48h window": objective_value,
            "Max absolute balance error [MW]": float(np.abs(saved_24h["Balance error"]).max()),
            "Shift in saved 24h [MWh]": float(saved_24h["Shift in"].sum()),
            "Shift out saved 24h [MWh]": float(saved_24h["Shift out"].sum()),
            "Curtailment saved 24h [MWh]": float(saved_24h["Curtailment"].sum())
        }

        for unit in storage_units:
            safe = unit["safe"]
            final_soc = float(saved_24h[f"SOC_{safe}"].iloc[-1])
            current_socs[unit["unit_name"]] = final_soc
            log_item[f"Final SOC {unit['unit_name']} [MWh]"] = final_soc

        rolling_logs.append(log_item)

    final_dispatch = pd.concat(all_saved_results, ignore_index=True)
    rolling_log_df = pd.DataFrame(rolling_logs)
    return final_dispatch, rolling_log_df, "success"


# =========================================================
# 9. 结果图
# =========================================================

def create_result_figures(result_df, investment_df, storage_units, planning_dispatch=None, cost_breakdown_df=None):
    figures = {}

    fig1, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(result_df["Period"], result_df["Solar"], label="Solar")
    ax1.plot(result_df["Period"], result_df["Wind"], label="Wind")
    ax1.plot(result_df["Period"], result_df["Gas"], label="Gas")
    ax1.plot(result_df["Period"], result_df["Import"], label="Import")
    ax1.plot(result_df["Period"], result_df["Storage discharge"], label="Storage output")
    ax1.set_xlabel("Period")
    ax1.set_ylabel("Power [MW]")
    ax1.set_title("Power generation")
    ax1.legend()
    figures["power_generation.png"] = fig_to_bytes(fig1)

    gen_df = investment_df[investment_df["Unit"].isin(["MW"])]
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.bar(gen_df["Technology"], gen_df["Additional capacity"])
    ax2.set_ylabel("Additional capacity [MW]")
    ax2.set_title("Investments into generation and storage power capacities")
    ax2.tick_params(axis="x", rotation=30)
    figures["generation_and_power_investment.png"] = fig_to_bytes(fig2)

    energy_df = investment_df[investment_df["Unit"].isin(["MWh"])]
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    ax3.bar(energy_df["Technology"], energy_df["Additional capacity"])
    ax3.set_ylabel("Additional capacity [MWh]")
    ax3.set_title("Investments into storage energy capacities")
    ax3.tick_params(axis="x", rotation=30)
    figures["storage_energy_investment.png"] = fig_to_bytes(fig3)

    fig4, ax4 = plt.subplots(figsize=(10, 4))
    ax4.plot(result_df["Period"], result_df["Storage discharge"], label="Total discharge")
    ax4.plot(result_df["Period"], -result_df["Storage charge"], label="Total charge")
    ax4.axhline(0, linewidth=0.8)
    ax4.set_xlabel("Period")
    ax4.set_ylabel("Power [MW]")
    ax4.set_title("Total input/output to storage")
    ax4.legend()
    figures["storage_input_output.png"] = fig_to_bytes(fig4)

    fig5, ax5 = plt.subplots(figsize=(10, 4))
    ax5.plot(result_df["Period"], result_df["SOC"], label="Total SOC")
    ax5.set_xlabel("Period")
    ax5.set_ylabel("SOC [MWh]")
    ax5.set_title("Total storage SOC")
    ax5.legend()
    figures["storage_soc.png"] = fig_to_bytes(fig5)

    fig6, ax6 = plt.subplots(figsize=(10, 4))
    for unit in storage_units:
        col = f"SOC_{unit['safe']}"
        if col in result_df.columns:
            ax6.plot(result_df["Period"], result_df[col], label=unit["unit_name"])
    ax6.set_xlabel("Period")
    ax6.set_ylabel("SOC [MWh]")
    ax6.set_title("Storage SOC by technology")
    ax6.legend()
    figures["storage_soc_by_technology.png"] = fig_to_bytes(fig6)

    fig7, ax7 = plt.subplots(figsize=(10, 4))
    ax7.plot(result_df["Period"], result_df["Demand"], label="Original demand")
    ax7.plot(result_df["Period"], result_df["Adjusted demand"], label="Adjusted demand")
    ax7.set_xlabel("Period")
    ax7.set_ylabel("Power [MW]")
    ax7.set_title("Original demand vs adjusted demand")
    ax7.legend()
    figures["original_vs_adjusted_demand.png"] = fig_to_bytes(fig7)

    fig8, ax8 = plt.subplots(figsize=(10, 4))
    ax8.plot(result_df["Period"], result_df["Shift in"], label="Shift in")
    ax8.plot(result_df["Period"], -result_df["Shift out"], label="Shift out")
    ax8.plot(result_df["Period"], -result_df["Curtailment"], label="Curtailment")
    ax8.axhline(0, linewidth=0.8)
    ax8.set_xlabel("Period")
    ax8.set_ylabel("Power [MW]")
    ax8.set_title("Flexible load response")
    ax8.legend()
    figures["flexible_load_response.png"] = fig_to_bytes(fig8)

    fig9, ax9 = plt.subplots(figsize=(10, 4))
    ax9.plot(result_df["Period"], result_df["Demand"], label="Original demand")
    ax9.plot(result_df["Period"], result_df["Net supply"], label="Net supply")
    ax9.plot(result_df["Period"], result_df["Served demand"], label="Served adjusted demand")
    ax9.set_xlabel("Period")
    ax9.set_ylabel("Power [MW]")
    ax9.set_title("Demand and net supply balance")
    ax9.legend()
    figures["demand_net_supply_balance.png"] = fig_to_bytes(fig9)

    fig10, ax10 = plt.subplots(figsize=(10, 4))
    ax10.plot(result_df["Period"], result_df["Balance error"], label="Balance error")
    ax10.set_xlabel("Period")
    ax10.set_ylabel("MW")
    ax10.set_title("Power balance error")
    ax10.legend()
    figures["power_balance_error.png"] = fig_to_bytes(fig10)

    fig11, ax11 = plt.subplots(figsize=(10, 4))
    ax11.plot(result_df["Period"], result_df["Excess"], label="Excess electricity")
    ax11.plot(result_df["Period"], result_df["Unmet"], label="Unmet demand")
    ax11.set_xlabel("Period")
    ax11.set_ylabel("Energy [MWh]")
    ax11.set_title("Excess electricity and unmet demand")
    ax11.legend()
    figures["excess_unmet.png"] = fig_to_bytes(fig11)

    if cost_breakdown_df is not None and not cost_breakdown_df.empty:
        fig12, ax12 = plt.subplots(figsize=(8, 4))
        plot_df = cost_breakdown_df.copy()
        plot_df = plot_df[plot_df["Value [EUR/year]"].abs() > 1e-6]
        ax12.bar(plot_df["Cost item"], plot_df["Value [EUR/year]"])
        ax12.set_ylabel("EUR/year")
        ax12.set_title("Annual cost breakdown")
        ax12.tick_params(axis="x", rotation=30)
        figures["annual_cost_breakdown.png"] = fig_to_bytes(fig12)

    if planning_dispatch is not None and not planning_dispatch.empty:
        sample = planning_dispatch.iloc[:min(168, len(planning_dispatch))]
        fig13, ax13 = plt.subplots(figsize=(10, 4))
        ax13.plot(sample["Period"], sample["Solar"], label="Solar")
        ax13.plot(sample["Period"], sample["Wind"], label="Wind")
        ax13.plot(sample["Period"], sample["Gas"], label="Gas")
        ax13.plot(sample["Period"], sample["Import"], label="Import")
        ax13.set_xlabel("Period")
        ax13.set_ylabel("Power [MW]")
        ax13.set_title("Capacity planning dispatch preview")
        ax13.legend()
        figures["capacity_planning_dispatch_preview.png"] = fig_to_bytes(fig13)

    return figures


# =========================================================
# 10. 页面布局
# =========================================================

left, right = st.columns([1, 2])

with left:
    scenario_name = st.text_input("Name of scenario:", value="test")

    st.markdown("## Include:")

    rps_constraint = st.checkbox("RPS constraint", value=True, help="Apply minimum renewable share requirement for generation")
    co2_constraint = st.checkbox("CO₂ constraint", value=True, help="Apply maximum CO₂ emission limits during optimization")
    ceep_constraint = st.checkbox("CEEP constraint", value=True, help="Limit Critical Excess Electricity Production to allowed level")
    optimize_capacity = st.checkbox("Optimize generation capacity", value=True, help="Allow capacity expansion of generation and storage technologies")
    restrict_investments = st.checkbox("Restrict investments", value=False, help="Reserved option for future investment zoning limits")

    st.markdown("## Enable storage technologies:")

    select_all_storage = st.checkbox("Select all storage technologies", value=False)
    use_all_ratios = st.checkbox("Select all predefined ratios", value=False)

    storage_names = [
        "Li-ion storage",
        "Gravity storage",
        "CAES",
        "LAES",
        "VRFB",
        "SMES",
        "Flywheel storage",
        "Ultracapacitor"
    ]

    storage_selected = {}
    for name in storage_names:
        storage_selected[name] = st.checkbox(name, value=True if name == "Li-ion storage" else select_all_storage)
        st.checkbox(f"Use ratio for {name}", value=use_all_ratios, key=f"ratio_{name}")

    st.markdown("## Demand Response / Flexible Load:")

    enable_flexible_load = st.checkbox(
        "Enable flexible load",
        value=True,
        help="Allow shiftable and curtailable load to participate in optimization."
    )

    shiftable_load_ratio = st.number_input(
        "Shiftable load ratio [%]",
        value=20.0,
        min_value=0.0,
        max_value=80.0,
        help="Maximum share of hourly demand that can be shifted in or out."
    )

    curtailable_load_ratio = st.number_input(
        "Curtailable load ratio [%]",
        value=5.0,
        min_value=0.0,
        max_value=50.0,
        help="Maximum share of hourly demand that can be curtailed."
    )

    load_shifting_cost = st.number_input(
        "Load shifting cost [EUR/MWh]",
        value=20.0,
        min_value=0.0,
        help="Compensation cost for shifting flexible load."
    )

    load_curtailment_cost = st.number_input(
        "Load curtailment cost [EUR/MWh]",
        value=500.0,
        min_value=0.0,
        help="Compensation cost for curtailing load. It should be lower than unmet demand penalty but higher than normal operation cost."
    )

    st.markdown("## Model Parameters:")

    total_demand = st.number_input("Total electricity demand [MWh]", value=1000000.0)
    service_life = st.number_input("Service life [years]", value=25)

    discount_rate = st.number_input(
        "Discount rate [%]",
        value=5.0,
        min_value=0.0,
        max_value=30.0,
        help="Used to calculate the capital recovery factor for annualized investment cost."
    )

    fixed_om_rate = st.number_input(
        "Fixed O&M rate [% of CAPEX/year]",
        value=2.0,
        min_value=0.0,
        max_value=20.0,
        help="Annual fixed operation and maintenance cost as a percentage of initial CAPEX."
    )

    st.markdown("## Storage Operation Constraints:")

    soc_min_percent = st.number_input(
        "Minimum SOC [% of capacity]",
        value=10.0,
        min_value=0.0,
        max_value=50.0,
        help="Avoids completely empty storage operation."
    )

    soc_max_percent = st.number_input(
        "Maximum SOC [% of capacity]",
        value=90.0,
        min_value=50.0,
        max_value=100.0,
        help="Avoids constantly full storage operation."
    )

    terminal_soc_percent = st.number_input(
        "Terminal SOC requirement [% of capacity]",
        value=20.0,
        min_value=0.0,
        max_value=100.0,
        help="Requires storage to keep a reserve at the end of each 48h rolling window."
    )

    no_load_cost = st.number_input("No-load electricity cost [€/MW]", value=1000.0)
    import_export_capacity = st.number_input("Import/export capacity [MW]", value=10.0)
    import_price = st.number_input("Average electricity import price [EUR/MWh]", value=100.0)
    export_price = st.number_input("Average electricity export price [EUR/MWh]", value=80.0)
    min_res_share = st.number_input("Minimum RES share [%]", value=90.0)
    max_co2 = st.number_input("Maximum CO₂ emissions [tCO₂]", value=1000000.0)
    max_ceep = st.number_input("Maximum CEEP [%]", value=5.0)

    rolling_days = st.number_input(
        "Rolling days for myopic phase",
        min_value=1,
        max_value=30,
        value=30,
        help="V11 focuses on a 30-day rolling horizon for stable cloud deployment."
    )

    planning_hours = st.number_input(
        "Representative hours for capacity planning",
        min_value=48,
        max_value=720,
        value=168,
        step=24,
        help="Representative hours are used for capacity planning to keep the cloud version responsive."
    )

    st.markdown("## Electricity Price Distribution CSV")

    uploaded_csv = st.file_uploader("Upload custom electricity price CSV or full profile CSV", type=["csv"])

    country_code = st.selectbox("Country code", ["HR", "DE", "FR", "AT", "BE", "BG", "CZ", "DK", "ES", "SE"])

    template_df = generate_profiles(total_demand=total_demand, import_price=import_price, export_price=export_price, hours=8760)
    template_df_for_download = template_df.rename(columns={
        "Period": "period",
        "Demand": "demand",
        "Solar CF": "solar_cf",
        "Wind CF": "wind_cf",
        "Import price": "import_price",
        "Export price": "export_price"
    })

    st.download_button(
        label="Download input CSV template",
        data=template_df_for_download.to_csv(index=False),
        file_name="storemore_input_template.csv",
        mime="text/csv"
    )


with right:
    st.markdown("## Data")

    st.markdown("### Modify Generator Parameters")
    generator_default = pd.DataFrame({
        "Unit Name": ["PP gas", "solar", "wind"],
        "Installed Capacity [MW]": [0.0, 10.0, 20.0],
        "Max Investment [MW]": [0.0, 300.0, 300.0],
        "Efficiency [share]": [0.31, 0.0, 0.0],
        "Capital Investment Cost [M EUR/MW]": [1.3, 0.56, 1.1],
        "CO₂ Intensity [tCO₂/MWh]": [0.398, 0.0, 0.0]
    })
    generator_df = st.data_editor(generator_default, num_rows="fixed", use_container_width=True, key="generator_editor")

    st.markdown("### Storage Tech Data")
    storage_default = pd.DataFrame({
        "Unit Name": ["Liion storage", "Gravity storage", "CAES", "LAES", "VRFB", "SMES", "Flywheel storage", "Ultracapacitor"],
        "Max Investment [MWh]": [300.0, 200.0, 300.0, 300.0, 200.0, 50.0, 50.0, 30.0],
        "Installed Capacity [MWh]": [2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "Efficiency [-]": [0.90, 0.84, 0.51, 0.50, 0.75, 0.925, 0.90, 0.92],
        "Storage Ratio [-]": [0.5, 0.17, 0.07, 0.5, 0.1, 1.0, 2.0, 5.0],
        "Variable Cost [EUR/MWh]": [1.0, 15.0, 30.0, 80.0, 60.0, 55.0, 35.0, 55.0],
        "Input/output capacity [MW]": [0.0] * 8,
        "Maximum investment into input/output system [MW]": [0.0] * 8,
        "Hourly storage loss as a share of SOC [-]": [0.00002, 0.000001, 0.000001, 0.000001, 0.00001, 0.001, 0.03, 0.003]
    })
    storage_df = st.data_editor(storage_default, num_rows="fixed", use_container_width=True, key="storage_editor")

    st.markdown("### Annual Investment Cost")
    capex_default = pd.DataFrame({
        "Technology": ["Liion storage", "Gravity storage", "CAES", "LAES", "VRFB", "SMES", "Flywheel storage", "Ultracapacitor"],
        "Investment Cost": [1.042, 5.92, 9.0, 1.17, 20.0, 1.15, 0.90, 1.20],
        "Unit": ["M EUR/MWh"] * 8,
        "Description": [
            "Lithium-ion battery storage",
            "Gravity-based energy storage",
            "Compressed Air Energy Storage",
            "Liquid Air Energy Storage",
            "Vanadium Redox Flow Battery",
            "Superconducting Magnetic Energy Storage",
            "Flywheel energy storage",
            "Ultracapacitor energy storage"
        ]
    })
    capex_df = st.data_editor(capex_default, num_rows="fixed", use_container_width=True, key="capex_editor")

    st.markdown("### Fuel Costs")
    fuel_default = pd.DataFrame({
        "Fuel": ["Gas", "Solar", "Wind"],
        "Cost": [60.0, 0.0, 0.0],
        "Unit": ["EUR/MWh", "EUR/MWh", "EUR/MWh"]
    })
    fuel_df = st.data_editor(fuel_default, num_rows="fixed", use_container_width=True, key="fuel_editor")


# =========================================================
# 11. 运行区
# =========================================================

st.divider()

col_start, col_quit = st.columns([1, 1])
with col_start:
    start = st.button("Start simulation")
with col_quit:
    quit_button = st.button("Quit")

if quit_button:
    st.warning("Simulation stopped.")

if start:
    st.markdown("## Model Status")
    status_text = st.empty()
    progress_bar = st.progress(0)

    if soc_min_percent >= soc_max_percent:
        st.error("Minimum SOC must be lower than Maximum SOC.")
        st.stop()
    if not (soc_min_percent <= terminal_soc_percent <= soc_max_percent):
        st.error("Terminal SOC requirement must be between Minimum SOC and Maximum SOC.")
        st.stop()
    if load_curtailment_cost >= 100000:
        st.warning("Load curtailment cost is close to unmet demand penalty. Curtailment may rarely be used.")

    crf_value = calculate_crf(discount_rate, service_life)

    selected_storage_units = get_selected_storage_units(
        storage_selected,
        storage_df,
        capex_df,
        service_life,
        discount_rate,
        fixed_om_rate
    )

    if len(selected_storage_units) == 0:
        st.warning("No storage technology selected. The model will run without storage.")

    required_hours = int(rolling_days) * 24 + 24
    required_hours_for_profiles = max(required_hours, int(planning_hours))

    try:
        profiles, profile_source_message = load_profiles_from_csv(
            uploaded_file=uploaded_csv,
            country_code=country_code,
            total_demand=total_demand,
            import_price=import_price,
            export_price=export_price,
            required_hours=required_hours_for_profiles
        )
        st.info(profile_source_message)
    except Exception as e:
        status_text.error("MODEL FAILED")
        st.error("Failed to load input profiles.")
        st.write("Reason:", str(e))
        st.stop()

    # 第一阶段
    status_text.success("Solving first phase - V11 source-load-storage capacity planning optimization")
    for i in range(0, 25):
        progress_bar.progress(i)
        time.sleep(0.01)

    planning_profiles = profiles.iloc[:int(planning_hours)].copy()

    planning_result, planning_dispatch = solve_capacity_planning_optimization(
        planning_profiles=planning_profiles,
        generator_df=generator_df,
        storage_units=selected_storage_units,
        fuel_df=fuel_df,
        service_life=service_life,
        discount_rate_percent=discount_rate,
        fixed_om_rate_percent=fixed_om_rate,
        import_export_capacity=import_export_capacity,
        rps_constraint=rps_constraint,
        min_res_share=min_res_share,
        co2_constraint=co2_constraint,
        max_co2=max_co2,
        ceep_constraint=ceep_constraint,
        max_ceep=max_ceep,
        optimize_capacity=optimize_capacity,
        soc_min_percent=soc_min_percent,
        soc_max_percent=soc_max_percent,
        terminal_soc_percent=terminal_soc_percent,
        enable_flexible_load=enable_flexible_load,
        shiftable_load_ratio=shiftable_load_ratio,
        curtailable_load_ratio=curtailable_load_ratio,
        load_shifting_cost=load_shifting_cost,
        load_curtailment_cost=load_curtailment_cost
    )

    if planning_result is None:
        status_text.error("MODEL FAILED")
        st.error("V11 capacity planning optimization failed.")
        st.write("Reason:", planning_dispatch)
        st.warning("Try reducing Minimum RES share, increasing Import/export capacity, increasing gas capacity, or loosening flexible-load/SOC constraints.")
        st.stop()

    st.success(planning_result["planning_status"])

    for i in range(25, 45):
        progress_bar.progress(i)
        time.sleep(0.01)

    # 容量规划结果传递给滚动调度
    solar_installed = get_table_value(generator_df, "solar", "Installed Capacity [MW]", 0.0)
    wind_installed = get_table_value(generator_df, "wind", "Installed Capacity [MW]", 0.0)

    solar_invest = planning_result["solar_invest"]
    wind_invest = planning_result["wind_invest"]
    solar_capacity = solar_installed + solar_invest
    wind_capacity = wind_installed + wind_invest

    gas_capacity = planning_result["gas_capacity"]
    gas_cost = get_named_value(fuel_df, "Fuel", "Gas", "Cost", 60.0)
    gas_co2_intensity = get_table_value(generator_df, "PP gas", "CO₂ Intensity [tCO₂/MWh]", 0.398)

    storage_investments = planning_result["storage_investments"]
    for unit in selected_storage_units:
        inv = storage_investments.get(unit["unit_name"], {"energy": 0.0, "power": 0.0})
        unit["energy_invest"] = inv["energy"]
        unit["power_invest"] = inv["power"]
        unit["final_energy"] = unit["installed_energy"] + inv["energy"]
        unit["final_power"] = unit["existing_power"] + inv["power"]

    # 第二阶段
    status_text.info("MODEL RUNNING - Myopic phase with V11 48h source-load-storage rolling optimization")

    result_df, rolling_log_df, optimization_info = solve_rolling_dispatch_multi_storage(
        full_profiles=profiles.iloc[:required_hours].copy(),
        rolling_days=int(rolling_days),
        solar_capacity=solar_capacity,
        wind_capacity=wind_capacity,
        gas_capacity=gas_capacity,
        storage_units=selected_storage_units,
        import_export_capacity=import_export_capacity,
        gas_cost=gas_cost,
        rps_constraint=rps_constraint,
        min_res_share=min_res_share,
        co2_constraint=co2_constraint,
        max_co2=max_co2,
        gas_co2_intensity=gas_co2_intensity,
        ceep_constraint=ceep_constraint,
        max_ceep=max_ceep,
        soc_min_percent=soc_min_percent,
        soc_max_percent=soc_max_percent,
        terminal_soc_percent=terminal_soc_percent,
        enable_flexible_load=enable_flexible_load,
        shiftable_load_ratio=shiftable_load_ratio,
        curtailable_load_ratio=curtailable_load_ratio,
        load_shifting_cost=load_shifting_cost,
        load_curtailment_cost=load_curtailment_cost
    )

    for i in range(45, 101):
        progress_bar.progress(i)
        time.sleep(0.01)

    if result_df is None:
        status_text.error("MODEL FAILED")
        st.error("V11 source-load-storage 48h rolling linear optimization failed.")
        st.write("Reason:", optimization_info)
        st.warning("Try loosening SOC constraints, reducing Minimum RES share, increasing Import/export capacity, or increasing gas capacity.")
    else:
        status_text.success("MODEL SOLVED")
        st.success("Progress in myopic phase: 100%")
        st.success("V11 source-load-storage capacity planning and flexible-load rolling dispatch solved successfully.")

        st.markdown("## Input Summary")
        summary_df = pd.DataFrame({
            "Item": [
                "Scenario name",
                "RPS constraint",
                "CO₂ constraint",
                "CEEP constraint",
                "Optimize generation capacity",
                "Restrict investments",
                "Enable flexible load",
                "Shiftable load ratio [%]",
                "Curtailable load ratio [%]",
                "Load shifting cost [EUR/MWh]",
                "Load curtailment cost [EUR/MWh]",
                "Total electricity demand [MWh]",
                "Service life [years]",
                "Discount rate [%]",
                "Capital recovery factor",
                "Fixed O&M rate [% of CAPEX/year]",
                "Minimum SOC [%]",
                "Maximum SOC [%]",
                "Terminal SOC requirement [%]",
                "Import/export capacity [MW]",
                "Minimum RES share [%]",
                "Maximum CO₂ emissions [tCO₂]",
                "Maximum CEEP [%]",
                "Country code",
                "Rolling days",
                "Rolling window length [h]",
                "Saved horizon per window [h]",
                "Representative hours for capacity planning",
                "Profile source"
            ],
            "Value": [
                scenario_name,
                rps_constraint,
                co2_constraint,
                ceep_constraint,
                optimize_capacity,
                restrict_investments,
                enable_flexible_load,
                shiftable_load_ratio,
                curtailable_load_ratio,
                load_shifting_cost,
                load_curtailment_cost,
                total_demand,
                service_life,
                discount_rate,
                crf_value,
                fixed_om_rate,
                soc_min_percent,
                soc_max_percent,
                terminal_soc_percent,
                import_export_capacity,
                min_res_share,
                max_co2,
                max_ceep,
                country_code,
                int(rolling_days),
                48,
                24,
                int(planning_hours),
                profile_source_message
            ]
        })
        st.dataframe(summary_df, use_container_width=True)

        selected_storage_list = [unit["unit_name"] for unit in selected_storage_units]
        st.markdown("### Selected Storage Technologies Actually Used in Model")
        st.write(selected_storage_list)

        if uploaded_csv is not None:
            st.markdown("### Uploaded CSV Preview")
            uploaded_csv.seek(0)
            preview_df = pd.read_csv(uploaded_csv)
            st.dataframe(preview_df.head(), use_container_width=True)

        planning_result_rows = [
            ["Optimal solar investment [MW]", solar_invest],
            ["Optimal wind investment [MW]", wind_invest],
            ["Planning objective value / total annual cost [EUR/year]", planning_result["planning_objective"]],
            ["Annualized investment cost [EUR/year]", planning_result["annualized_investment_cost"]],
            ["Fixed O&M cost [EUR/year]", planning_result["fixed_om_cost"]],
            ["Estimated operating cost [EUR/year]", planning_result["estimated_operating_cost"]],
            ["Flexible load cost in planning [EUR/year]", planning_result["flexible_load_cost"]],
            ["Capital recovery factor", planning_result["crf"]],
            ["Planning horizon [h]", planning_result["planning_horizon_hours"]],
            ["Annual scale factor", planning_result["annual_scale"]],
            ["Gas capacity used in planning [MW]", planning_result["gas_capacity"]]
        ]
        for unit in selected_storage_units:
            planning_result_rows.append([f"Optimal {unit['unit_name']} energy investment [MWh]", unit["energy_invest"]])
            planning_result_rows.append([f"Optimal {unit['unit_name']} power investment [MW]", unit["power_invest"]])
            planning_result_rows.append([f"{unit['unit_name']} final P/E ratio [MW/MWh]", unit["final_power"] / unit["final_energy"] if unit["final_energy"] > 0 else 0])

        planning_result_df = pd.DataFrame(planning_result_rows, columns=["Item", "Value"])

        st.markdown("## Capacity Planning Optimization Results")
        st.dataframe(planning_result_df, use_container_width=True)

        cost_breakdown_df = pd.DataFrame({
            "Cost item": [
                "Annualized investment cost",
                "Fixed O&M cost",
                "Estimated operating cost",
                "Total annual cost"
            ],
            "Value [EUR/year]": [
                planning_result["annualized_investment_cost"],
                planning_result["fixed_om_cost"],
                planning_result["estimated_operating_cost"],
                planning_result["total_annual_cost"]
            ]
        })

        st.markdown("## Annualized Cost Breakdown")
        st.dataframe(cost_breakdown_df, use_container_width=True)

        generation_cost_detail_df = pd.DataFrame({
            "Technology": ["Solar", "Wind"],
            "Annualized CAPEX [EUR/year]": [
                planning_result["solar_annualized_capex"],
                planning_result["wind_annualized_capex"]
            ],
            "Fixed O&M [EUR/year]": [
                planning_result["solar_fixed_om"],
                planning_result["wind_fixed_om"]
            ]
        })

        storage_cost_detail_df = pd.DataFrame(planning_result["storage_cost_rows"])

        st.markdown("### Generation Cost Details")
        st.dataframe(generation_cost_detail_df, use_container_width=True)

        st.markdown("### Storage Cost Details")
        st.dataframe(storage_cost_detail_df, use_container_width=True)

        investment_rows = [
            ["Solar", solar_invest, solar_capacity, "MW"],
            ["Wind", wind_invest, wind_capacity, "MW"]
        ]
        for unit in selected_storage_units:
            investment_rows.append([f"{unit['unit_name']} energy", unit["energy_invest"], unit["final_energy"], "MWh"])
            investment_rows.append([f"{unit['unit_name']} power", unit["power_invest"], unit["final_power"], "MW"])

        investment_df = pd.DataFrame(investment_rows, columns=["Technology", "Additional capacity", "Final capacity", "Unit"])

        st.markdown("## Results")
        st.markdown("### Investment Results")
        st.dataframe(investment_df, use_container_width=True)

        st.markdown("### Rolling Optimization Log")
        st.dataframe(rolling_log_df, use_container_width=True)

        st.markdown("### Dispatch Results Preview")
        st.dataframe(result_df.head(24), use_container_width=True)

        total_demand_value = result_df["Demand"].sum()
        total_generation = result_df[["Solar", "Wind", "Gas", "Import", "Storage discharge"]].sum().sum()
        total_renewable = result_df[["Solar", "Wind"]].sum().sum()
        total_gas = result_df["Gas"].sum()
        total_import = result_df["Import"].sum()
        total_export = result_df["Export"].sum()
        total_excess = result_df["Excess"].sum()
        total_unmet = result_df["Unmet"].sum()
        total_storage_charge = result_df["Storage charge"].sum()
        total_storage_discharge = result_df["Storage discharge"].sum()
        total_shift_in = result_df["Shift in"].sum()
        total_shift_out = result_df["Shift out"].sum()
        total_curtailment = result_df["Curtailment"].sum()
        max_balance_error = float(np.abs(result_df["Balance error"]).max())
        flexible_load_cost_runtime = total_shift_in * 0.5 * load_shifting_cost + total_shift_out * 0.5 * load_shifting_cost + total_curtailment * load_curtailment_cost

        metric_df = pd.DataFrame({
            "Metric": [
                "Total renewable generation [MWh]",
                "Total gas generation [MWh]",
                "Total import [MWh]",
                "Total export [MWh]",
                "Total storage charge [MWh]",
                "Total storage discharge [MWh]",
                "Total shift-in load [MWh]",
                "Total shift-out load [MWh]",
                "Shift energy balance error [MWh]",
                "Total curtailed load [MWh]",
                "Curtailment ratio [%]",
                "Flexible load cost in rolling dispatch [EUR]",
                "Total excess electricity [MWh]",
                "Total unmet demand [MWh]",
                "Unmet demand ratio [%]",
                "Excess electricity ratio [%]",
                "Renewable share [%]",
                "Max absolute power balance error [MW]"
            ],
            "Value": [
                total_renewable,
                total_gas,
                total_import,
                total_export,
                total_storage_charge,
                total_storage_discharge,
                total_shift_in,
                total_shift_out,
                total_shift_in - total_shift_out,
                total_curtailment,
                total_curtailment / total_demand_value * 100 if total_demand_value > 0 else 0,
                flexible_load_cost_runtime,
                total_excess,
                total_unmet,
                total_unmet / total_demand_value * 100 if total_demand_value > 0 else 0,
                total_excess / total_demand_value * 100 if total_demand_value > 0 else 0,
                total_renewable / total_generation * 100 if total_generation > 0 else 0,
                max_balance_error
            ]
        })

        st.markdown("### Key Indicators")
        st.dataframe(metric_df, use_container_width=True)

        st.markdown("### Flexible Load Results")
        flexible_df = result_df[["Period", "Demand", "Shift in", "Shift out", "Curtailment", "Adjusted demand", "Served demand"]].copy()
        st.dataframe(flexible_df.head(48), use_container_width=True)

        figures = create_result_figures(
            result_df=result_df,
            investment_df=investment_df,
            storage_units=selected_storage_units,
            planning_dispatch=planning_dispatch,
            cost_breakdown_df=cost_breakdown_df
        )

        col_fig1, col_fig2 = st.columns(2)
        with col_fig1:
            st.image(figures["power_generation.png"], caption="Power generation")
            st.image(figures["generation_and_power_investment.png"], caption="Investments into generation and storage power capacities")
            st.image(figures["storage_energy_investment.png"], caption="Investments into storage energy capacities")
            st.image(figures["original_vs_adjusted_demand.png"], caption="Original demand vs adjusted demand")
            st.image(figures["flexible_load_response.png"], caption="Flexible load response")
            st.image(figures["excess_unmet.png"], caption="Excess electricity and unmet demand")
            if "annual_cost_breakdown.png" in figures:
                st.image(figures["annual_cost_breakdown.png"], caption="Annual cost breakdown")
            if "capacity_planning_dispatch_preview.png" in figures:
                st.image(figures["capacity_planning_dispatch_preview.png"], caption="Capacity planning dispatch preview")

        with col_fig2:
            st.image(figures["storage_input_output.png"], caption="Total input/output to storage")
            st.image(figures["storage_soc.png"], caption="Total storage SOC")
            st.image(figures["storage_soc_by_technology.png"], caption="Storage SOC by technology")
            st.image(figures["demand_net_supply_balance.png"], caption="Demand and net supply balance")
            st.image(figures["power_balance_error.png"], caption="Power balance error")

        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, "w") as zip_file:
            zip_file.writestr("input_profiles_used.csv", profiles.to_csv(index=False))
            zip_file.writestr("capacity_planning_results.csv", planning_result_df.to_csv(index=False))
            zip_file.writestr("annualized_cost_breakdown.csv", cost_breakdown_df.to_csv(index=False))
            zip_file.writestr("generation_cost_details.csv", generation_cost_detail_df.to_csv(index=False))
            zip_file.writestr("storage_cost_details.csv", storage_cost_detail_df.to_csv(index=False))
            zip_file.writestr("capacity_planning_dispatch.csv", planning_dispatch.to_csv(index=False) if planning_dispatch is not None else "")
            zip_file.writestr("dispatch_results.csv", result_df.to_csv(index=False))
            zip_file.writestr("investment_results.csv", investment_df.to_csv(index=False))
            zip_file.writestr("key_indicators.csv", metric_df.to_csv(index=False))
            zip_file.writestr("flexible_load_results.csv", flexible_df.to_csv(index=False))
            zip_file.writestr("rolling_log.csv", rolling_log_df.to_csv(index=False))
            for file_name, image_bytes in figures.items():
                zip_file.writestr(file_name, image_bytes)

        zip_buffer.seek(0)
        st.download_button(
            label="Download Results",
            data=zip_buffer,
            file_name=f"{scenario_name}_results.zip",
            mime="application/zip"
        )
