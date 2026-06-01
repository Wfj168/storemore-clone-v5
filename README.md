# StoreMore Clone V5

## 1. Platform Introduction

This platform is a web-based energy system modelling and optimization tool inspired by StoreMore and H2RES.

The platform supports scenario configuration, generator parameter input, storage technology parameter input, renewable energy constraints, CO₂ constraints, CEEP constraints, 48-hour rolling optimization, CSV data upload, result visualization, and result download.

## 2. Main Functions

* Scenario name input
* RPS constraint
* CO₂ constraint
* CEEP constraint
* Generation capacity optimization
* Investment restriction option
* Storage technology selection
* Generator parameter editing
* Storage technology parameter editing
* Fuel cost editing
* CSV input data upload
* Input CSV template download
* 48-hour rolling optimization
* Power generation visualization
* Storage input/output visualization
* Storage SOC visualization
* Investment result visualization
* Result ZIP download

## 3. Optimization Logic

The model includes two stages.

### Stage 1: Perfect Foresight Capacity Planning

The first stage provides simplified investment decisions for solar capacity, wind capacity, and Li-ion storage capacity.

### Stage 2: Myopic Rolling Dispatch

The second stage performs 48-hour rolling optimization.

For each rolling window:

* The first 24 hours are treated as real data.
* The second 24 hours are treated as forecast data.
* Only the first 24-hour dispatch result is saved.
* The storage SOC is passed to the next rolling window.

## 4. Decision Variables

The linear dispatch model includes:

* Solar generation
* Wind generation
* Gas generation
* Electricity import
* Electricity export
* Storage charging power
* Storage discharging power
* Storage SOC
* Excess electricity
* Unmet demand

## 5. Constraints

The model considers:

* Electricity balance
* Solar generation upper limit
* Wind generation upper limit
* Gas generation capacity limit
* Import/export capacity limit
* Storage charging/discharging power limit
* Storage SOC dynamic equation
* RPS constraint
* CO₂ emission constraint
* CEEP constraint

## 6. Input CSV Format

The platform supports two CSV formats.

### Full Profile CSV

Required columns:

```csv
period,demand,solar_cf,wind_cf,import_price,export_price
1,100,0,0.35,90,70
2,105,0,0.38,92,70
3,110,0,0.40,95,70
```

### StoreMore-style Price CSV

Example:

```csv
period,HR
1,1.02
2,0.98
3,1.05
```

In this format, the second column name should match the selected country code in the platform, such as HR, DE, FR, AT, BE, BG, CZ, DK, ES, or SE.

## 7. How to Run

First activate the virtual environment:

```bash
.venv\Scripts\activate.bat
```

Then run:

```bash
streamlit run app.py
```

Alternatively, double-click:

```text
run_app.bat
```

## 8. Output Files

After running the model, the platform can download a ZIP file containing:

* input_profiles_used.csv
* dispatch_results.csv
* investment_results.csv
* key_indicators.csv
* rolling_log.csv
* power_generation.png
* generation_investment.png
* storage_investment.png
* storage_input_output.png
* storage_soc.png
* demand_supply_balance.png
* excess_unmet.png

## 9. Current Version

Current version: StoreMore Clone V5

This version has completed the basic reproduction of a web-based energy system optimization platform, including interface construction, parameter input, CSV data upload, rolling optimization, result visualization, and result download.

Future versions can further improve the investment optimization model, expand to 8760-hour annual simulation, add hydrogen technologies, heat pumps, boilers, and more storage technologies.
