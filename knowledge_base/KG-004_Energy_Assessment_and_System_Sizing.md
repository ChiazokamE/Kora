# KoraGrid Energy
## Energy Assessment and System Sizing Guide

**Document ID:** KG-004  
**Version:** 1.0  
**Effective date:** 1 December 2026  
**Document owner:** Engineering  
**Classification:** Internal  
**Status:** Approved

## 1. General Principle

Solar systems must be sized based on actual electricity consumption and customer requirements, not solely on building size.

The assessment considers:

- Total connected load.
- Simultaneous operating load.
- Daily energy consumption.
- Peak demand.
- Required backup duration.
- Available installation space.
- Solar irradiation.
- Customer budget.

## 2. Basic Load Calculation

Daily energy consumption is calculated as:

`Daily Energy (kWh) = Appliance Power (W) × Operating Hours × Quantity / 1000`

### Example

A business operates:
- 5 air conditioners rated at 1,500W for 8 hours.
- 20 computers rated at 150W for 8 hours.
- 20 lighting units rated at 30W for 10 hours.

Estimated daily consumption:

- Air conditioners: 5 × 1,500 × 8 / 1,000 = 60kWh.
- Computers: 20 × 150 × 8 / 1,000 = 24kWh.
- Lighting: 20 × 30 × 10 / 1,000 = 6kWh.

**Total: 90kWh per day.**

This is a simplified estimate. Actual system design must account for starting currents, duty cycles, inverter efficiency and other operating conditions.

## 3. Battery Sizing

For preliminary estimates:

`Required nominal battery capacity = Required usable energy / Usable depth of discharge`

### Example

A customer needs 20kWh of usable stored energy.

Assuming an 80% usable depth of discharge:

`Required nominal battery capacity = 20 / 0.8 = 25kWh`

This estimate does not account for conversion losses, temperature effects or manufacturer restrictions.

## 4. Solar Panel Sizing

Preliminary panel sizing:

`PV Capacity = Daily Energy Requirement / (Peak Sun Hours × System Derating Factor)`

For a business requiring 90kWh daily, assuming 4.5 peak sun hours and a derating factor of 0.75:

`PV Capacity = 90 / (4.5 × 0.75)`

`PV Capacity = 26.67kWp`

A preliminary design would therefore require approximately 27kWp of solar capacity.

This is not a final engineering design.

## 5. Important Limitations

The company does not guarantee complete elimination of grid or generator usage.

System performance depends on:
- Customer energy consumption.
- Weather conditions.
- Solar panel orientation.
- Battery capacity.
- Equipment efficiency.
- Maintenance.
- Seasonal variations.

Customers with heavy nighttime consumption may require larger battery systems.

## 6. Required Assessment Inputs

Before proposing a final system, collect:
- Recent electricity bills or meter data.
- Generator fuel consumption and operating hours.
- Appliance inventory and rated power.
- Typical operating schedules.
- Critical loads and acceptable interruption time.
- Site location and available installation area.
- Desired backup duration.
- Budget and financing preference.

If key inputs are missing, the assistant should explain what is missing rather than presenting a preliminary estimate as a final design.
