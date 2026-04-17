import pandas as pd
import numpy as np
import os, json
import warnings
warnings.filterwarnings("ignore")

PROC_DIR = "data/processed"
LOG_DIR  = "data/predictions"
CITIES   = ["Delhi", "Hyderabad", "Nagpur"]
os.makedirs(LOG_DIR, exist_ok=True)

RISK_LABELS = {0: "Low", 1: "Moderate", 2: "High", 3: "Severe"}
RISK_COLORS = {0: "#2ECC71", 1: "#F1C40F", 2: "#E67E22", 3: "#E74C3C"}


# ════════════════════════════════════════════════════════════════════════
# SECTION A: INDIVIDUAL INTENSITY CALCULATORS
# ════════════════════════════════════════════════════════════════════════

def intensity_temperature_only(temp_max: float) -> float:
    """
    I1 — Temperature-only intensity (0–100).

    Uses IMD heatwave threshold bands with linear interpolation
    within each band for smooth progression.

    Bands:
      < 30°C  → 0   (no heat stress)
      30–35°C → 0–15   (warm, minor stress)
      35–38°C → 15–35  (hot)
      38–40°C → 35–55  (very hot, approaching heat wave)
      40–45°C → 55–80  (IMD heat wave)
      45–50°C → 80–100 (IMD severe heat wave)
      > 50°C  → 100
    """
    bands = [
        (30.0, 35.0,  0.0, 15.0),
        (35.0, 38.0, 15.0, 35.0),
        (38.0, 40.0, 35.0, 55.0),
        (40.0, 45.0, 55.0, 80.0),
        (45.0, 50.0, 80.0, 100.0),
    ]
    if temp_max < 30.0:
        return 0.0
    if temp_max >= 50.0:
        return 100.0
    for t_lo, t_hi, i_lo, i_hi in bands:
        if t_lo <= temp_max < t_hi:
            ratio = (temp_max - t_lo) / (t_hi - t_lo)
            return round(i_lo + ratio * (i_hi - i_lo), 2)
    return 0.0


def humidity_amplifier(temp_max: float, humidity: float) -> float:
    """
    Humidity amplification (Δ_humidity, 0–30 pts).

    Mechanism: High humidity reduces evaporative cooling efficiency.
    The amplifier is based on the Heat Index excess over air temperature.

    heat_index_excess = heat_index(T, RH) − T
    This excess (in °C) is scaled to a 0–30 point amplification.

    Amplification logic:
      - Below 40% RH: no amplification (dry heat, body can sweat freely)
      - 40–60% RH: partial amplification
      - 60–80% RH: strong amplification
      - > 80% RH: maximum amplification (sweating almost useless)

    Also gated by temperature: humidity amplification only matters
    when it's already hot (Tmax ≥ 30°C). Cool humid days are not dangerous.
    """
    if temp_max < 30.0:
        return 0.0

    # Heat index excess
    TF = temp_max * 9/5 + 32
    RH = humidity
    HI = (-42.379 + 2.04901523*TF + 10.14333127*RH
          - 0.22475541*TF*RH - 0.00683783*TF**2
          - 0.05481717*RH**2 + 0.00122874*TF**2*RH
          + 0.00085282*TF*RH**2 - 0.00000199*TF**2*RH**2)
    hi_celsius = (HI - 32) * 5/9
    excess = max(0.0, hi_celsius - temp_max)

    # Scale excess to 0–30 pts
    # Maximum realistic excess is ~20°C (38°C at 90% → HI ~58°C)
    amp = min(30.0, (excess / 20.0) * 30.0)

    # Gate: amplification only meaningful when hot
    heat_gate = min(1.0, max(0.0, (temp_max - 30.0) / 15.0))
    return round(amp * heat_gate, 2)


def aqi_amplifier(temp_max: float, aqi: float) -> float:
    """
    AQI amplification (Δ_aqi, 0–25 pts).

    Mechanism: PM2.5 and PM10 cause airway inflammation, reducing
    respiratory capacity. This lowers the body's ability to dissipate
    heat through rapid breathing and increases cardiovascular strain.

    The amplifier is:
      1. AQI band score (0–20 pts based on CPCB category)
      2. Heat multiplier (amplification only matters when it's hot)

    AQI band scores (India CPCB):
      0–50   (Good)           → 0 pts
      51–100 (Satisfactory)   → 2 pts
      101–200 (Moderate)      → 6 pts
      201–300 (Poor)          → 12 pts
      301–400 (Very Poor)     → 18 pts
      400+   (Severe)         → 22 pts (capped at 25 with heat multiplier)

    Heat multiplier: amplification scales with temperature.
    At 30°C: 0.4×,  at 38°C: 0.8×,  at 43°C+: 1.0×
    """
    if aqi <= 0:
        return 0.0

    # AQI band base score
    if   aqi <= 50:   base = 0.0
    elif aqi <= 100:  base = 2.0
    elif aqi <= 200:  base = 6.0
    elif aqi <= 300:  base = 12.0
    elif aqi <= 400:  base = 18.0
    else:             base = 22.0

    # Heat multiplier
    heat_mult = min(1.0, max(0.0, (temp_max - 30.0) / 13.0))

    # Final AQI amplifier (max 25 pts)
    amp = min(25.0, base * (0.4 + 0.6 * heat_mult))
    return round(amp, 2)


def synergy_bonus(temp_max: float, humidity: float, aqi: float) -> float:
    """
    Synergy bonus when all three stressors are simultaneously high (0–10 pts).

    Rationale: When humidity stops sweating AND AQI causes inflammation
    AND heat is extreme, the body has NO effective cooling mechanism.
    This non-linear interaction is worse than the sum of parts.

    Bonus activates when:
      Tmax ≥ 38°C  AND  Humidity ≥ 60%  AND  AQI ≥ 150

    Scales linearly with how far each exceeds its trigger threshold.
    Maximum: 10 pts (when Tmax ≥ 44°C, Humidity ≥ 80%, AQI ≥ 300)
    """
    if temp_max < 38.0 or humidity < 60.0 or aqi < 150.0:
        return 0.0

    t_factor = min(1.0, (temp_max - 38.0) / 6.0)     # 0 at 38°C, 1 at 44°C
    h_factor = min(1.0, (humidity - 60.0) / 20.0)    # 0 at 60%, 1 at 80%
    a_factor = min(1.0, (aqi - 150.0) / 150.0)       # 0 at 150, 1 at 300

    bonus = 10.0 * t_factor * h_factor * a_factor
    return round(bonus, 2)


# ════════════════════════════════════════════════════════════════════════
# SECTION B: COMPOUND INTENSITY ENGINE
# ════════════════════════════════════════════════════════════════════════

def compute_compound_intensity(temp_max: float,
                                humidity: float,
                                aqi: float) -> dict:
    """
    Master function. Given three environmental values, returns
    all four intensity scores plus deltas and tier classifications.
    """
    # Core components
    I1_score   = intensity_temperature_only(temp_max)
    delta_hum  = humidity_amplifier(temp_max, humidity)
    delta_aqi  = aqi_amplifier(temp_max, aqi)
    delta_syn  = synergy_bonus(temp_max, humidity, aqi)

    # Four compound intensities (capped at 100)
    I1 = round(min(100.0, I1_score), 2)
    I2 = round(min(100.0, I1_score + delta_hum), 2)
    I3 = round(min(100.0, I1_score + delta_aqi), 2)
    I4 = round(min(100.0, I1_score + delta_hum + delta_aqi + delta_syn), 2)

    def to_tier(score):
        if score < 25: return 0
        if score < 50: return 1
        if score < 75: return 2
        return 3

    tier1, tier2, tier3, tier4 = to_tier(I1), to_tier(I2), to_tier(I3), to_tier(I4)

    # Compound upgrade flags
    compound_upgrade_hum  = tier2 > tier1
    compound_upgrade_aqi  = tier3 > tier1
    compound_upgrade_full = tier4 > tier1
    tiers_gained          = tier4 - tier1  # 0, 1, or 2 levels above baseline

    # Dominant stressor
    deltas = {"Humidity": delta_hum, "AQI": delta_aqi, "Synergy": delta_syn}
    dominant = max(deltas, key=deltas.get) if any(v > 0 for v in deltas.values()) else "None"

    # Generate advisory statement
    advisory = _generate_advisory(
        temp_max, I1, I4, tier1, tier4,
        delta_hum, delta_aqi, delta_syn,
        compound_upgrade_full)

    return {
        # Raw inputs
        "temp_max"              : round(temp_max, 1),
        "humidity"              : round(humidity, 1),
        "aqi"                   : round(aqi, 0),

        # Four intensity scores
        "I1_temp_only"          : I1,
        "I2_temp_humidity"      : I2,
        "I3_temp_aqi"           : I3,
        "I4_full_compound"      : I4,

        # Risk tiers for each
        "tier_I1"               : tier1,
        "tier_I2"               : tier2,
        "tier_I3"               : tier3,
        "tier_I4"               : tier4,

        "label_I1"              : RISK_LABELS[tier1],
        "label_I2"              : RISK_LABELS[tier2],
        "label_I3"              : RISK_LABELS[tier3],
        "label_I4"              : RISK_LABELS[tier4],

        # Amplification deltas
        "delta_humidity"        : round(delta_hum, 2),
        "delta_aqi"             : round(delta_aqi, 2),
        "delta_synergy"         : round(delta_syn, 2),
        "delta_total"           : round(I4 - I1, 2),

        # Compound upgrade flags
        "upgrade_by_humidity"   : compound_upgrade_hum,
        "upgrade_by_aqi"        : compound_upgrade_aqi,
        "upgrade_by_compound"   : compound_upgrade_full,
        "tiers_gained"          : tiers_gained,
        "dominant_stressor"     : dominant,

        # Advisory
        "advisory"              : advisory,
    }


def _generate_advisory(temp_max, I1, I4, tier1, tier4,
                        d_hum, d_aqi, d_syn, upgraded) -> str:
    """Natural-language advisory based on compound analysis."""
    base = f"Temperature alone: {RISK_LABELS[tier1]} (score {I1:.0f})."

    if I4 == I1:
        return base + " No compound amplification active today."

    parts = []
    if d_hum >= 3:
        parts.append(
            f"humidity adding {d_hum:.1f} pts "
            f"(sweating {_eff(d_hum)} effective)")
    if d_aqi >= 3:
        parts.append(
            f"AQI adding {d_aqi:.1f} pts "
            f"(respiratory stress {_eff(d_aqi)} severe)")
    if d_syn > 0:
        parts.append(
            f"synergy bonus {d_syn:.1f} pts "
            f"(no cooling mechanism remains)")

    compound_str = " + ".join(parts) if parts else "minor amplification"
    result = f"{base} Compound effect: {compound_str}."

    if upgraded:
        result += (f" ⚠ COMPOUND UPGRADE: Temperature alone is {RISK_LABELS[tier1]}, "
                   f"but compound conditions elevate this to "
                   f"{RISK_LABELS[tier4]} (score {I4:.0f}).")
    else:
        result += (f" Full compound score: {I4:.0f} "
                   f"(+{I4-I1:.1f} above temperature baseline).")
    return result


def _eff(delta):
    if delta < 5:  return "slightly less"
    if delta < 12: return "significantly less"
    return "barely"


# ════════════════════════════════════════════════════════════════════════
# SECTION C: APPLY TO FULL HISTORICAL DATASET
# ════════════════════════════════════════════════════════════════════════

def compute_compound_for_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies compound intensity to every row of the labelled dataset.
    Adds columns: I1, I2, I3, I4, delta_humidity, delta_aqi,
                  delta_synergy, delta_total, upgrade_by_compound,
                  tiers_gained, dominant_stressor.
    """
    results = df.apply(
        lambda r: compute_compound_intensity(
            r.get("temp_max", 0),
            r.get("humidity", 0),
            r.get("aqi", 0)
        ),
        axis=1
    )
    result_df = pd.DataFrame(results.tolist())

    # Add columns to original df
    add_cols = ["I1_temp_only","I2_temp_humidity","I3_temp_aqi",
                "I4_full_compound",
                "delta_humidity","delta_aqi","delta_synergy","delta_total",
                "tier_I1","tier_I2","tier_I3","tier_I4",
                "label_I1","label_I2","label_I3","label_I4",
                "upgrade_by_humidity","upgrade_by_aqi",
                "upgrade_by_compound","tiers_gained","dominant_stressor"]

    for col in add_cols:
        df[col] = result_df[col].values

    return df


# ════════════════════════════════════════════════════════════════════════
# SECTION D: SUMMARY STATISTICS PER CITY
# ════════════════════════════════════════════════════════════════════════

def compound_summary(df: pd.DataFrame, city: str) -> dict:
    """
    Produces summary statistics about compound amplification for a city.
    """
    sub = df[df["city"] == city].copy()
    if sub.empty:
        return {}

    total = len(sub)
    upgraded = sub["upgrade_by_compound"].sum()

    return {
        "city"                  : city,
        "total_days"            : total,
        # Days where compound upgrades the tier
        "days_compound_upgrade" : int(upgraded),
        "pct_compound_upgrade"  : round(upgraded / total * 100, 1),
        # Days upgraded by each stressor
        "days_upgrade_humidity" : int(sub["upgrade_by_humidity"].sum()),
        "days_upgrade_aqi"      : int(sub["upgrade_by_aqi"].sum()),
        # Average amplification on hot days (Tmax ≥ 38°C)
        "hot_days"              : int((sub["temp_max"] >= 38).sum()),
        "avg_delta_humidity_hot": round(
            sub.loc[sub["temp_max"] >= 38, "delta_humidity"].mean(), 2),
        "avg_delta_aqi_hot"     : round(
            sub.loc[sub["temp_max"] >= 38, "delta_aqi"].mean(), 2),
        "avg_delta_total_hot"   : round(
            sub.loc[sub["temp_max"] >= 38, "delta_total"].mean(), 2),
        # Dominant stressor breakdown
        "dominant_humidity_pct" : round(
            (sub["dominant_stressor"] == "Humidity").sum() / total * 100, 1),
        "dominant_aqi_pct"      : round(
            (sub["dominant_stressor"] == "AQI").sum() / total * 100, 1),
        # Worst compound events
        "max_I4"                : round(sub["I4_full_compound"].max(), 1),
        "max_delta_total"       : round(sub["delta_total"].max(), 1),
        "avg_I1"                : round(sub["I1_temp_only"].mean(), 1),
        "avg_I4"                : round(sub["I4_full_compound"].mean(), 1),
    }


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  STEP 11 — COMPOUND RISK INTENSITY ANALYSIS")
    print("="*60)

    # ── 1. Demo: single day calculation ───────────────────────────────
    print("\n  DEMO — Four intensity scores for a single observation:")
    print(f"  {'─'*58}")
    examples = [
        ("Normal hot day",        40.0, 35.0, 100),
        ("Hot + humid",           40.0, 72.0, 100),
        ("Hot + polluted",        40.0, 35.0, 280),
        ("Full compound (worst)", 42.0, 68.0, 260),
    ]
    for label, T, H, A in examples:
        r = compute_compound_intensity(T, H, A)
        upgrade = " ⬆ COMPOUND UPGRADE" if r["upgrade_by_compound"] else ""
        print(f"\n  [{label}]  Tmax={T}°C  Humidity={H}%  AQI={A}")
        print(f"    I1 (temp only)        : {r['I1_temp_only']:5.1f}  → {r['label_I1']}")
        print(f"    I2 (+ humidity)       : {r['I2_temp_humidity']:5.1f}  → {r['label_I2']}"
              f"  Δhum={r['delta_humidity']:+.1f}")
        print(f"    I3 (+ AQI)            : {r['I3_temp_aqi']:5.1f}  → {r['label_I3']}"
              f"  Δaqi={r['delta_aqi']:+.1f}")
        print(f"    I4 (full compound)    : {r['I4_full_compound']:5.1f}  → {r['label_I4']}"
              f"  Δtot={r['delta_total']:+.1f}{upgrade}")
        print(f"    Advisory: {r['advisory'][:90]}...")

    # ── 2. Apply to full dataset ───────────────────────────────────────
    print(f"\n  {'─'*58}")
    print("  Applying to full historical dataset...")
    path = os.path.join(PROC_DIR, "labelled_all.csv")
    if not os.path.exists(path):
        print("  [!] labelled_all.csv not found. Run steps 1–2 first.")
        exit(1)

    df = pd.read_csv(path, parse_dates=["date"])
    df = compute_compound_for_dataset(df)

    # Save enriched dataset
    out_path = os.path.join(PROC_DIR, "compound_intensity_all.csv")
    df.to_csv(out_path, index=False)
    print(f"  [✓] Saved → {out_path}  ({df.shape[0]:,} rows)")

    # Per-city CSV
    for city in CITIES:
        city_df = df[df["city"] == city]
        if city_df.empty: continue
        cp = os.path.join(PROC_DIR, f"compound_intensity_{city}.csv")
        city_df.to_csv(cp, index=False)

    # ── 3. Summary stats ───────────────────────────────────────────────
    print(f"\n  {'─'*58}")
    print("  COMPOUND AMPLIFICATION SUMMARY BY CITY")
    print(f"  {'─'*58}")
    for city in CITIES:
        s = compound_summary(df, city)
        if not s: continue
        print(f"\n  {city}:")
        print(f"    Days where compound upgrades risk tier : "
              f"{s['days_compound_upgrade']} ({s['pct_compound_upgrade']}%)")
        print(f"    Avg amplification on hot days (Tmax≥38°C):")
        print(f"      Humidity: +{s['avg_delta_humidity_hot']:.1f} pts  "
              f"AQI: +{s['avg_delta_aqi_hot']:.1f} pts  "
              f"Total: +{s['avg_delta_total_hot']:.1f} pts")
        print(f"    Avg I1 (temp only): {s['avg_I1']:.1f}  →  "
              f"Avg I4 (full compound): {s['avg_I4']:.1f}")
        print(f"    Max single-day compound amplification: "
              f"+{s['max_delta_total']:.1f} pts")
        print(f"    Dominant stressor: "
              f"Humidity {s['dominant_humidity_pct']}%  "
              f"AQI {s['dominant_aqi_pct']}%")

    print("\n[Done] Step 11 complete. Run dashboard to view compound risk page.\n")