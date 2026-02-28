"""
============================================================
  PRODIGY INFOTECH - DATA SCIENCE INTERNSHIP | TASK 05
  Traffic Accident Data Analysis
  Patterns: Road Conditions, Weather, Time of Day
  Tools: Python, Pandas, NumPy, Matplotlib, Seaborn
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. CREATE US ACCIDENTS-LIKE DATASET
# ─────────────────────────────────────────────
# If you have the real CSV from Kaggle, replace with:
#   df = pd.read_csv("US_Accidents.csv")

np.random.seed(42)
n = 2000

# Time features
p_h = np.array([0.02,0.01,0.01,0.01,0.02,0.04,0.07,0.08,
             0.06,0.05,0.05,0.05,0.06,0.05,0.05,0.05,
             0.05,0.06,0.05,0.04,0.04,0.03,0.02,0.02])
p_h = p_h/p_h.sum()
hours = np.random.choice(range(24), n, p=p_h)
months  = np.random.choice(range(1,13), n,
          p=[0.10,0.08,0.08,0.07,0.07,0.07,
             0.07,0.07,0.08,0.09,0.10,0.12])
days    = np.random.choice(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],
          n, p=[0.16,0.15,0.15,0.15,0.17,0.12,0.10])

# Conditions
weather = np.random.choice(
    ["Clear","Rain","Snow","Fog","Cloudy","Thunderstorm"],
    n, p=[0.45,0.22,0.10,0.08,0.12,0.03])
road    = np.random.choice(
    ["Dry","Wet","Icy","Snow","Muddy"],
    n, p=[0.50,0.28,0.10,0.08,0.04])
severity= np.random.choice([1,2,3,4], n, p=[0.10,0.45,0.35,0.10])

# States (top accident-prone)
states  = np.random.choice(
    ["CA","TX","FL","NY","PA","OH","NC","GA","VA","IL"],
    n, p=[0.18,0.15,0.13,0.10,0.08,0.07,0.07,0.07,0.08,0.07])

# Visibility & Temperature
visibility = np.where(weather=="Fog",
             np.random.uniform(0,2,n),
             np.where(weather=="Snow",
             np.random.uniform(1,5,n),
             np.random.uniform(5,10,n)))
temperature= np.where(weather=="Snow",
             np.random.normal(28,5,n),
             np.where(weather=="Clear",
             np.random.normal(65,15,n),
             np.random.normal(50,15,n))).clip(0,100)

# Accident hotspot coords (US bounds)
lat = np.random.uniform(25, 48, n)
lng = np.random.uniform(-124, -67, n)

df = pd.DataFrame({
    "Hour":        hours,
    "Month":       months,
    "Day":         days,
    "Weather":     weather,
    "Road":        road,
    "Severity":    severity,
    "State":       states,
    "Visibility":  visibility.round(1),
    "Temperature": temperature.round(1),
    "Lat":         lat.round(4),
    "Lng":         lng.round(4),
})

# Add time of day
def time_of_day(h):
    if 5 <= h < 12:  return "Morning"
    elif 12 <= h < 17: return "Afternoon"
    elif 17 <= h < 21: return "Evening"
    else: return "Night"

df["TimeOfDay"] = df["Hour"].apply(time_of_day)

print("=" * 55)
print("  PRODIGY INFOTECH | TASK 05 — Traffic Accident Analysis")
print("=" * 55)
print(f"\n📋 Dataset Shape  : {df.shape}")
print(f"   Avg Severity   : {df['Severity'].mean():.2f} / 4")
print(f"   Most Dangerous : {df['Weather'].value_counts().index[0]} weather")
print(f"   Peak Hour      : {df['Hour'].value_counts().index[0]}:00")


# ─────────────────────────────────────────────
# 2. STYLING
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#3a3a5c",
    "axes.labelcolor":  "white",
    "xtick.color":      "white",
    "ytick.color":      "white",
    "text.color":       "white",
    "grid.color":       "#2a2a4a",
    "grid.linestyle":   "--",
    "grid.alpha":       0.4,
})

SEVERITY_COLORS = ["#66bb6a","#ffd54f","#ff7043","#ef5350"]
WEATHER_COLORS  = ["#4fc3f7","#7986cb","#b0bec5","#90a4ae","#80cbc4","#ce93d8"]


# ─────────────────────────────────────────────
# 3. VISUALIZATIONS  (3×2 grid)
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor("#0f0f1a")
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])   # Accidents by hour
ax2 = fig.add_subplot(gs[0, 1])   # Accidents by weather
ax3 = fig.add_subplot(gs[1, 0])   # Severity distribution
ax4 = fig.add_subplot(gs[1, 1])   # Accidents by road condition
ax5 = fig.add_subplot(gs[2, 0])   # Accidents by month
ax6 = fig.add_subplot(gs[2, 1])   # Accidents by state (top 10)


# ── Plot 1: Accidents by Hour of Day ─────────
hourly = df.groupby("Hour").size()
colors_h = ["#ef5350" if (7<=h<=9 or 16<=h<=18) else "#4fc3f7"
            for h in hourly.index]
ax1.bar(hourly.index, hourly.values, color=colors_h,
        edgecolor="#0f0f1a", linewidth=0.5, width=0.8)
ax1.axvspan(7, 9,  alpha=0.15, color="#ef5350", label="Morning Rush")
ax1.axvspan(16, 18, alpha=0.15, color="#ff7043", label="Evening Rush")
ax1.set_title("Accidents by Hour of Day", fontsize=13, fontweight="bold", pad=10)
ax1.set_xlabel("Hour (24h)")
ax1.set_ylabel("Number of Accidents")
ax1.set_xticks(range(0, 24, 2))
ax1.legend(facecolor="#1a1a2e", edgecolor="#3a3a5c", labelcolor="white", fontsize=9)
ax1.grid(axis="y")


# ── Plot 2: Accidents by Weather ─────────────
weather_cnt = df["Weather"].value_counts()
bars = ax2.bar(weather_cnt.index, weather_cnt.values,
               color=WEATHER_COLORS, edgecolor="#0f0f1a",
               linewidth=1, width=0.6)
for bar, val in zip(bars, weather_cnt.values):
    ax2.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 3,
             str(val), ha="center", fontsize=9,
             fontweight="bold", color="white")
ax2.set_title("Accidents by Weather Condition", fontsize=13, fontweight="bold", pad=10)
ax2.set_xlabel("Weather")
ax2.set_ylabel("Count")
ax2.tick_params(axis="x", rotation=15)
ax2.grid(axis="y")


# ── Plot 3: Severity Distribution ────────────
sev_cnt = df["Severity"].value_counts().sort_index()
wedges, texts, autotexts = ax3.pie(
    sev_cnt.values,
    labels=[f"Severity {s}" for s in sev_cnt.index],
    autopct="%1.1f%%",
    colors=SEVERITY_COLORS,
    startangle=140,
    wedgeprops={"edgecolor": "#0f0f1a", "linewidth": 2},
    pctdistance=0.75,
)
for t in texts:   t.set_color("white"); t.set_fontsize(10)
for at in autotexts: at.set_color("white"); at.set_fontsize(9)
ax3.set_title("Accident Severity Distribution\n(1=Minor → 4=Fatal)",
              fontsize=13, fontweight="bold", pad=10)


# ── Plot 4: Avg Severity by Road Condition ────
road_sev = df.groupby("Road")["Severity"].mean().sort_values(ascending=False)
colors_r = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(road_sev)))
bars = ax4.barh(road_sev.index, road_sev.values,
                color=colors_r, edgecolor="#0f0f1a", linewidth=0.8)
for bar, val in zip(bars, road_sev.values):
    ax4.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
             f"{val:.2f}", va="center", fontsize=10,
             fontweight="bold", color="white")
ax4.set_title("Avg Accident Severity by Road Condition",
              fontsize=13, fontweight="bold", pad=10)
ax4.set_xlabel("Average Severity Score")
ax4.set_xlim(0, road_sev.max() * 1.2)
ax4.grid(axis="x")


# ── Plot 5: Accidents by Month ────────────────
month_names = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
monthly = df.groupby("Month").size()
colors_m = plt.cm.coolwarm(np.linspace(0.1, 0.9, 12))
ax5.bar([month_names[m-1] for m in monthly.index],
        monthly.values, color=colors_m,
        edgecolor="#0f0f1a", linewidth=0.5, width=0.7)
ax5.set_title("Accidents by Month", fontsize=13, fontweight="bold", pad=10)
ax5.set_xlabel("Month")
ax5.set_ylabel("Number of Accidents")
ax5.tick_params(axis="x", rotation=30)
ax5.grid(axis="y")


# ── Plot 6: Top 10 States by Accidents ────────
state_cnt = df["State"].value_counts().head(10)
colors_s  = plt.cm.plasma(np.linspace(0.2, 0.85, len(state_cnt)))
bars = ax6.bar(state_cnt.index, state_cnt.values,
               color=colors_s, edgecolor="#0f0f1a",
               linewidth=0.8, width=0.6)
for bar, val in zip(bars, state_cnt.values):
    ax6.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 1,
             str(val), ha="center", fontsize=9,
             fontweight="bold", color="white")
ax6.set_title("Top 10 States by Accident Count",
              fontsize=13, fontweight="bold", pad=10)
ax6.set_xlabel("State")
ax6.set_ylabel("Number of Accidents")
ax6.grid(axis="y")


# ── Super title ───────────────────────────────
fig.suptitle(
    "PRODIGY INFOTECH  |  Task-05  —  Traffic Accident Analysis: Patterns & Hotspots",
    fontsize=15, fontweight="bold", color="white", y=0.98
)

plt.savefig("prodigy_task05_output.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
print("\n✅ Plot saved as prodigy_task05_output.png")
plt.show()
