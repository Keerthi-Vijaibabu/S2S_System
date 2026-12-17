import json
from collections import Counter

with open("translated_units.json", encoding="utf-8") as f:
    data = json.load(f)

units = data["english_units"]

print("Total units:", len(units))
print("Unique units:", len(set(units)))
print("Most common units:", Counter(units).most_common(15))
print("First 50:", units[:50])
print("Last 50:", units[-50:])

repeats = sum(
    units[i] == units[i - 1]
    for i in range(1, len(units))
)

print("Consecutive repeats:", repeats)
print("Repeat percentage:", round(100 * repeats / max(1, len(units)-1), 2))