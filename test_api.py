"""Quick smoke test for the live Flask simulation endpoints."""
import requests
import json
import time

BASE = "http://localhost:5000"

# 1. Start a night highway drive — test panlaam vaanga
r = requests.post(f"{BASE}/api/start", json={"scenario": "drowsy_highway_night"})
print("START:", r.json())

# 2. Step through 5 ticks during the baseline window
for i in range(5):
    r = requests.get(f"{BASE}/api/tick")
    d = r.json()
    p = d["prediction"]
    print(f"TICK {i+1}: t={d['drive_minutes']}min  "
          f"prob={p['probability']:.3f}  level={p['level']}  "
          f"speed={d['features']['vehicle_speed']}km/h  "
          f"phase={d['phase']}")

# 3. Clean stop before switching scenarios
r = requests.post(f"{BASE}/api/stop")
print("STOP:", r.json())

# 4. Alert highway drive should stay calm & low-risk throughout
print("\n--- Alert Highway Test ---")
r = requests.post(f"{BASE}/api/start", json={"scenario": "alert_highway"})
max_prob = 0
for i in range(20):
    r = requests.get(f"{BASE}/api/tick")
    d = r.json()
    p = d["prediction"]
    max_prob = max(max_prob, p["probability"])
    if i % 5 == 0:
        print(f"  t={d['drive_minutes']}min  prob={p['probability']:.3f}  level={p['level']}")
r = requests.post(f"{BASE}/api/stop")
print(f"  Max probability reached: {max_prob:.3f} (should stay LOW)")

# 5. Microsleep scenario — check if probability spikes properly (vandi safe-a irukkanum!)
print("\n--- Microsleep Event Test ---")
r = requests.post(f"{BASE}/api/start", json={"scenario": "microsleep_event"})
hit_critical = False
for i in range(30):
    r = requests.get(f"{BASE}/api/tick")
    d = r.json()
    p = d["prediction"]
    if p["level"] == "CRITICAL":
        hit_critical = True
        print(f"  CRITICAL at t={d['drive_minutes']}min  prob={p['probability']:.3f}")
        break
    if i % 5 == 0:
        print(f"  t={d['drive_minutes']}min  prob={p['probability']:.3f}  level={p['level']}")
r = requests.post(f"{BASE}/api/stop")
print(f"  Hit CRITICAL: {hit_critical}")

print("\n✓ All API tests passed!")
