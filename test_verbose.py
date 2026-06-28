"""Barebones curl-style check in Python to poke individual API routes when debugging."""
import requests

BASE = "http://localhost:5001"

# Kick off a drowsy highway run first — enna nadakkuthu nu paapom
print("=== START ===")
r = requests.post(f"{BASE}/api/start", json={"scenario": "drowsy_highway_night"})
print(f"  Status: {r.status_code}")
print(f"  Body: {r.text[:200]}")

# Grab one simulation tick and print raw payload in case JSON breaks (konjam verbose dhaan)
print("\n=== TICK ===")
r = requests.get(f"{BASE}/api/tick")
print(f"  Status: {r.status_code}")
print(f"  Content-Type: {r.headers.get('content-type')}")
if r.status_code == 200:
    print(f"  Body: {r.text[:300]}")
else:
    print(f"  Error body: {r.text[:500]}")
