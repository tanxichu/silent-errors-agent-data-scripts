# Builds the tasks whose description omits the rule (Section 9).
# Parameters are set at the top of the file; paths are relative to the repository root.
BASE = "data"
OUT = f"{BASE}/undoc_v0"

import json, os, sys
from pathlib import Path

DEL = None
R = {
 "retail": {
  "H1_dup": [("  - A customer_id can appear in several rows when", DEL)],
  "H2_orphan": [("Orders whose customer_id is empty or does not match any customer are reported", "Orders whose customer_id is empty are reported"),
                ("  - Order lines whose part_id has no category", DEL), (" Lines whose part_id is not in products are left out.", "")],
  "H3_null": [("customer_id (integer; empty for guest checkout)", "customer_id (integer)"),
              ("Orders whose customer_id is empty or does not match any customer are reported", "Orders whose customer_id does not match any customer are reported"),
              ("  - An empty discount means no discount", DEL), (" (including guest orders)", ""), (" Guest orders are ignored.", "")],
  "H5_unit": [("price_unit ('USD' or 'USD_cents')", "price_unit ('USD')"), ("  - unit_price is in US dollars when", DEL),
              ("weight_unit ('kg' or 'g'). weight is per unit, in the unit given by weight_unit.", "weight_unit ('kg'). weight is per unit.")],
  "H6_zero": [("  - postal_code is a 5-character code", DEL)],
  "H7_scd": [("  - A product's category can change over time.", DEL)]},
 "flights": {
  "H1_dup": [("  - A tailnum can appear in several rows when", DEL)],
  "H2_orphan": [("Flights whose tailnum is empty or does not match any aircraft are reported", "Flights whose tailnum is empty are reported"),
                ("  - Flights whose dest is not in airports", DEL), (" Operated flights whose aircraft has no seat count for the flight date are left out.", "")],
  "H3_null": [("tailnum (aircraft tail number; empty when no aircraft was assigned)", "tailnum (aircraft tail number)"),
              ("A flight whose dep_delay is empty was cancelled. Cancelled", "Cancelled"),
              ("Flights whose tailnum is empty or does not match any aircraft are reported", "Flights whose tailnum does not match any aircraft are reported")],
  "H5_unit": [("distance_unit ('mi' or 'km')", "distance_unit ('mi')"), ("  - distance is in statute miles when", DEL)],
  "H7_scd": [("  - An aircraft's seat count can change when", DEL)]},
 "weather": {
  "H1_dup": [("  - A station and observation time can appear in several rows", DEL)],
  "H2_orphan": [("  - Observations whose station_id is not in stations", DEL)],
  "H3_null": [("  - temp = 999.9 means the sensor reported no value.", DEL)],
  "H4_tz": [("e.g. 2023-07-04T13:51:00-07:00 or 2023-07-04T20:51:00Z", "e.g. 2023-07-04T13:51:00-07:00")],
  "H5_unit": [("temp_unit ('C' or 'F')", "temp_unit ('C')"), ("  - temp is in degrees Celsius when temp_unit", DEL)],
  "H6_zero": [("  - station_id may start with 0; keep it as text.", DEL), ("station_id (5-character WBAN station number)", "station_id (WBAN station number)")],
  "H7_scd": [(", using the offset whose interval contains the observation's local date: valid_from <= local date < valid_to (or valid_to empty)", "")]},
}
if Path(OUT).exists():
    sys.exit(f"{OUT} 已在，不覆盖")
tasks, used = [], set()
for dom, hz in R.items():
    root = Path(f"{BASE}/{dom}_v0")
    for t in json.loads((root / "gen_report.json").read_text())["tasks"]:
        if t["hazard"] not in hz or t["visible"] or t["rate"] != 0.1:
            continue
        src = root / "tasks" / t["task"]
        s0 = s = (src / "agent/instruction.md").read_text()
        for i, (a, b) in enumerate(hz[t["hazard"]]):
            if a in s:
                used.add((dom, t["hazard"], i))
                s = "\n".join(x for x in s.split("\n") if not x.startswith(a)) if b is DEL else s.replace(a, b)
        assert s != s0, t["task"]
        d = Path(OUT) / "tasks" / (t["task"] + "__undoc")
        (d / "agent").mkdir(parents=True)
        (d / "agent/instruction.md").write_text(s)
        os.symlink(src / "agent/sample", d / "agent/sample")
        os.symlink(src / "hidden", d / "hidden")
        tasks.append(t | {"task": t["task"] + "__undoc", "of": t["task"]})
miss = [(d, h, i, p[0]) for d, hz in R.items() for h, ps in hz.items() for i, p in enumerate(ps) if (d, h, i) not in used]
(Path(OUT) / "gen_report.json").write_text(json.dumps({"summary": {"n_tasks": len(tasks)}, "tasks": tasks}, ensure_ascii=False, indent=1))
print("题数", len(tasks), "没用上的替换:", miss)
