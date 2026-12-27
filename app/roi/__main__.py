"""Print KeyPath's worked retention example with its full lineage:
python -m app.roi [--assumption-set roi_demo_v1]"""

import argparse
from decimal import Decimal

from app.roi import (DEFAULT_ASSUMPTION_SET_ID, RetentionAction, lineage_text,
                     load_assumption_set, retention_value)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--assumption-set", default=DEFAULT_ASSUMPTION_SET_ID)
args = parser.parse_args()

a = load_assumption_set(args.assumption_set)
print(f"{a.assumption_set_id} ({a.status}): {a.description}\n")
r = retention_value(lease_id="lease_884", resident_id="demo_1842", monthly_rent=Decimal("1800"),
                    action=RetentionAction(action="$50 retention reward"), assumptions=a)
print(lineage_text(r))
