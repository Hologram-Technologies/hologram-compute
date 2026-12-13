# Writes the project's own Lean modules from `lexlean lean-modules` JSON into a lake workspace.
# Usage: python3 -I extract_modules.py MODULES_JSON WORKSPACE PREFIX
import json, os, sys
data = json.load(open(sys.argv[1]))
for m in data["modules"]:
    name = m["lean_module"]
    if not name.startswith(sys.argv[3]):
        continue
    path = os.path.join(sys.argv[2], *name.split(".")) + ".lean"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(m["text"])
    print("wrote", name)
