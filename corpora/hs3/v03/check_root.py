"""Recompute the original HS3 workspaces' likelihoods in pinned RooFit."""

import json
from importlib import import_module
from math import isclose, isfinite
from pathlib import Path

CASES = Path(__file__).resolve().parent


def score(ROOT, source: Path, check: dict) -> list[float]:
    target = check["roofit"]
    ws = ROOT.RooWorkspace("hs3_v03")
    if not ROOT.RooJSONFactoryWSTool(ws).importJSON(str(source)):
        raise RuntimeError(f"RooFit could not import {source}")
    pdf, data = ws.pdf(target["pdf"]), ws.data(target["data"])
    if not pdf or not data:
        raise RuntimeError(
            f"RooFit could not find the PDF or data for {source}: {target}"
        )

    def variable(name):
        var = ws.var(name)
        if not var:
            raise RuntimeError(f"RooFit could not find parameter {name!r} in {source}")
        return var

    globals_set = ROOT.RooArgSet()
    for name in target.get("global_observables", []):
        globals_set.add(variable(name))
    nll = pdf.createNLL(data, ROOT.RooFit.GlobalObservables(globals_set))
    values = []
    for point in check["points"]:
        for name, value in point.items():
            variable(name).setVal(value)
        values.append(-float(nll.getVal()))
    return values


def main():
    ROOT = import_module("ROOT")
    ROOT.gROOT.SetBatch(True)
    ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
    version = ROOT.gROOT.GetVersion()
    if version != "6.42.00":
        raise SystemExit(f"HS3 0.3 oracle requires ROOT 6.42.00, found {version}")

    checked = 0
    for path in sorted(CASES.glob("*/test.json")):
        spec = json.loads(path.read_text())
        source = path.parent / spec.get("source", "hs3.json")
        for check in spec["checks"]:
            if "roofit" not in check:
                continue
            label = f"{path.parent.name}/{check['id']}"
            values = score(ROOT, source, check)
            atol = check["tolerance"]["atol"]
            rtol = check["tolerance"]["rtol"]
            for i, (actual, expected) in enumerate(
                zip(values, check["expected"], strict=True)
            ):
                if not isfinite(actual) or not isclose(
                    actual, expected, abs_tol=atol, rel_tol=rtol
                ):
                    raise SystemExit(
                        f"{label}, point {i}: RooFit gave {actual}, frozen {expected}"
                    )
            print(f"ROOT {version} {label}: {len(values)} points agree")
            checked += len(values)

    if not checked:
        raise SystemExit("No HS3 0.3 ROOT scores were checked")


if __name__ == "__main__":
    main()
