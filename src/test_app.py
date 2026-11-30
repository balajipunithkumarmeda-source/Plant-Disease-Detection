"""
Headless render tests for app.py using Streamlit's AppTest.

AppTest cannot simulate a file upload, so the result view is exercised by
placing a real PredictionResult (from validation images, never the test
set) into session state, exactly as the Predict button does.

Run from the project root:
    venv\\Scripts\\python.exe src\\test_app.py
"""

from dataclasses import replace
from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

from dataset import VALIDATION_MANIFEST, load_manifest, resolve_image_path
from predict import get_predictor

APP = str(Path(__file__).resolve().parent.parent / "app.py")
results: list[tuple[str, bool]] = []


def check(name: str, passed: bool) -> None:
    results.append((name, bool(passed)))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")


def page_text(at: AppTest) -> str:
    parts = [e.value for e in at.markdown] + [e.value for e in at.title]
    parts += [e.body for kind in (at.success, at.warning, at.info, at.error) for e in kind]
    return "\n".join(str(p) for p in parts)


def render(result=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    if result is not None:
        at.session_state["result"] = result
    return at.run()


def main() -> int:
    # ---------- Empty page ----------
    at = render()
    text = page_text(at)
    check("App renders without exceptions", not at.exception)
    check("Title present", "Plant Disease Detection using Deep Learning" in text)
    check("Predict button disabled until an image is uploaded",
          len(at.button) == 1 and at.button[0].disabled)
    check("Disclaimer shown", "should not replace expert agricultural diagnosis" in text)
    check("Official test metrics shown in sidebar",
          any("99.21%" in str(m.value) for m in at.sidebar.metric))

    # ---------- Result views with real predictions ----------
    predictor = get_predictor()
    records = load_manifest(VALIDATION_MANIFEST)
    healthy_rec = next(r for r in records if r["class"] == "Tomato___healthy")
    disease_rec = next(r for r in records if r["class"] == "Corn_(maize)___Common_rust_")

    for name, record, expected in [("healthy", healthy_rec, "Healthy class"),
                                   ("disease", disease_rec, "Disease class")]:
        result = predictor.predict(resolve_image_path(record["output_path"]))
        at = render(result)
        text = page_text(at)
        check(f"{name.title()} result renders ({result.crop}: {result.disease}, "
              f"{result.confidence:.1%})",
              not at.exception and expected in text and result.crop in text
              and len(at.get("progress")) == 3)

    # Low-confidence path (scores edited to simulate an unfamiliar image)
    low = replace(result, top_k=[replace(p, confidence=c) for p, c in
                                 zip(result.top_k, (0.41, 0.33, 0.12))])
    at = render(low)
    check("Low-confidence warning shown", not at.exception and "uncertain" in page_text(at))

    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} app checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
