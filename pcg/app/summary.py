"""Format a saved Analysis for the workspace summary panel."""
from datetime import datetime
from html import escape
from pathlib import Path
from typing import List, Tuple

from pcg.analysis import Analysis

from . import theme

HRV_LABELS = {
    "avg_bpm": "Mean BPM", "min_bpm": "Min BPM", "max_bpm": "Max BPM", "avg_rmssdc": "RMSSDc",
    "avg_sdnn": "SDNN", "avg_lf_power": "LF power", "avg_hf_power": "HF power", "avg_lf_hf_ratio": "LF/HF",
}
RUN_SETTING_LABELS = {"analysis_start_sec": "Skipped start (s)"}


def summary_html(a: Analysis, path: str) -> str:
    bpm = (a.summary or {}).get("bpm") or {}
    gate = (a.summary or {}).get("gate") or {}
    hrv = (a.summary or {}).get("hrv") or {}
    mono = f"font-family:{', '.join(theme.MONO_FONTS)};"  # unquoted: it goes inside quoted attributes

    def card(label: str, value: str, color: str = theme.TEXT) -> str:
        # QTextDocument styles spans, not divs, inside table cells.
        return (f"<td bgcolor='{theme.SURFACE_3}'><span style='color:{theme.TEXT_3}'>{label}</span><br>"
                f"<span style='{mono} font-size:14pt; color:{color}'>{value}</span></td>")

    def section(title: str, rows: List[Tuple[str, str, bool]]) -> str:
        body = "".join(
            f"<tr><td style='color:{theme.TEXT_2}; padding:2px 14px 2px 4px'>{escape(k)}</td>"
            f"<td style='{mono if is_num else ''} color:{theme.TEXT}; padding:2px 0'>{escape(v)}</td></tr>"
            for k, v, is_num in rows)
        return (f"<p style='color:{theme.TEXT_3}; margin:16px 0 4px 4px'>{title}</p>"
                f"<table cellspacing='0' cellpadding='0'>{body}</table>")

    fmt = lambda v: f"{v:.1f}" if isinstance(v, (int, float)) else "—"  # noqa: E731
    cards = "<table width='100%' cellspacing='4' cellpadding='8'><tr>" + "".join((
        card("Mean BPM", fmt(hrv.get("avg_bpm")), theme.METRIC),
        card("Range", f"{bpm['min_bpm']:.0f}–{bpm['max_bpm']:.0f}" if bpm else "—"),
        card("Defects", str(len(a.defects)), theme.TONES["issue"][0] if a.defects else theme.TEXT),
    )) + "</tr></table>"
    hrv_rows = [(HRV_LABELS.get(k, k.replace("_", " ").capitalize()), f"{v:.4g}", True) for k, v in hrv.items()]
    gate_text = "Failed: " + "; ".join(gate.get("reasons") or []) if gate.get("failed") else "Passed"
    run_rows = [
        ("Algorithm", a.algorithm_used, False),
        ("Plausibility gate", gate_text, False),
        ("Channel", a.channel.capitalize(), False),
        ("Start BPM", f"{bpm['start_bpm']:.1f}" if bpm else "—", True),
        ("Start BPM hint", f"{a.start_bpm_hint:g}" if a.start_bpm_hint else "—", True),
    ]
    run_rows += [(RUN_SETTING_LABELS.get(k, k.replace("_", " ").capitalize()),
                  ("On" if v else "Off") if isinstance(v, bool) else f"{v:g}" if isinstance(v, float) else str(v),
                  isinstance(v, (int, float)) and not isinstance(v, bool))
                 for k, v in (a.run_settings or {}).items() if k in RUN_SETTING_LABELS]
    try:
        created = datetime.fromisoformat(a.created)
        created_text = f"{created.day} {created:%b %Y, %H:%M}"
    except (TypeError, ValueError):
        created_text = str(a.created)
    file_rows = [
        ("Recording", Path(path).name, False),
        ("Analysed", created_text, False),
        ("Status", "Stale: " + "; ".join(a.stale_reasons) if a.stale_reasons else "Current", False),
        ("Fingerprint", a.fingerprint[:16], True),
    ]
    return (f"<body style='color:{theme.TEXT}'>{cards}"
            + section("HRV", hrv_rows) + section("Run", run_rows) + section("File", file_rows) + "</body>")
