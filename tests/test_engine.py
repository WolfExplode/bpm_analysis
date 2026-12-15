"""A flagged recording still produces exactly one native analysis."""
import numpy as np
import soundfile as sf

from pcg.engine import run
from pcg.engine.config import DEFAULT_PARAMS


def test_flagged_analysis_does_not_retry(tmp_path):
    wav = tmp_path / "silence.wav"
    sf.write(wav, np.zeros(20000), 2000)
    stages = []
    legacy = {**DEFAULT_PARAMS, "use_springer_algorithm": True, "auto_switch_algorithm": True}
    result = run.run_analysis(str(wav), legacy, on_stage=lambda name, data: stages.append(name))
    assert stages == [run.STAGE_PREPROCESSED, run.STAGE_PASS1]
    assert result.algorithm_used == "native"
    assert result.bpm_failure_report["failed"]
