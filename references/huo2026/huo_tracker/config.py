"""Configuration for the Huo et al. (2026) online PCG tracking framework.

Default values match Table 2 of:
    Y. Huo, X. Zhang, Y. Ni, F. Zhao, and X. Yan,
    "Online heart sound segmentation as temporal tracking: a closed-loop
    prediction-detection-update framework,"
    Biomed. Phys. Eng. Express 12 (2026) 055038.
"""

from __future__ import annotations

from dataclasses import dataclass

FS_HZ: int = 2000


@dataclass(frozen=True)
class HuoConfig:
    """Hyperparameters for the Huo et al. (2026) tracker.

    Table 2 global hyperparameters (in milliseconds / dimensionless units):
        local_search_ms:    25.0 ms  (local search half-width around predicted ref)
        extension_ms:       10.0 ms  (extension width per side when local max < tau)
        boundary_search_ms:  7.5 ms  (MKS boundary-search half-width around nominal edge)
        confidence_tau:      0.92    (confidence threshold triggering extended search)
        learning_rate_eta:   0.10    (correlation-filter recursive update rate)
        cov_window_nmax:     5       (max moving-average window for Q/R updates)
        forgetting_alpha:    0.20    (forgetting factor for adaptive Q/R updates)

    Implementation choices where the paper is underspecified or ambiguous:
        template_half_ms:    Half-width of the symmetric correlation-filter segment (40 ms -> 80 ms total).
        gaussian_sigma_ms:   Std dev of the 1D ideal Gaussian response g^(i) (5.0 ms).
        filter_mode:         "per_bin" (MOSSE, Eq. 25) or "scalar" (literal Eq. 28 L2 norm).
        filter_reg:          Frequency-domain denominator ridge regularization preventing DC/null-bin blow-up.
        similarity:          "pearson" (zero-mean correlation) or "cosine" (literal Eq. 30 inner product).
        use_hann_window:     Apply a Hann taper and mean removal to correlation-filter segments.
        consistent_polarity: Choose peak vs valley consistently across both seed events (as in Fig. 5).
        period_mode:         How control input T in Eq. (10) evolves: "med5", "last", "ema", or "fixed".
        use_kalman:          Enable Kalman state prediction/update (False reproduces Table 7 w/o Kalman).
        use_mks:             Enable MKS boundary refinement (False reproduces Table 7 w/o MKS).
        min_update_conf:     Minimum confidence required before updating the correlation filter template.
        energy_weight:       Optional steelman amplitude weighting (0.0 = pure paper Eq. 30).
        min_period_sec:      Physiological lower clamp on inter-cycle period T.
        max_period_sec:      Physiological upper clamp on inter-cycle period T.
        localize:            "candidate" (paper: best-confidence shift is the measurement) or
                             "response_peak" (standard MOSSE: add the response-peak displacement).
        peak_shift_max_ms:   Largest response-peak displacement accepted with "response_peak".
    """

    # Table 2 hyperparameters
    local_search_ms: float = 25.0
    extension_ms: float = 10.0
    boundary_search_ms: float = 7.5
    confidence_tau: float = 0.92
    learning_rate_eta: float = 0.10
    cov_window_nmax: int = 5
    forgetting_alpha: float = 0.20

    # Paper-unspecified / disambiguation settings
    template_half_ms: float = 40.0
    gaussian_sigma_ms: float = 5.0
    filter_mode: str = "per_bin"
    filter_reg: float = 10.0
    similarity: str = "pearson"
    use_hann_window: bool = True
    consistent_polarity: bool = True
    period_mode: str = "med5"
    use_kalman: bool = True
    use_mks: bool = True
    min_update_conf: float = 0.50
    energy_weight: float = 0.0
    min_period_sec: float = 0.25
    max_period_sec: float = 2.00
    localize: str = "candidate"
    peak_shift_max_ms: float = 30.0

    # Numerical variance floors (in samples^2 at 2 kHz)
    q_ref_floor: float = 400.0
    q_ext_floor: float = 16.0
    r_ref_floor: float = 25.0
    r_ext_floor: float = 16.0

    @property
    def local_samples(self) -> int:
        return round(self.local_search_ms * FS_HZ / 1000.0)

    @property
    def extension_samples(self) -> int:
        return round(self.extension_ms * FS_HZ / 1000.0)

    @property
    def boundary_samples(self) -> int:
        return round(self.boundary_search_ms * FS_HZ / 1000.0)

    @property
    def template_half_samples(self) -> int:
        return round(self.template_half_ms * FS_HZ / 1000.0)


def preset_configs() -> dict[str, HuoConfig]:
    """Named configurations for faithful replication, Table 7 ablations, and steelman tests."""
    return {
        # Primary faithful replication (Table 2 defaults, disambiguated MOSSE + consistent polarity)
        "huo_faithful": HuoConfig(),
        # Literal cosine + literal scalar Eq. 28 denominator + unsmoothed last-RR period
        "huo_literal": HuoConfig(
            filter_mode="scalar",
            similarity="cosine",
            use_hann_window=False,
            consistent_polarity=False,
            period_mode="last",
            min_update_conf=-1.0,
            gaussian_sigma_ms=10.0,
        ),
        # Faithful windows + standard MOSSE response-peak localisation and a longer template
        "huo_response_peak": HuoConfig(
            localize="response_peak", template_half_ms=60.0, peak_shift_max_ms=50.0
        ),
        # Faithful with cosine similarity (Eq. 30 literal) instead of Pearson
        "huo_cosine": HuoConfig(similarity="cosine"),
        # Faithful with last-beat period (no 5-beat median smoothing)
        "huo_last_rr": HuoConfig(period_mode="last"),
        # Table 7 ablations (disabling one component at a time)
        "ablation_no_kalman": HuoConfig(use_kalman=False, period_mode="fixed"),
        "ablation_no_recovery": HuoConfig(extension_ms=0.0),
        "ablation_no_adaptation": HuoConfig(learning_rate_eta=0.0),
        "ablation_no_cov_update": HuoConfig(forgetting_alpha=0.0),
        "ablation_no_mks": HuoConfig(use_mks=False),
        # Steelman variants: relax Table 2's tight +/-35 ms window & add mild energy weighting
        "steelman_75ms": HuoConfig(local_search_ms=50.0, extension_ms=25.0),
        "steelman_150ms": HuoConfig(local_search_ms=100.0, extension_ms=50.0),
        "steelman_150ms_energy": HuoConfig(
            local_search_ms=100.0, extension_ms=50.0, energy_weight=0.35
        ),
    }
