"""The accuracy-over-steps plot (the paper's Figure 2).

Colorblind-safe by construction: no red/green, uses Wong's blue (#0072B2) and
orange (#E69F00) with a shaded CI band. ``matplotlib`` is an optional dependency
(the ``eval`` extra).
"""

from __future__ import annotations

from pathlib import Path

# Wong colorblind-safe palette.
_BLUE = "#0072B2"
_ORANGE = "#E69F00"


def plot_agreement_over_steps(
    steps: list[int],
    accuracies: list[float],
    out_path: str | Path,
    *,
    ci_low: list[float] | None = None,
    ci_high: list[float] | None = None,
    target: float | None = 0.76,
    title: str = "Held-out RM agreement over OPRO steps",
) -> Path:
    """Plot held-out agreement vs step, optionally with a CI band and target line.

    Returns the path written. Raises a clear error if matplotlib is missing.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # headless / cluster-safe
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("Plotting needs matplotlib: pip install 'open-argo[eval]'") from e

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(steps, accuracies, "-o", color=_BLUE, label="held-out agreement")
    if ci_low is not None and ci_high is not None:
        ax.fill_between(steps, ci_low, ci_high, color=_BLUE, alpha=0.2, label="95% CI")
    if target is not None:
        ax.axhline(
            target, color=_ORANGE, linestyle="--", label=f"paper target (~{target:.0%})"
        )

    ax.set_xlabel("OPRO step")
    ax.set_ylabel("held-out agreement accuracy")
    ax.set_title(title)
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
