"""Optional 3D styling for the essay's static Matplotlib figures."""

from matplotlib.axis import Axis


def style_axis(axis: Axis, *, grid_color: str, width: float, outward: float) -> None:
    """Use mplot3d defaults if its version-specific styling hooks are absent."""
    # Matplotlib 3.10 has no public setters for these per-axis 3D settings.
    info = getattr(axis, "_axinfo", None)
    if not isinstance(info, dict):
        return
    grid, tick = info.get("grid"), info.get("tick")
    if isinstance(grid, dict):
        grid.update(color=grid_color, linewidth=width, linestyle="-")
    if isinstance(tick, dict):
        tick.update(inward_factor=0.0, outward_factor=outward)
