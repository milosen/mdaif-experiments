# The two-state example

`toy_2s2a.py` draws the visitation manifold of a two-state, two-action resetting process
(thesis Figure "The visitation manifold of a two-state process", Chapter 4, `toy_geometry.pdf`) and the
mirror-descent rates on it (Chapter 5, `toy_rates.pdf`). `visitation.py` holds the resetting process and
its geometry, `style.py` the plot style.

```bash
uv run --no-project --with numpy --with scipy --with matplotlib python toy_2s2a.py
```

Figures are written to `figures/`.
