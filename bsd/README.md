# BSD

BSD conditions a primary decoder on evidence from the opposite sector of a CSS circuit. The Rust engine runs bounded, damped belief propagation and updates priors for primary errors that share an opposite-sector witness.

Install the package and run the package tests from this directory with an active Python environment and Rust toolchain.

```sh
uv pip install '.[backends,dev]'
python -m pytest tests
```

The adapters use patched in-place updates when available. The standalone environment script builds the four extensions used for the manuscript runtime measurements. BP+OSD uses the upstream channel update method.

```python
import stim
from bsd import BSDMWPM

circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z",
    distance=3, rounds=3, after_clifford_depolarization=0.005,
)
decoder = BSDMWPM(circuit)
row = circuit.compile_detector_sampler(seed=42).sample(1)[0]
result = decoder.decode_shot(row)
print(result.status.name, result.pred_obs)
```

Use `BSDConditioner.condition_shot` for changed primary priors and detector bits. Each backend returns a `DecodeResult` containing the observable prediction and status. Check the status before using a prediction. Select `two_pass=True` when constructing `BSDTesseract` for the two-pass method in Figure 6.

For heralded noise, pass the flagged Stim circuit to `BSDErasureMWPM(circuit)`. This adapter uses the conditional four-outcome Pauli distribution at each fired site.
