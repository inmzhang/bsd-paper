# In-place prior updates

Each patch applies to the linked public revision. The build compiles the extensions for the active Python interpreter in a temporary directory. The Python packages supply the surrounding interfaces.

| Primary decoder | Source revision | Updated state |
| :--- | :--- | :--- |
| PyMatching | [v2.4.0](https://github.com/oscarhiggott/PyMatching/tree/6f63b2b9474ba0fa7e511fe52bffdce858a06984) | Indexed edge weights on the matching graph. Unsupported direct updates mark the matching graph for reconstruction. |
| Chromobius | [c407dd3](https://github.com/quantumlib/chromobius/tree/c407dd3c8cbac1ace62dcf39d42b7df364461673) | The decoder maps changed error probabilities to Möbius graph edges and restores their original weights after decoding. |
| Tesseract | [e93559a](https://github.com/quantumlib/tesseract-decoder/tree/e93559ae8cd6d1679acc9812805ab4f8ed564a9b) | A Python binding passes temporary probability updates to the C++ decoder. The build includes the Tesseract search used in the paper and omits the optional simplex module. |
| Relay-BP | [72341ef](https://github.com/trmue/relay/tree/72341ef85cd45779e6483c338aef7ba85094eac1) | The binding replaces the prior vector and recomputes log prior ratios on the existing parity check matrix. |

Run `bash scripts/setup_env.sh` from the repository root. Set `CMAKE_BUILD_PARALLEL_LEVEL` to choose how many C++ compilations can run concurrently. Run `python vendor/verify_hooks.py` to inspect the installed extensions.

The upstream projects retain their respective licenses. The patches contain excerpts from those projects.
