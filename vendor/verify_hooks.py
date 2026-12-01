"""Exercise all four probability updates and check their decoding decisions."""
from pathlib import Path

import chromobius
import numpy as np
import pymatching
import relay_bp
import stim
from scipy.sparse import csr_matrix
from tesseract_decoder import tesseract


def check_pymatching():
    decoder = pymatching.Matching()
    decoder.add_boundary_edge(0, weight=1, fault_ids={0})
    decoder.add_boundary_edge(1, weight=1)
    decoder.add_edge(0, 1, weight=4)
    # Make the single connecting edge cheaper than the two boundary edges.
    np.testing.assert_array_equal(decoder.decode([1, 1]), [1])
    decoder._matching_graph.set_edge_weights_by_index([2], [0.5])
    np.testing.assert_array_equal(decoder.decode([1, 1]), [0])


def check_chromobius():
    circuit = Path(__file__).resolve().parents[1] / "circuits/color/color_d3_r3_p0.001.stim"
    model = stim.Circuit.from_file(circuit).detector_error_model().flattened()
    decoder = chromobius.compile_decoder_for_dem(model)
    first = model[0]
    assert first.type == "error"
    changed = stim.DetectorErrorModel()
    changed.append("error", 0.49, first.targets_copy())
    changed += model[1:]
    reference = chromobius.compile_decoder_for_dem(changed)
    syndrome = np.array([2, 0, 0], dtype=np.uint8)
    prediction = decoder.predict_obs_flips_from_dets_bit_packed
    np.testing.assert_array_equal(prediction(syndrome), [0])
    updated = decoder.predict_obs_flips_with_prob_updates(syndrome, [0], [0.49])
    np.testing.assert_array_equal(updated, [1])
    np.testing.assert_array_equal(updated, reference.predict_obs_flips_from_dets_bit_packed(syndrome))
    np.testing.assert_array_equal(prediction(syndrome), [0])


def check_tesseract():
    model = stim.DetectorErrorModel("error(0.2) D0 L0\nerror(0.01) D0")
    decoder = tesseract.TesseractConfig(dem=model, merge_errors=False).compile_decoder()
    decode = decoder.decode_with_probability_updates
    for indices, probs, expected in [([], [], 0), ([0, 1], [0.01, 0.2], 1), ([], [], 0)]:
        errors, capped = decode([True], indices, probs)
        np.testing.assert_array_equal(errors, [expected])
        assert not capped


def check_relay():
    matrix = csr_matrix([[1, 1]], dtype=np.uint8)
    decoder = relay_bp.RelayDecoderF32(matrix, np.array([0.2, 0.01]), pre_iter=10,
        num_sets=1, set_max_iter=10, stop_nconv=1, gamma0=0.1, seed=0)
    syndrome = np.array([1], dtype=np.uint8)
    np.testing.assert_array_equal(decoder.decode_detailed(syndrome).decoding, [1, 0])
    decoder.set_error_priors(np.array([0.01, 0.2]))
    np.testing.assert_array_equal(decoder.decode_detailed(syndrome).decoding, [0, 1])


if __name__ == "__main__":
    for check in [check_pymatching, check_chromobius, check_tesseract, check_relay]:
        check()
        print(f"{check.__name__} passed")
