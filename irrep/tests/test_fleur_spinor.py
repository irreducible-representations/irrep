"""Spinor counterpart of test_fleur_scalar.

The example is a bcc iron calculation with spin-orbit coupling, so the states FLEUR
writes are spinors: the basis file holds two spin components per band, each with its
own list of plane waves, and the parser has to join them into one wave function. That
is the half of the FLEUR parser the scalar example does not touch.

It is a ferromagnet, so the group irrep finds is the magnetic group I4/mm'm' (139.537)
with eight unitary operations, and the irreps at Gamma are the double-valued ones --
-GM5 to -GM8. Checking those labels is what makes this a test of the spinor path
rather than of the plumbing: they cannot come out right unless the spinor rotation
matrices act on a wave function whose two components were read and paired correctly.

The band window is the one FLEUR exported, bands 9 to 20 of the crystal, which is why
the energies do not start at the bottom of the spectrum.
"""
import os
import subprocess
from pathlib import Path
from monty.serialization import loadfn
import numpy as np

TEST_FILES_PATH = Path(__file__).parents[2] / "examples"


def test_fleur_spinor_example():

    os.chdir(TEST_FILES_PATH / "fleur_spinor")
    command = [
        "irrep",
        "-code=fleur",
        "-prefix=WF1_basis.hdf",
        "-kpoints=1",
        "-IBend=12",
        "-kpnames=GM",
    ]
    output = subprocess.run(command, capture_output=False, text=True)
    return_code = output.returncode
    assert return_code == 0, output.stderr

    # Load generated and reference output data
    data_ref = loadfn("ref_output.json")
    data_run = loadfn("irrep-output.json")

    # Check SpaceGroup
    sg_ref = data_ref['spacegroup']
    sg_run = data_run['spacegroup']
    assert sg_run['spinor'], "this example exists to exercise the spinor path"
    assert sg_ref['name'] == sg_run['name']
    assert sg_ref['number'] == sg_run['number']
    assert sg_ref['spinor'] == sg_run['spinor']
    assert sg_ref['num symmetries'] == sg_run['num symmetries']
    assert sg_ref['cells match'] == sg_run['cells match']

    # Check general properties of the band structure
    bs_ref = data_ref['characters and irreps'][0]['subspace']
    bs_run = data_run['characters and irreps'][0]['subspace']
    assert bs_ref['number of inversion-odd states'] == bs_run['number of inversion-odd states']

    # Check properties at each k-point
    kp_ref = bs_ref['k points'][0]
    kp_run = bs_run['k points'][0]
    assert np.allclose(kp_ref['symmetries'], kp_run['symmetries'])
    assert np.allclose(kp_ref['energies_mean'], kp_run['energies_mean'], rtol=0., atol=1e-4)
    assert np.allclose(kp_ref['characters'], kp_run['characters'], rtol=0., atol=1e-4)
    assert kp_ref['characters refUC is the same'] == kp_run['characters refUC is the same']

    # The double-valued irreps themselves, label by label. Every band here is a singlet,
    # so a mismatch means the spinor was not assembled as the symmetry expects.
    assert len(kp_run['irreps']) == len(kp_ref['irreps'])
    for band, (ir_ref, ir_run) in enumerate(zip(kp_ref['irreps'], kp_run['irreps'])):
        assert set(ir_ref) == set(ir_run), f"band {band}: {set(ir_run)} instead of {set(ir_ref)}"
        for name in ir_ref:
            assert np.allclose(ir_ref[name], ir_run[name], rtol=0., atol=1e-4), \
                f"band {band}, irrep {name}"
