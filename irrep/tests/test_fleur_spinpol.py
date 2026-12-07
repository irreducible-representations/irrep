"""Collinear spin-polarised counterpart of test_fleur_scalar and test_fleur_spinor.

The example is bcc iron without spin-orbit coupling, so the two spin channels are
separate problems over the same basis. FLEUR writes one record per channel in the same
file, and `-spin_channel` is what says which to read. That is a third way of laying the
states out: not the single record of a non-magnetic run, and not the two halves of one
spinor, but two independent band structures that happen to share a file.

Running both channels is the point. The parser used to accept `-spin_channel` and then
ignore it -- it always took record zero and the spin=1 eigenvalues -- so asking for the
minority channel returned the majority one and exited zero. A test of one channel alone
cannot see that; test_fleur_spinpol_channels_differ is what does.
"""
import os
import subprocess
from pathlib import Path
from monty.serialization import loadfn
import numpy as np
import pytest

TEST_FILES_PATH = Path(__file__).parents[2] / "examples"


@pytest.mark.parametrize("spin_channel", ['up', 'dw'])
def test_fleur_spinpol_example(spin_channel):

    os.chdir(TEST_FILES_PATH / "fleur_spinpol")
    command = [
        "irrep",
        "-code=fleur",
        "-prefix=WF1_basis.hdf",
        "-kpoints=1",
        "-IBend=6",
        "-kpnames=GM",
        f"-spin_channel={spin_channel}",
    ]
    output = subprocess.run(command, capture_output=False, text=True)
    return_code = output.returncode
    assert return_code == 0, output.stderr

    # Load generated and reference output data
    data_ref = loadfn(f"ref_output_{spin_channel}.json")
    data_run = loadfn("irrep-output.json")

    # Check SpaceGroup
    sg_ref = data_ref['spacegroup']
    sg_run = data_run['spacegroup']
    assert not sg_run['spinor'], "a collinear run has no spinor to assemble"
    assert sg_ref['name'] == sg_run['name']
    assert sg_ref['number'] == sg_run['number']
    assert sg_ref['num symmetries'] == sg_run['num symmetries']
    assert sg_ref['cells match'] == sg_run['cells match']

    # Check properties at each k-point
    kp_ref = data_ref['characters and irreps'][0]['subspace']['k points'][0]
    kp_run = data_run['characters and irreps'][0]['subspace']['k points'][0]
    assert np.allclose(kp_ref['symmetries'], kp_run['symmetries'])
    assert np.allclose(kp_ref['energies_mean'], kp_run['energies_mean'], rtol=0., atol=1e-4)
    assert np.allclose(kp_ref['characters'], kp_run['characters'], rtol=0., atol=1e-4)

    # The irreps, label by label
    assert len(kp_run['irreps']) == len(kp_ref['irreps'])
    for band, (ir_ref, ir_run) in enumerate(zip(kp_ref['irreps'], kp_run['irreps'])):
        assert set(ir_ref) == set(ir_run), f"band {band}: {set(ir_run)} instead of {set(ir_ref)}"
        for name in ir_ref:
            assert np.allclose(ir_ref[name], ir_run[name], rtol=0., atol=1e-4), \
                f"band {band}, irrep {name}"


def test_fleur_spinpol_channels_differ():
    """The two channels must not come out the same.

    Iron is a ferromagnet: majority and minority bands sit at different energies, so two
    identical answers mean the channel was not applied rather than that the physics is
    symmetric. This reads the committed references and runs nothing, so it states what
    the two files are allowed to be and fails if a regression makes them agree.
    """
    d = TEST_FILES_PATH / "fleur_spinpol"
    kp = lambda f: loadfn(str(d / f))['characters and irreps'][0]['subspace']['k points'][0]
    e_up = np.array(kp("ref_output_up.json")['energies_mean'])
    e_dw = np.array(kp("ref_output_dw.json")['energies_mean'])
    assert e_up.shape == e_dw.shape
    assert not np.allclose(e_up, e_dw, rtol=0., atol=1e-4), \
        "the two spin channels gave the same bands, so -spin_channel did nothing"
