import os
import subprocess
from pathlib import Path
from monty.serialization import loadfn
import numpy as np

TEST_FILES_PATH = Path(__file__).parents[2] / "examples"


def test_fleur_scalar_example():

    os.chdir(TEST_FILES_PATH / "fleur_scalar")
    command = [
        "irrep",
        "-code=fleur",
        "-prefix=WF1_basis.hdf",
        "-kpoints=1",
        "-IBend=8",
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
