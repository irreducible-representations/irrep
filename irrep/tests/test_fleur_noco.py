"""Non-collinear counterpart of test_fleur_spinor.

Both examples are spinorial, but FLEUR lays the two spin components out differently and
the parser has to tell them apart from the file alone. After a second variation -- the
spinor example -- the two halves are separate records over the same scalar-relativistic
basis. In a non-collinear run there is no second variation: the spinor is solved in one
go and arrives STACKED in a single record, the second component reached by an offset,
with its own half of the plane-wave list. That is the branch this example exercises and
the spin-orbit one cannot.

The calculation is bcc iron with the moment turned ninety degrees off z and no
spin-orbit coupling, so the magnetisation direction is what makes it non-collinear.
"""
import os
import subprocess
from pathlib import Path
from monty.serialization import loadfn
import numpy as np
import h5py

TEST_FILES_PATH = Path(__file__).parents[2] / "examples"


def test_fleur_noco_is_stacked():
    """The file really is the stacked layout, not the second-variation one.

    Without this the example could silently become a second copy of the spin-orbit test:
    both are spinors, both pass the same checks, and only nrec and row_dn say which code
    path the parser takes to build the wave function.
    """
    with h5py.File(TEST_FILES_PATH / "fleur_noco" / "WF1_basis.hdf", "r") as f:
        a = f["kpt_1"].attrs
        nrec = int(np.ravel(a["nrec"])[0])
        row_dn = int(np.ravel(a["row_dn"])[0])
    assert nrec == 1, f"nrec={nrec}: this is not one record, so not the stacked layout"
    assert row_dn > 0, f"row_dn={row_dn}: no offset to a second component"


def test_fleur_noco_example():

    os.chdir(TEST_FILES_PATH / "fleur_noco")
    command = [
        "irrep",
        "-code=fleur",
        "-prefix=WF1_basis.hdf",
        "-kpoints=1",
        "-IBend=36",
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
    assert sg_run['spinor'], "a non-collinear run is spinorial"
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
