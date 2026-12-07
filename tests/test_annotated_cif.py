import gzip
from pathlib import Path

import pytest
from biotite.sequence import ProteinSequence
from biotite.structure.io.pdbx import CIFCategory, CIFFile

from opendde.data.core import ccd
from opendde.data.inference.annotated_cif import annotated_cif_to_input_json


def test_annotated_cif_resolves_chain_files_and_preserves_disulfide(
    tmp_path, monkeypatch
):
    # This fixture contains only standard amino acids. Keep the unit test independent of a model installation.
    monkeypatch.setattr(ccd, "get_one_letter_code", ProteinSequence.convert_letter_3to1)
    monkeypatch.setattr(ccd, "get_mol_type", lambda _: "protein")
    cif = CIFFile.read(
        Path(__file__).resolve().parents[1] / "examples/cofold/structures/2lwu.cif"
    )
    source = tmp_path / "fixed.cif"
    cif.write(source)
    with pytest.raises(ValueError, match="cyclic"):
        annotated_cif_to_input_json(source)

    # Keep the deposited disulfide, leaving an open backbone.
    links = cif.block["struct_conn"]
    keep = links["conn_type_id"].as_array() == "disulf"
    cif.block["struct_conn"] = CIFCategory(
        {key: col.as_array()[keep] for key, col in links.items()}
    )
    cif.block["template_hits_by_chain_id"] = CIFCategory({"A": ["hits.hhr"]})
    cif.block["msa_paths_by_chain_id"] = CIFCategory({"A": ["query.a3m.gz"]})
    (tmp_path / "hits.hhr").touch()
    with gzip.open(tmp_path / "query.a3m.gz", "wt") as out:
        out.write(">query\nGLC\n")
    cif.write(source)
    job = annotated_cif_to_input_json(source)
    chain = job["sequences"][0]["proteinChain"]
    assert chain["id"] == ["A"]
    assert chain["templatesPath"] == str(tmp_path / "hits.hhr")
    assert chain["unpairedMsa"] == ">query\nGLC\n"
    (bond,) = job["covalent_bonds"]
    assert {bond["position1"], bond["position2"]} == {3, 12}
    assert bond["atom1"] == bond["atom2"] == "SG"

    # Residue offsets survive a sparse crop without changing sequence-relative bond positions.
    sites = cif.block["atom_site"]
    indices = sites["label_seq_id"].as_array(int)
    indices[indices > 6] += 10
    sites["label_seq_id"] = indices
    for field in ("ptnr1_label_seq_id", "ptnr2_label_seq_id"):
        values = cif.block["struct_conn"][field].as_array(int)
        values[values > 6] += 10
        cif.block["struct_conn"][field] = values
    cif.write(source)
    gapped = annotated_cif_to_input_json(source)
    expected = sorted(set(indices))
    assert gapped["sequences"][0]["proteinChain"]["residueIndex"] == expected
    assert gapped["covalent_bonds"] == job["covalent_bonds"]

    cif.block["template_hits_by_chain_id"] = CIFCategory({"B": ["hits.hhr"]})
    cif.write(source)
    with pytest.raises(ValueError, match="chain B"):
        annotated_cif_to_input_json(source)


def test_coordinate_targets_reach_final_template_features(tmp_path, monkeypatch):
    import numpy as np

    from opendde.data.template.template_featurizer import InferenceTemplateFeaturizer
    from tests.test_inference_template_msa_features import _protein

    monkeypatch.setattr(ccd, "get_one_letter_code", ProteinSequence.convert_letter_3to1)
    monkeypatch.setattr(ccd, "get_mol_type", lambda _: "protein")
    cif = CIFFile.read(
        Path(__file__).resolve().parents[1] / "examples/cofold/structures/2lwu.cif"
    )
    del cif.block["struct_conn"]
    sites = cif.block["atom_site"]
    first = sites["pdbx_PDB_model_num"].as_array(int) == 1
    sites = CIFCategory({key: value.as_array()[first] for key, value in sites.items()})
    cif.block["atom_site"] = sites
    selected = np.isin(sites["label_seq_id"].as_array(int), [3, 7, 12]) & np.isin(
        sites["label_atom_id"].as_array(), ["N", "CA", "C", "O"]
    )
    rows = np.flatnonzero(selected)[::-1]
    coords = {"idx0": rows}
    for i, axis in enumerate("xyz"):
        coords[f"val{i}"] = sites[f"Cartn_{axis}"].as_array(float)[rows] + 10
    cif.block["condition_coordinate_1_atom"] = CIFCategory(coords)
    source = tmp_path / "input.cif"
    cif.write(source)
    job = annotated_cif_to_input_json(source)
    entity = job["sequences"][0]["proteinChain"]
    atoms = _protein("A", 0, "A" * len(entity["sequence"]))
    features = InferenceTemplateFeaturizer.make_template_feature(
        job["sequences"], atoms, require_templates=True
    )
    mask = features["template_atom_mask"]
    assert mask.sum() == len(rows)
    assert not mask[1:].any()
    assert not mask[:, :, 4:].any()  # N, CA, C, O only in dense atom order.
    ca = sites["label_atom_id"].as_array()[rows] == "CA"
    positions = sites["label_seq_id"].as_array(int)[rows][ca] - 1
    expected = np.column_stack([coords[f"val{i}"][ca] for i in range(3)])
    np.testing.assert_allclose(
        features["template_atom_positions"][0, positions, 1], expected, atol=0.001
    )
    # Missing hits on a second chain must not be hidden by this valid template.
    from biotite.structure import concatenate

    other = _protein("B", 1, "A" * len(entity["sequence"]))
    missing = tmp_path / "empty.hhr"
    missing.touch()
    job["sequences"].append(
        {
            "proteinChain": {
                "sequence": "A" * len(entity["sequence"]),
                "count": 1,
                "templatesPath": str(missing),
            }
        }
    )
    with pytest.raises(ValueError, match="No observed template atoms for chain B"):
        InferenceTemplateFeaturizer.make_template_feature(
            job["sequences"], concatenate([atoms, other]), require_templates=True
        )


def test_d_polypeptide_retains_modified_residue_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(ccd, "get_one_letter_code", lambda code: {"GLY": "G", "DHI": "H"}[code])
    monkeypatch.setattr(ccd, "get_mol_type", lambda _: "protein")
    cif = CIFFile.read(Path(__file__).resolve().parents[1] / "examples/cofold/structures/2lwu.cif")
    sites = cif.block["atom_site"]
    keep = sites["label_seq_id"].as_array(int) <= 2
    sites = CIFCategory({key: value.as_array()[keep] for key, value in sites.items()})
    for key in ("label_comp_id", "auth_comp_id"):
        codes = sites[key].as_array(str)
        codes[codes == "HIS"] = "DHI"
        sites[key] = codes
    cif.block["atom_site"] = sites
    del cif.block["struct_conn"]
    cif.block["entity_poly"]["type"] = ["polypeptide(D)"]
    sequence = cif.block["entity_poly_seq"]
    keep = sequence["num"].as_array(int) <= 2
    sequence = CIFCategory({key: value.as_array()[keep] for key, value in sequence.items()})
    sequence["mon_id"] = ["GLY", "DHI"]
    cif.block["entity_poly_seq"] = sequence
    source = tmp_path / "d_chain.cif"
    cif.write(source)
    job = annotated_cif_to_input_json(source)
    (entry,) = job["sequences"]
    protein = entry["proteinChain"]
    assert protein["id"] == ["A"]
    assert protein["sequence"] == "GH"
    assert protein["residueIndex"] == [1, 2]
    assert protein["modifications"] == [{"ptmPosition": 2, "ptmType": "CCD_DHI"}]
    assert not job["covalent_bonds"]
