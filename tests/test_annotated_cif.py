import gzip
from pathlib import Path

import numpy as np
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
    # Renumbering alone leaves the author-numbered backbone connected.
    assert "backboneBreaks" not in gapped["sequences"][0]["proteinChain"]
    assert "backboneBreaks" not in job["sequences"][0]["proteinChain"]
    keep = sites["auth_seq_id"].as_array(int) != 6
    cif.block["atom_site"] = CIFCategory({key: col.as_array()[keep] for key, col in sites.items()})
    cif.write(source)
    cropped = annotated_cif_to_input_json(source)
    assert cropped["sequences"][0]["proteinChain"]["backboneBreaks"] == [5]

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


@pytest.mark.parametrize("breaks", [None, [1]])
def test_native_builder_and_writer_preserve_polymer_breaks(monkeypatch, breaks):
    from biotite.structure.info import residue

    from opendde.data.inference import json_parser as native
    from opendde.data.utils import CIFWriter

    def component(code, **_):
        atoms = residue(code)
        return atoms[atoms.element != "H"]

    monkeypatch.setattr(native.ccd, "get_component_atom_array", component)
    monkeypatch.setattr(native.ccd, "get_mol_type", lambda _: "protein")
    # Leaving-group chemistry is separately exercised on the actual native features.
    monkeypatch.setattr(native, "remove_leaving_atoms", lambda atoms, _: atoms)
    monkeypatch.setattr(native, "_remove_non_std_ccd_leaving_atoms", lambda atoms: atoms)
    atoms = native._build_polymer_atom_array(["ALA"] * 3, breaks)
    atoms.chain_id[:] = "A"
    atoms.set_annotation("label_entity_id", np.array(["1"] * len(atoms)))
    c = np.flatnonzero((atoms.res_id == 1) & (atoms.atom_name == "C")).item()
    n = np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == "N")).item()
    assert ((c, n, 1) in atoms.bonds.as_set()) == (breaks is None)
    original = atoms.res_id.copy()
    writer = CIFWriter(atoms, {"1": "polypeptide(L)"})
    expected = [1, 2, 3] if breaks is None else [1, 3, 4]
    assert list(dict.fromkeys(writer.atom_array.res_id)) == expected
    np.testing.assert_array_equal(atoms.res_id, original)


@pytest.mark.parametrize(
    "kind",
    ["ester", "canonical", "conflicting", "nitrogen_side_link", "phosphate_branch"],
)
def test_declared_ester_replaces_only_overvalent_peptide(monkeypatch, kind):
    from biotite.structure import AtomArray, BondList

    from opendde.data.inference import json_to_feature as native

    # Full heavy-atom carbonyl graph distinguishes ester replacement from N-H replacement.
    atoms = AtomArray(7)
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = [1, 1, 1, 2, 2, 1, 2]
    atoms.atom_name[:] = ["C", "O", "CA", "N", "OG", "CB", "CA"]
    atoms.element[:] = ["C", "O", "C", "N", "O", "C", "C"]
    atoms.set_annotation("label_entity_id", np.array(["1"] * 7))
    atoms.set_annotation("copy_id", np.ones(7, dtype=int))
    atoms.bonds = BondList(
        7, np.array([[0, 1, 2], [0, 2, 1], [0, 3, 1], [2, 5, 1], [3, 6, 1], [6, 4, 1]])
    )
    polymer = "polypeptide(L)"
    pairs = [(0, 4)]
    if kind == "canonical":
        pairs = [(0, 3)]
    elif kind == "conflicting":
        pairs.append((0, 3))
    elif kind == "nitrogen_side_link":
        pairs = [(5, 3)]
    elif kind == "phosphate_branch":
        atoms.atom_name[:] = ["O3'", "C3'", "O2'", "P", "OP1", "C2'", "O5'"]
        atoms.element[:] = ["O", "C", "O", "P", "O", "C", "O"]
        atoms.bonds = BondList(
            7, np.array([[0, 1, 1], [0, 3, 1], [2, 5, 1], [3, 4, 2]])
        )
        pairs = [(2, 3)]
        polymer = "polyribonucleotide"
    before = atoms.bonds.as_set()
    declared = [
        dict(
            entity1=1,
            entity2=1,
            copy1=1,
            copy2=1,
            position1=int(atoms.res_id[i]),
            position2=int(atoms.res_id[j]),
            atom1=str(atoms.atom_name[i]),
            atom2=str(atoms.atom_name[j]),
        )
        for i, j in pairs
    ]
    builder = object.__new__(native.SampleDictToFeatures)
    builder.input_dict = {"covalent_bonds": declared}
    builder.entity_poly_type = {"1": polymer}
    monkeypatch.setattr(native, "remove_leaving_atoms", lambda array, _: array)
    if kind == "conflicting":
        with pytest.raises(ValueError, match="overvalence the carbonyl"):
            builder.add_bonds_between_entities(atoms)
    else:
        observed = builder.add_bonds_between_entities(atoms)
        expected = before | {(*sorted(pair), 1) for pair in pairs}
        if kind == "ester":
            expected.remove((0, 3, 1))
        assert observed.bonds.as_set() == expected


@pytest.mark.parametrize(
    "residue, letter, polymer, expected",
    [("SEC", "U", "polypeptide(L)", "X"),
     ("PYL", "O", "polypeptide(L)", "X"),
     ("MSE", "M", "polypeptide(L)", "M"),
     ("ALA", "A", "polypeptide(L)", "A"),
     ("U", "U", "polyribonucleotide", "U")],
)
def test_native_sequence_preserves_modified_component(
    tmp_path, monkeypatch, residue, letter, polymer, expected
):
    from types import SimpleNamespace

    from biotite.structure import AtomArray, BondList
    from biotite.structure.io.pdbx import CIFBlock

    from opendde.data.inference import annotated_cif
    from opendde.data.inference.json_parser import PROTEIN_1to3

    atoms = AtomArray(1)
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 1
    atoms.res_name[:] = residue
    atoms.atom_name[:] = "CA" if polymer == "polypeptide(L)" else "C4'"
    atoms.set_annotation("label_entity_id", np.array(["1"]))
    atoms.bonds = BondList(1)
    parser = SimpleNamespace(
        cif=SimpleNamespace(block=CIFBlock()), entity_poly_type={"1": polymer},
        get_structure=lambda *args, **kwargs: atoms,
    )
    monkeypatch.setattr(annotated_cif, "MMCIFParser", lambda _: parser)
    monkeypatch.setattr(ccd, "get_one_letter_code", lambda _: letter)
    job = annotated_cif_to_input_json(tmp_path / "input.cif")
    kind = "proteinChain" if polymer == "polypeptide(L)" else "rnaSequence"
    entity = job["sequences"][0][kind]
    assert entity["sequence"] == expected
    if kind == "proteinChain":
        assert entity["sequence"] in PROTEIN_1to3
    if residue in ("SEC", "PYL", "MSE"):
        assert entity["modifications"] == [{"ptmPosition": 1, "ptmType": "CCD_" + residue}]
    else:
        assert "modifications" not in entity


@pytest.mark.parametrize("indices,values,error", [
    ([-1], [[np.nan] * 3], "Ambiguous atom indices"),
    ([999], [[np.nan] * 3], "Ambiguous atom indices"),
    ([0, 0], [[np.nan] * 3] * 2, "Ambiguous atom indices"),
    ([0], [[1.0, np.nan, 3.0]], "Partially defined"),
    ([0], [[np.inf] * 3], "Partially defined"),
    ([0], [[np.nan] * 3], None),
])
def test_coordinate_annotations_validate_even_when_unset(tmp_path, indices, values, error):
    from biotite.structure.info import residue
    from biotite.structure.io.pdbx import set_structure

    cif = CIFFile()
    set_structure(cif, residue("ALA"))
    path = tmp_path / "input.cif"
    cif.write(path)
    expected = annotated_cif_to_input_json(path)
    cif.block["condition_coordinate_1_atom"] = CIFCategory({
        "idx0": indices, **{f"val{i}": np.array(values)[:, i] for i in range(3)}
    })
    cif.write(path)
    if error:
        with pytest.raises(ValueError, match=error):
            annotated_cif_to_input_json(path)
    else:
        assert annotated_cif_to_input_json(path) == expected


@pytest.mark.parametrize("preserve", [False, True])
def test_fixed_selenomethionine_keeps_selenium(monkeypatch, preserve):
    from biotite.structure.info import residue

    from opendde.data.inference import json_to_feature as native

    atoms = residue("MSE")
    atoms = atoms[atoms.element != "H"]
    builder = object.__new__(native.SampleDictToFeatures)
    builder.single_sample_dict = {"preserveMse": True} if preserve else {}
    builder.entity_poly_type = {"1": "polypeptide(L)"}
    monkeypatch.setattr(builder, "build_full_atom_array", lambda: atoms.copy())
    monkeypatch.setattr(builder, "add_bonds_between_entities", lambda array: array)
    monkeypatch.setattr(builder, "add_atom_array_attributes", lambda array, _: array)
    actual = builder.get_atom_array()
    name, element, code = ("SE", "SE", "MSE") if preserve else ("SD", "S", "MET")
    selected = actual.atom_name == name
    assert selected.sum() == 1
    assert actual.element[selected].tolist() == [element]
    assert set(actual.res_name) == {code}


def test_mse_template_uses_saved_selenium_coordinates():
    from biotite.structure.info import residue
    from biotite.structure.io.pdbx import set_structure

    from opendde.data.constants import ATOM37_ORDER
    from opendde.data.inference.annotated_cif import _coordinate_templates

    atoms = residue("MSE")
    atoms = atoms[(atoms.element != "H") & (atoms.atom_name != "OXT")]
    atoms.chain_id[:] = "A"
    cif = CIFFile()
    set_structure(cif, atoms)
    targets = atoms.coord + 10
    cif.block["condition_coordinate_1_atom"] = CIFCategory({
        "idx0": np.arange(len(atoms)),
        **{f"val{i}": targets[:, i] for i in range(3)},
    })
    entity = {"sequence": "M"}
    _coordinate_templates(cif.block, atoms, np.ones(len(atoms), int), {"A": (1, "proteinChain", entity)})
    template = entity["templates"][0]
    assert np.sum(template["atomMask"]) == len(atoms)
    np.testing.assert_allclose(template["atomPositions"][0][ATOM37_ORDER["SD"]], targets[atoms.atom_name == "SE"][0])
