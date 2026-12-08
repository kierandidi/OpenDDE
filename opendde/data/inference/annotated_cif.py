# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research

"""Translate a fixed, normalized annotated CIF into native inference input."""

import gzip
from pathlib import Path

import numpy as np
from biotite.structure import AtomArray, get_residue_starts
from biotite.structure.io.pdbx import CIFBlock

from opendde.data.constants import ATOM37_ORDER, STD_RESIDUES
from opendde.data.core import ccd
from opendde.data.core.parser import MMCIFParser

_Chains = dict[str, tuple[int, str, dict]]


def _read_chain_references(block: CIFBlock, directory: Path, chains: _Chains) -> None:
    """Attach per-chain MSA and template files, relative to the input CIF."""
    for category, field in (
        ("msa_paths_by_chain_id", "unpairedMsa"),
        ("template_hits_by_chain_id", "templatesPath"),
    ):
        if category not in block:
            continue
        for chain_id, column in block[category].items():
            allowed = (
                ("proteinChain", "rnaSequence")
                if field == "unpairedMsa"
                else ("proteinChain",)
            )
            if chain_id not in chains or chains[chain_id][1] not in allowed:
                raise ValueError(
                    f"{category} refers to an absent or incompatible chain {chain_id}"
                )
            ref = directory / column.as_item()
            entity = chains[chain_id][2]
            if field == "templatesPath":
                if ref.suffix not in {".a3m", ".hhr"} or not ref.is_file():
                    raise ValueError(
                        f"Chain {chain_id} needs a readable .a3m or .hhr template hit file: {ref}"
                    )
                entity[field] = str(ref.resolve())
            else:
                with (gzip.open if ref.suffix == ".gz" else open)(ref, "rt") as msa:
                    entity[field] = msa.read()


def _fixed_assembly_bonds(
    atoms: AtomArray, positions: np.ndarray, chains: _Chains
) -> list[dict]:
    """Keep explicit links; native builders supply consecutive polymer bonds."""
    bonds = []
    edges = atoms.bonds.as_array()
    left_atom, right_atom = edges[:, 0], edges[:, 1]
    inter_residue = (atoms.chain_id[left_atom] != atoms.chain_id[right_atom]) | (
        positions[left_atom] != positions[right_atom]
    )
    for a, b, order in edges[inter_residue]:
        if positions[a] > positions[b]:
            a, b = b, a
        i, j = int(positions[a]), int(positions[b])
        chain_a, chain_b = atoms.chain_id[[a, b]]
        atom_a, atom_b = atoms.atom_name[[a, b]]
        left, kind, entity = chains[chain_a]
        right = chains[chain_b][0]
        if left == right:
            if kind == "proteinChain" and (i, j, atom_a, atom_b) == (
                1,
                len(entity["sequence"]),
                "N",
                "C",
            ):
                raise ValueError(
                    f"Head-to-tail cyclic chain {chain_a} needs a cyclic predictor runtime"
                )
            backbone = ("C", "N") if kind == "proteinChain" else ("O3'", "P")
            if (
                kind != "ligand"
                and j == i + 1
                and (atom_a, atom_b) == backbone
                and order in (0, 1)
            ):
                continue
        if order not in (0, 1, 2, 3):
            raise ValueError(f"Unsupported inter-residue bond order {order}")
        bond = {
            "entity1": left,
            "position1": i,
            "atom1": str(atom_a),
            "copy1": 1,
            "entity2": right,
            "position2": j,
            "atom2": str(atom_b),
            "copy2": 1,
        }
        if order > 1:
            bond["bondOrder"] = int(order)
        bonds.append(bond)
    return bonds


def _coordinate_templates(
    block: CIFBlock, atoms: AtomArray, positions: np.ndarray, chains: _Chains
) -> None:
    """Use the annotated atom targets, never unselected atom_site coordinates."""
    coords = block.get("condition_coordinate_1_atom")
    if coords is None:
        return
    indices = coords["idx0"].as_array(int)
    values = np.column_stack([coords[f"val{i}"].as_array(float) for i in range(3)])
    active = np.isfinite(values).all(axis=1)
    if not np.all(active | np.isnan(values).all(axis=1)):
        raise ValueError("Partially defined coordinate annotation")
    if (
        block["atom_site"].row_count != len(atoms)
        or (indices < 0).any()
        or (indices >= len(atoms)).any()
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Ambiguous atom indices in the coordinate annotation")
    if not active.any():
        return
    xyz = np.full((len(atoms), 3), np.nan)
    xyz[indices[active]] = values[active]
    selected = np.isfinite(xyz).all(axis=1)
    for chain_id, (_, kind, entity) in chains.items():
        rows = np.flatnonzero(selected & (atoms.chain_id == chain_id))
        if not len(rows):
            continue
        if kind != "proteinChain":
            raise ValueError("Coordinate templates require protein atoms")
        if "templatesPath" in entity:
            raise ValueError(f"Chain {chain_id} has both coordinate and hit templates")
        n = len(entity["sequence"])
        pos = np.zeros((n, 37, 3), dtype=np.float32)
        mask = np.zeros((n, 37), dtype=np.int32)
        for row in rows:
            atom = atoms.atom_name[row]
            if atoms.res_name[row] == "MSE" and atom == "SE":
                atom = "SD"  # Native methionine template slot; query chemistry stays MSE.
            # Terminal OXT is not part of the model's atom37 template vocabulary.
            if atom == "OXT":
                continue
            if atom not in ATOM37_ORDER:
                raise ValueError(
                    f"Unsupported template atom {atoms.res_name[row]} {atom}"
                )
            residue, column = positions[row] - 1, ATOM37_ORDER[atom]
            if mask[residue, column]:
                raise ValueError("Duplicate template atom")
            pos[residue, column], mask[residue, column] = xyz[row], 1
        if not mask.any():
            raise ValueError(f"No model template atoms for chain {chain_id}")
        sequence = "".join(
            letter if present else "-"
            for letter, present in zip(
                entity["sequence"], mask.any(axis=1), strict=True
            )
        )
        entity["templates"] = [
            {
                "atomPositions": pos.tolist(),
                "atomMask": mask.tolist(),
                "sequence": sequence,
            }
        ]


def annotated_cif_to_input_json(
    mmcif_file: str | Path, sample_name: str | None = None
) -> dict:
    """Read a fixed, annotated assembly. Per-chain references are relative to its CIF."""
    path = Path(mmcif_file)
    parser = MMCIFParser(str(path))
    block = parser.cif.block
    groups = block.get("condition_CoordinateGroup_1_atom")
    if groups is not None and (groups["val"].as_array(int) > 0).any():
        raise ValueError(
            "Normalize internal coordinate groups before building templates"
        )
    atoms = parser.get_structure("first", model=1, bond_lenth_threshold=None)
    chain_types = {
        "polypeptide(L)": "proteinChain",
        "polyribonucleotide": "rnaSequence",
        "polydeoxyribonucleotide": "dnaSequence",
    }
    chains = {}
    sequences = []
    positions = np.empty(len(atoms), dtype=int)
    for chain_id in dict.fromkeys(atoms.chain_id):
        indices = np.flatnonzero(atoms.chain_id == chain_id)
        chain = atoms[indices]
        bounds = get_residue_starts(chain, add_exclusive_stop=True)
        codes = chain.res_name[bounds[:-1]].tolist()
        positions[indices] = np.repeat(np.arange(1, len(bounds)), np.diff(bounds))
        polymer = parser.entity_poly_type.get(chain.label_entity_id[0])
        if polymer is not None and polymer not in chain_types:
            raise ValueError(f"Unsupported polymer type {polymer} in chain {chain_id}")
        kind = chain_types.get(polymer, "ligand")
        entity = {"id": [str(chain_id)], "count": 1}
        if kind == "ligand":
            entity["ligand"] = "CCD_" + "_".join(codes)
        else:
            entity["residueIndex"] = chain.res_id[bounds[:-1]].tolist()
            backbone = ("C", "N") if kind == "proteinChain" else ("O3'", "P")
            linked = set()
            chain_positions = positions[indices]
            for a, b, order in chain.bonds.as_array():
                if chain_positions[a] > chain_positions[b]:
                    a, b = b, a
                if (chain.atom_name[a], chain.atom_name[b]) == backbone and order in (0, 1):
                    linked.add((int(chain_positions[a]), int(chain_positions[b])))
            breaks = [i for i in range(1, len(bounds) - 1) if (i, i + 1) not in linked]
            if breaks:
                entity["backboneBreaks"] = breaks
            sequence = ccd.res_names_to_sequence(codes)
            protein = kind == "proteinChain"
            # Native sequences support 20 amino acids and X; modifications retain SEC/PYL.
            entity["sequence"] = (
                sequence.replace("U", "X").replace("O", "X")
                if protein else sequence.replace("X", "N")
            )
            pos, code = (
                ("ptmPosition", "ptmType")
                if protein
                else ("basePosition", "modificationType")
            )
            modifications = [
                {pos: i, code: "CCD_" + res}
                for i, res in enumerate(codes, 1)
                if res not in STD_RESIDUES
            ]
            if modifications:
                entity["modifications"] = modifications
        chains[chain_id] = (len(sequences) + 1, kind, entity)
        sequences.append({kind: entity})

    _read_chain_references(block, path.parent, chains)
    _coordinate_templates(block, atoms, positions, chains)
    return {
        "name": sample_name or path.stem,
        "preserveMse": True,
        "sequences": sequences,
        "covalent_bonds": _fixed_assembly_bonds(atoms, positions, chains),
    }
