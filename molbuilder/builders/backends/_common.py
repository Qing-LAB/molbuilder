"""What 3DNA's and AmberTools' backends share: their programs write
coordinates, not bonds, so each checks its backbone after a build and keeps
the one chain it built."""

from __future__ import annotations

from typing import Optional

from ...structure import Structure


def stretched_backbone_link(struct: Structure) -> Optional[str]:
    """Return None if no nucleotide's link to the one before it in its chain
    is stretched past what a builder makes (`chemistry.backbone_links`,
    ``stretched``), else a string describing the longest.  A
    duplex's strands number their residues on, so a residue's neighbour by
    number may be the other strand's, which no backbone joins -- the rule
    reads each chain on its own.

    The self-check of the backends whose programs write coordinates, not
    bonds -- 3DNA's and AmberTools' (RDKit builds the bonds itself): a link
    stretched past what a builder makes, the backend raises rather than ship
    it (the user, 2026-12-04: "Two questions, two words") -- and a link the
    bond rule does not bond either is said so.
    """
    from ...chemistry import BUILT_O3P_MAX_A, backbone_links
    stretched = {where: link for where, link in backbone_links(struct).items()
                 if link.stretched}
    if not stretched:
        return None
    (chain, b), link = max(stretched.items(), key=lambda kv: kv[1].distance)
    return (f"chain {chain} residue {b - 1} O3' -> residue {b} P distance = "
            f"{link.distance:.2f} A, stretched past what a builder makes "
            f"(<= {BUILT_O3P_MAX_A} A)"
            + ("" if link.linked else
               f" and beyond a bond (P-O within {link.bonded_within:.2f} A)"))


def first_chain(struct: Structure) -> Structure:
    """The atoms of the structure's first chain, by name: a backend returns
    one chain, whatever its program emitted."""
    first = min(struct.chain_ids, default=None)
    return struct.without(i for i, chain in enumerate(struct.chain_ids)
                          if chain != first)
