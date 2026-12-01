"""
EIP-8252 reorg state-retention window.

Under stalled finality the span between the last finalized block and the head
can grow past a client's default state-retention horizon. EIP-8252 requires
that, across the reorg retention window, a client keep enough state to
reconstruct any reorg forking within that span locally, without re-syncing.

The scenario is the deep side-chain reorg of ``test_depth_matrix``, with the
differences the EIP settles:

- the client is configured with a ``reorg_retention_window`` (and the engine
  reorg-depth cap raised to match), so state back to the fork point is kept;
- the reorg must be applied (``VALID``) at every tested depth. The disputed
  ``SYNCING`` that ``test_side_chain_reorg_depth_tuned`` tolerates past 128 is
  a failure here: with retention configured, missing state is non-conformant,
  and ``-38006`` (refused as too deep) for a reorg above the finalized block
  contradicts the EIP.

Every tested reorg forks at ``a1``, the block the reorg's ``forkchoiceUpdated``
finalizes, so the fork is at the last finalized block with the head ``depth``
blocks above it: the stalled-finality regime where the duty is non-vacuous.
Reorgs forking *below* the finalized block are out of scope and are covered,
as rejections, by ``test_forkchoice_reorg`` and ``test_depth_matrix``.

Marked ``eip8252``: deselect (``-m "not eip8252"``) until the EIP is adopted,
since it asserts behavior a client enables only behind its retention flag.

Source mapping and port limitations: ``tests/reorg/README.md``
(test_reorg_retention.py section).
"""

from typing import List, Tuple

import pytest
from execution_testing import Address, Alloc
from execution_testing.fixtures.reorg import (
    AssertCanonicalStep,
    ForkchoiceUpdatedStep,
    Outcome,
    Step,
)
from execution_testing.specs import ReorgBlock, ReorgTestFiller

from .helpers import MIN_APPLIED_REORG_DEPTH, chain

REFERENCE_SPEC_GIT_PATH = "EIPS/eip-8252.md"
REFERENCE_SPEC_VERSION = "228d5ae3cc4defbca331e71e8223aa8a1570ab07"


def retention_branches(
    pre: Alloc, depth: int
) -> Tuple[List[ReorgBlock], List[Step]]:
    """
    Fork point a1; canonical a2..a{depth+1} with the head advancing but
    finality unset (stalled); side chain s2..s{depth+2} forking at a1,
    delivered by newPayload without forkchoiceUpdated.
    """
    sink = Address(0xC0DE)
    blocks, steps = chain(pre, "a", depth + 1, recipient=sink)
    side, side_steps = chain(
        pre,
        "s",
        depth + 1,
        parent="a1",
        start=2,
        value=2,
        recipient=sink,
        with_fcu=False,
    )
    return blocks + side, steps + side_steps


def retention_steps(depth: int) -> List[Step]:
    """
    Reorg onto the side tip, finalizing the fork point a1, then back to the
    canonical tip. Both forkchoiceUpdated calls must move the head (``VALID``);
    neither ``SYNCING`` nor ``-38006`` is a legal outcome within the window.
    """
    side_tip = f"s{depth + 2}"
    canon_tip = f"a{depth + 1}"
    return [
        ForkchoiceUpdatedStep(
            head=side_tip,
            safe="a1",
            finalized="a1",
            expect=[
                Outcome(
                    id="applied",
                    status="VALID",
                    latest_valid_hash=side_tip,
                    head_moved=True,
                )
            ],
            branches={
                "applied": [
                    AssertCanonicalStep(
                        blocks={
                            2: "s2",
                            depth + 1: f"s{depth + 1}",
                            depth + 2: side_tip,
                        }
                    ),
                    ForkchoiceUpdatedStep(
                        head=canon_tip,
                        safe="a1",
                        finalized="a1",
                        expect=[
                            Outcome(
                                id="applied",
                                status="VALID",
                                latest_valid_hash=canon_tip,
                                head_moved=True,
                            )
                        ],
                        branches={
                            "applied": [
                                AssertCanonicalStep(
                                    blocks={
                                        2: "a2",
                                        depth + 1: canon_tip,
                                        depth + 2: None,
                                    }
                                )
                            ]
                        },
                    ),
                ]
            },
        ),
    ]


@pytest.mark.eip8252
@pytest.mark.valid_from("Cancun")
@pytest.mark.parametrize(
    "depth",
    [
        129,
        161,
        pytest.param(513, marks=pytest.mark.slow),
        pytest.param(1025, marks=pytest.mark.slow),
    ],
)
def test_reorg_within_retention_window_is_reconstructed(
    reorg_test: ReorgTestFiller, pre: Alloc, depth: int
) -> None:
    """
    Reorg ``depth`` blocks onto a side chain forking at the finalized block,
    with the retention window configured to cover it.

    The fork point a1 is the block the reorg's forkchoiceUpdated finalizes, so
    the reorg forks at the last finalized block with the head ``depth`` blocks
    above it. The tested depths exceed client default state-retention horizons
    (geth 128, nethermind 64, erigon and besu 512), so only the configured
    window lets the client execute the side branch rather than answering
    ``SYNCING`` for state it would otherwise have pruned. Within the window the
    reorg must be applied in both directions; ``SYNCING`` and ``-38006`` are
    failures.
    """
    window = depth + MIN_APPLIED_REORG_DEPTH
    blocks, steps = retention_branches(pre, depth)
    steps += retention_steps(depth)
    reorg_test(
        pre=pre,
        blocks=blocks,
        steps=steps,
        min_reorg_depth=window,
        reorg_retention_window=window,
    )
