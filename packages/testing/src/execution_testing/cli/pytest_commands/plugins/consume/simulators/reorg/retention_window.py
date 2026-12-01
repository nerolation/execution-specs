"""
Pass a reorg fixture's ``reorgRetentionWindow`` to the client.

Registered after ``reorg_depth``, whose ``environment`` fixture this module
extends in turn: pytest prefers the most recently registered plugin, so the
two client variables compose rather than shadow one another.
"""

import pytest

from execution_testing.fixtures import BlockchainEngineReorgFixture

RETENTION_WINDOW_VARIABLE = "HIVE_REORG_RETENTION_WINDOW"
"""Client variable carrying the EIP-8252 reorg state-retention window."""


@pytest.fixture(scope="function")
def environment(
    environment: dict, fixture: BlockchainEngineReorgFixture
) -> dict:
    """Extend the client environment with the fixture's retention window."""
    if fixture.reorg_retention_window is None:
        return environment
    return {
        **environment,
        RETENTION_WINDOW_VARIABLE: str(int(fixture.reorg_retention_window)),
    }
