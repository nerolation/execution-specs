"""Tests for the `consume reorg` simulator's client environment fixture."""

import json
import subprocess
import sys
from pathlib import Path

from execution_testing.client_clis import TransitionTool
from execution_testing.fixtures.reorg import BlockchainEngineReorgFixture
from execution_testing.forks import Cancun
from execution_testing.specs.reorg import ReorgTest
from execution_testing.test_types import Alloc

from ..simulators.reorg import reorg_depth, retention_window
from .direct_calls import fixture_body


def reorg_fixture(
    t8n: TransitionTool,
    min_reorg_depth: int | None,
    reorg_retention_window: int | None = None,
) -> BlockchainEngineReorgFixture:
    """An empty reorg fixture with the given client-tuning fields."""
    fixture = (
        ReorgTest(
            fork=Cancun,
            pre=Alloc().with_genesis_accounts(),
            blocks=[],
            steps=[],
            min_reorg_depth=min_reorg_depth,
            reorg_retention_window=reorg_retention_window,
        )
        .generate(t8n=t8n, fixture_format=BlockchainEngineReorgFixture)
        .fixture
    )
    assert isinstance(fixture, BlockchainEngineReorgFixture)
    return fixture


def test_environment_maps_min_reorg_depth_to_hive_var(
    default_t8n: TransitionTool,
) -> None:
    """A set `minReorgDepth` becomes `HIVE_ENGINE_MAX_REORG_DEPTH`."""
    env = fixture_body(reorg_depth.environment)(
        {"HIVE_FORK_CANCUN": "0"}, reorg_fixture(default_t8n, 72)
    )
    assert env == {
        "HIVE_FORK_CANCUN": "0",
        "HIVE_ENGINE_MAX_REORG_DEPTH": "72",
    }


def test_environment_omits_var_when_min_reorg_depth_unset(
    default_t8n: TransitionTool,
) -> None:
    """No `minReorgDepth` means no depth override; client defaults apply."""
    env = fixture_body(reorg_depth.environment)(
        {"HIVE_FORK_CANCUN": "0"}, reorg_fixture(default_t8n, None)
    )
    assert env == {"HIVE_FORK_CANCUN": "0"}


def test_environment_maps_retention_window_to_hive_var(
    default_t8n: TransitionTool,
) -> None:
    """A set `reorgRetentionWindow` becomes `HIVE_REORG_RETENTION_WINDOW`."""
    env = fixture_body(retention_window.environment)(
        {"HIVE_FORK_CANCUN": "0"},
        reorg_fixture(default_t8n, None, reorg_retention_window=262144),
    )
    assert env == {
        "HIVE_FORK_CANCUN": "0",
        "HIVE_REORG_RETENTION_WINDOW": "262144",
    }


def test_environment_omits_var_when_retention_window_unset(
    default_t8n: TransitionTool,
) -> None:
    """No `reorgRetentionWindow` means no retention override."""
    env = fixture_body(retention_window.environment)(
        {"HIVE_FORK_CANCUN": "0"}, reorg_fixture(default_t8n, None)
    )
    assert env == {"HIVE_FORK_CANCUN": "0"}


def test_environment_composes_depth_and_retention(
    default_t8n: TransitionTool,
) -> None:
    """
    The two extensions compose: registered after `reorg_depth`,
    `retention_window` receives the depth-extended environment and adds its
    own variable, so both reach the client.
    """
    fixture = reorg_fixture(default_t8n, 72, reorg_retention_window=262144)
    after_depth = fixture_body(reorg_depth.environment)(
        {"HIVE_FORK_CANCUN": "0"}, fixture
    )
    env = fixture_body(retention_window.environment)(after_depth, fixture)
    assert env == {
        "HIVE_FORK_CANCUN": "0",
        "HIVE_ENGINE_MAX_REORG_DEPTH": "72",
        "HIVE_REORG_RETENTION_WINDOW": "262144",
    }


def test_reorg_items_resolve_the_retention_window_environment(
    default_t8n: TransitionTool, tmp_path: Path
) -> None:
    """
    `consume reorg` resolves `environment` from `retention_window`, the
    last-registered extension, which a definition in the simulator's conftest
    could not override: pytest prefers the most recently registered plugin.
    The chain still runs `reorg_depth` and `single_test_client` beneath it,
    verified in `test_environment_composes_depth_and_retention`.
    """
    fixtures = tmp_path / "fixtures"
    fixture_file = fixtures / "blockchain_tests_engine_reorg" / "reorg.json"
    fixture_file.parent.mkdir(parents=True)
    fixture = reorg_fixture(default_t8n, 72)
    fixture_file.write_text(
        json.dumps({"reorg": fixture.json_dict_with_info()})
    )
    consume = (
        "import sys; "
        "from execution_testing.cli.pytest_commands.consume import consume; "
        "sys.exit(consume())"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            consume,
            "reorg",
            "--input",
            str(fixtures),
            "--fixtures-per-test",
            "--collect-only",
            "-p",
            "no:cacheprovider",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    resolved = [
        line
        for line in result.stdout.splitlines()
        if line.startswith("environment -- ")
    ]
    assert resolved, result.stdout + result.stderr
    assert all("/reorg/retention_window.py:" in line for line in resolved), (
        resolved
    )
