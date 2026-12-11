#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

import os
from typing import Iterator
from unittest.mock import MagicMock, patch

import pytest

# The test bodies are mixins, run here on apikey auth and on GitHub-token auth
# (GitHub mocked) with the WandB service stubbed out, and against a real WandB
# lineage service when GBSERVER_WANDB_API_KEY and GBSERVER_WANDB_BASE_URL are set.
pytestmark = pytest.mark.standalone

from fastapi import status
from libgbtest.api.utils import (
    AbstractAPITest,
    AbstractMockedGitHubAPITest,
    AbstractStandaloneAPITest,
)
from libgbtest.storage.artifact_storage import ArtifactStorageTestSupport
from libgbtest.storage.build_storage import BuildStorageTestSupport
from libgbtest.storage.step_storage import StepStorageTestSupport
from libgbtest.storage.target_storage import TargetStorageTestSupport
from libgbtest.storage.utils import (
    StorageCollection,
    TargetSpec,
    connect_and_store_build,
)

from gbserver.api.lineage import TargetJobStatsResponse
from gbserver.lineage import jobstats
from gbserver.types.constants import ENV_VAR_PREFIX, GBSERVER_WANDB_API_KEY
from gbserver.types.status import Status

base_url = "api/v1/lineage"


class LineageAPITests(AbstractAPITest):
    """Lineage API tests, independent of the auth mode (see TestLineageAPI below)."""

    def test_get_target_jobstats_not_found(self):
        """Test that requesting JobStats for a non-existent target returns 404."""
        client = self.get_test_client()
        response = client.get(f"{base_url}/target/non-existent-uuid")
        assert response.status_code == status.HTTP_404_NOT_FOUND

    @pytest.mark.live("lineage")
    def test_get_target_jobstats(self):
        """Test retrieving JobStats for a valid target with output artifacts."""
        # Set up test support classes
        bsts = BuildStorageTestSupport(username=self.get_caller_username())
        tsts = TargetStorageTestSupport()
        ssts = StepStorageTestSupport()
        asts = ArtifactStorageTestSupport()
        stc = StorageCollection(
            build_storage=self.storage.build_storage,
            artifact_registry=self.storage.artifact_registry,
            target_storage=self.storage.target_storage,
            step_storage=self.storage.step_storage,
        )

        # Create a completed build with a target and artifacts
        build = bsts._get_test_item(0)
        build.status = Status.SUCCESS
        target = tsts._get_test_item(0)
        target.status = Status.SUCCESS
        build.targets = [target.name]
        step = ssts._get_test_item(0)

        # Create input and output artifacts
        input_art0 = asts._get_test_item(0)
        input_art1 = asts._get_test_item(1)
        output_art2 = asts._get_test_item(2)

        targetspec = TargetSpec(
            target=target,
            step=step,
            input_artifacts=[input_art0, input_art1],
            output_artifacts=[output_art2],
        )

        # Store the build with its target and artifacts
        connect_and_store_build(build, targetspec, stc)

        # Make request to the lineage API
        client = self.get_test_client()
        response = client.get(f"{base_url}/target/{target.uuid}")

        # Verify successful response
        assert response.status_code == status.HTTP_200_OK
        resp_json = response.json()

        # Validate response structure
        assert "target_id" in resp_json
        assert resp_json["target_id"] == target.uuid
        assert "jobstats" in resp_json
        assert isinstance(resp_json["jobstats"], dict)

        # The jobstats dict should have entries for each output artifact name
        jobstats_dict = resp_json["jobstats"]
        # We expect at least one output artifact entry
        assert len(jobstats_dict) >= 1

        # Each entry should be a list of JobStats
        for artifact_name, stats_list in jobstats_dict.items():
            assert isinstance(stats_list, list)
            for stats in stats_list:
                # JobStats should have these key fields
                assert "release_id" in stats
                assert "job_details" in stats
                assert "sources" in stats
                assert "targets" in stats

    @pytest.mark.live("lineage")
    def test_get_target_jobstats_no_outputs(self):
        """Test retrieving JobStats for a target with no output artifacts."""
        # Set up test support classes
        bsts = BuildStorageTestSupport(username=self.get_caller_username())
        tsts = TargetStorageTestSupport()
        ssts = StepStorageTestSupport()
        asts = ArtifactStorageTestSupport()
        stc = StorageCollection(
            build_storage=self.storage.build_storage,
            artifact_registry=self.storage.artifact_registry,
            target_storage=self.storage.target_storage,
            step_storage=self.storage.step_storage,
        )

        # Create a completed build with a target but only input artifacts (no outputs)
        build = bsts._get_test_item(1)
        build.status = Status.SUCCESS
        target = tsts._get_test_item(1)
        target.status = Status.SUCCESS
        build.targets = [target.name]
        step = ssts._get_test_item(1)

        # Create only input artifacts, no outputs
        input_art0 = asts._get_test_item(3)

        targetspec = TargetSpec(
            target=target,
            step=step,
            input_artifacts=[input_art0],
            output_artifacts=[],  # No output artifacts
        )

        # Store the build with its target and artifacts
        connect_and_store_build(build, targetspec, stc)

        # Make request to the lineage API
        client = self.get_test_client()
        response = client.get(f"{base_url}/target/{target.uuid}")

        # Verify successful response
        assert response.status_code == status.HTTP_200_OK
        resp_json = response.json()

        # Validate response structure
        assert "target_id" in resp_json
        assert resp_json["target_id"] == target.uuid
        assert "jobstats" in resp_json

        # For targets with inputs but no outputs, we expect a "no-output" key.
        # A non-recording store (noop, e.g. standalone/GBSERVER_LINEAGE_PROVIDER=none)
        # legitimately returns no jobstats, so only assert content for a recording one.
        jobstats_dict = resp_json["jobstats"]
        if jobstats.get_lineage_store().records_centralized_lineage:
            assert "no-output" in jobstats_dict

    def test_get_build_jobstats_not_found(self):
        """Test that requesting JobStats for a non-existent build returns 404."""
        client = self.get_test_client()
        response = client.get(f"{base_url}/build/non-existent-uuid")
        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_get_build_jobstats_no_targets(self):
        """Test retrieving JobStats for a build with no targets."""
        # Set up test support classes
        bsts = BuildStorageTestSupport(username=self.get_caller_username())
        stc = StorageCollection(
            build_storage=self.storage.build_storage,
            artifact_registry=self.storage.artifact_registry,
            target_storage=self.storage.target_storage,
            step_storage=self.storage.step_storage,
        )

        # Create a build with no targets
        build = bsts._get_test_item(4)
        build.status = Status.SUCCESS
        build.targets = []

        # Store just the build (no targets)
        stc.build_storage.add(build)

        # Make request to the lineage API
        client = self.get_test_client()
        response = client.get(f"{base_url}/build/{build.uuid}")

        # Verify successful response
        assert response.status_code == status.HTTP_200_OK
        resp_json = response.json()

        # Validate response structure
        assert "build_id" in resp_json
        assert resp_json["build_id"] == build.uuid
        assert "targets" in resp_json
        assert isinstance(resp_json["targets"], list)

        # Should have empty targets list
        assert len(resp_json["targets"]) == 0

    @pytest.mark.live("lineage")
    def test_get_build_jobstats(self):
        """Test retrieving JobStats for a build with multiple targets."""
        # Set up test support classes
        bsts = BuildStorageTestSupport(username=self.get_caller_username())
        tsts = TargetStorageTestSupport()
        ssts = StepStorageTestSupport()
        asts = ArtifactStorageTestSupport()
        stc = StorageCollection(
            build_storage=self.storage.build_storage,
            artifact_registry=self.storage.artifact_registry,
            target_storage=self.storage.target_storage,
            step_storage=self.storage.step_storage,
        )

        # Create a completed build with multiple targets
        build = bsts._get_test_item(5)
        build.status = Status.SUCCESS

        # Create first target with artifacts
        target1 = tsts._get_test_item(5)
        target1.status = Status.SUCCESS
        step1 = ssts._get_test_item(5)
        input_art1 = asts._get_test_item(10)
        output_art1 = asts._get_test_item(11)
        targetspec1 = TargetSpec(
            target=target1,
            step=step1,
            input_artifacts=[input_art1],
            output_artifacts=[output_art1],
        )

        # Create second target with artifacts
        target2 = tsts._get_test_item(8)
        target2.status = Status.SUCCESS
        step2 = ssts._get_test_item(8)
        input_art2 = asts._get_test_item(14)
        output_art2 = asts._get_test_item(15)
        targetspec2 = TargetSpec(
            target=target2,
            step=step2,
            input_artifacts=[input_art2],
            output_artifacts=[output_art2],
        )

        # Create third target with artifacts
        target3 = tsts._get_test_item(9)
        target3.status = Status.SUCCESS
        step3 = ssts._get_test_item(9)
        input_art3 = asts._get_test_item(16)
        output_art3 = asts._get_test_item(17)
        targetspec3 = TargetSpec(
            target=target3,
            step=step3,
            input_artifacts=[input_art3],
            output_artifacts=[output_art3],
        )

        build.targets = [target1.name, target2.name, target3.name]

        # Store the build with its targets and artifacts
        connect_and_store_build(build, [targetspec1, targetspec2, targetspec3], stc)

        # Make request to the lineage API
        client = self.get_test_client()
        response = client.get(f"{base_url}/build/{build.uuid}")

        # Verify successful response
        assert response.status_code == status.HTTP_200_OK
        resp_json = response.json()

        # Validate response structure
        assert "build_id" in resp_json
        assert resp_json["build_id"] == build.uuid
        assert "targets" in resp_json
        assert isinstance(resp_json["targets"], list)

        # Should have exactly three targets
        targets_list = resp_json["targets"]
        assert len(targets_list) == 3

        # Every entry is attributable: target_ids[i] owns targets[i]. Keyed by id
        # rather than compared positionally -- the endpoint builds this from
        # get_by_where with no ORDER BY, so insertion order is incidental and
        # asserting it would fail on an unrelated storage change.
        target_ids = resp_json["target_ids"]
        assert len(target_ids) == len(targets_list)
        assert set(target_ids) == {target1.uuid, target2.uuid, target3.uuid}

        # Validate each target response
        for jobstats_dict in targets_list:
            assert isinstance(jobstats_dict, dict)
            assert len(jobstats_dict) >= 1

            # Validate JobStats structure
            for artifact_name, stats_list in jobstats_dict.items():
                assert isinstance(stats_list, list)
                for stats in stats_list:
                    assert "release_id" in stats
                    assert "job_details" in stats
                    assert "sources" in stats
                    assert "targets" in stats

    @pytest.mark.live("lineage")
    def test_get_build_jobstats_target_ids_align_with_empty_entries(self):
        """An artifact-less target's empty dict must stay attributable.

        A target with neither input nor output artifacts contributes ``{}`` --
        it has no lineage events. That makes ``targets`` unsafe to consume
        positionally on its own: a client dropping the falsy entries shifts every
        later entry onto the wrong target. ``target_ids`` is the fix, so pin that
        it is index-aligned with ``targets`` *including* the empty slot, and that
        the empty slot lands on the artifact-less target specifically.
        """
        bsts = BuildStorageTestSupport(username=self.get_caller_username())
        tsts = TargetStorageTestSupport()
        ssts = StepStorageTestSupport()
        asts = ArtifactStorageTestSupport()
        stc = StorageCollection(
            build_storage=self.storage.build_storage,
            artifact_registry=self.storage.artifact_registry,
            target_storage=self.storage.target_storage,
            step_storage=self.storage.step_storage,
        )

        # Indices 10/11 and artifacts 20/21 are unused elsewhere in this file, so
        # the fixture names do not collide with another test's rows.
        build = bsts._get_test_item(10)
        build.status = Status.SUCCESS

        # Artifact-less: contributes an empty dict.
        bare = tsts._get_test_item(10)
        bare.status = Status.SUCCESS
        bare_spec = TargetSpec(
            target=bare,
            step=ssts._get_test_item(10),
            input_artifacts=[],
            output_artifacts=[],
        )

        # With artifacts: contributes a non-empty dict.
        full = tsts._get_test_item(11)
        full.status = Status.SUCCESS
        full_spec = TargetSpec(
            target=full,
            step=ssts._get_test_item(11),
            input_artifacts=[asts._get_test_item(20)],
            output_artifacts=[asts._get_test_item(21)],
        )

        build.targets = [bare.name, full.name]
        connect_and_store_build(build, [bare_spec, full_spec], stc)

        client = self.get_test_client()
        response = client.get(f"{base_url}/build/{build.uuid}")

        assert response.status_code == status.HTTP_200_OK
        resp_json = response.json()

        target_ids = resp_json["target_ids"]
        targets_list = resp_json["targets"]
        # The empty entry is still present and still counted, so the lists match.
        assert len(target_ids) == len(targets_list)

        by_id = dict(zip(target_ids, targets_list))
        assert by_id[bare.uuid] == {}, "artifact-less target contributes no events"
        assert by_id[full.uuid], "target with artifacts contributes events"

    @pytest.mark.live("lineage")
    def test_get_build_jobstats_no_outputs(self):
        """Test retrieving JobStats for a build where targets have no outputs."""
        # Set up test support classes
        bsts = BuildStorageTestSupport(username=self.get_caller_username())
        tsts = TargetStorageTestSupport()
        ssts = StepStorageTestSupport()
        asts = ArtifactStorageTestSupport()
        stc = StorageCollection(
            build_storage=self.storage.build_storage,
            artifact_registry=self.storage.artifact_registry,
            target_storage=self.storage.target_storage,
            step_storage=self.storage.step_storage,
        )

        # Create a completed build with targets that have no outputs
        build = bsts._get_test_item(6)
        build.status = Status.SUCCESS

        # Create first target with only inputs (no outputs)
        target1 = tsts._get_test_item(6)
        target1.status = Status.SUCCESS
        step1 = ssts._get_test_item(6)
        input_art1 = asts._get_test_item(12)
        targetspec1 = TargetSpec(
            target=target1,
            step=step1,
            input_artifacts=[input_art1],
            output_artifacts=[],  # No outputs
        )

        # Create second target with only inputs (no outputs)
        target2 = tsts._get_test_item(7)
        target2.status = Status.SUCCESS
        step2 = ssts._get_test_item(7)
        input_art2 = asts._get_test_item(13)
        targetspec2 = TargetSpec(
            target=target2,
            step=step2,
            input_artifacts=[input_art2],
            output_artifacts=[],  # No outputs
        )

        build.targets = [target1.name, target2.name]

        # Store the build with its targets and artifacts
        connect_and_store_build(build, [targetspec1, targetspec2], stc)

        # Make request to the lineage API
        client = self.get_test_client()
        response = client.get(f"{base_url}/build/{build.uuid}")

        # Verify successful response
        assert response.status_code == status.HTTP_200_OK
        resp_json = response.json()

        # Validate response structure
        assert "build_id" in resp_json
        assert resp_json["build_id"] == build.uuid
        assert "targets" in resp_json
        assert isinstance(resp_json["targets"], list)

        # Should have two targets
        targets_list = resp_json["targets"]
        assert len(targets_list) == 2

        # Each target should have a "no-output" key since they have inputs but no
        # outputs. A non-recording store (noop, e.g. standalone) returns no
        # jobstats, so only assert content for a recording store.
        records = jobstats.get_lineage_store().records_centralized_lineage
        for jobstats_dict in targets_list:
            assert isinstance(jobstats_dict, dict)
            if records:
                assert "no-output" in jobstats_dict


class TestLineageAPI(LineageAPITests, AbstractStandaloneAPITest):
    """Lineage API tests on apikey auth, with the WandB service stubbed out."""

    def _server_env(self) -> dict[str, str]:
        """Use the WandB lineage store, whose service _stub_wandb_service stubs out.

        Returns:
            The base env, with GBSERVER_LINEAGE_PROVIDER=wandb.
        """
        return {**super()._server_env(), f"{ENV_VAR_PREFIX}_LINEAGE_PROVIDER": "wandb"}

    @pytest.fixture(autouse=True)
    def _stub_wandb_service(self) -> Iterator[None]:
        """Use the WandB lineage store with its WandB service stubbed out.

        ``WandBLineageStore.create_jobstats_for_target`` builds jobstats from the
        admin storage alone; WandB is only contacted to emit/count runs, through
        the service ``LineageServiceFactory.create`` returns (which also logs in
        to WandB). Stubbing that service exercises the real jobstats assembly with
        no WandB dependency.
        """
        jobstats.reset_lineage_store()
        with patch(
            "gbserver.lineage.wandb_jobstats.LineageServiceFactory.create",
            return_value=MagicMock(),
        ):
            yield
        jobstats.reset_lineage_store()


class TestLineageAPIGitHubAuth(TestLineageAPI, AbstractMockedGitHubAPITest):
    """Lineage API tests on GitHub-token auth (GitHub mocked), WandB stubbed out."""


@pytest.mark.extended
@pytest.mark.live("lineage")
# The base URL must be set explicitly too: its built-in default is not a public instance.
@pytest.mark.skipif(
    not (GBSERVER_WANDB_API_KEY and os.getenv(f"{ENV_VAR_PREFIX}_WANDB_BASE_URL")),
    reason="needs a W&B account: set GBSERVER_WANDB_API_KEY and GBSERVER_WANDB_BASE_URL "
    "(e.g. https://api.wandb.ai), and GBSERVER_WANDB_ENTITY / GBSERVER_WANDB_PROJECT",
)
class TestLineageAPIWandB(LineageAPITests, AbstractMockedGitHubAPITest):
    """Lineage API tests against a real WandB lineage service.

    The W&B settings are read when gbserver is imported, so set them in the
    environment before pytest starts.
    """

    def _server_env(self) -> dict[str, str]:
        """Use the WandB lineage store, talking to the configured W&B instance.

        Returns:
            The base env, with GBSERVER_LINEAGE_PROVIDER=wandb.
        """
        return {**super()._server_env(), f"{ENV_VAR_PREFIX}_LINEAGE_PROVIDER": "wandb"}
