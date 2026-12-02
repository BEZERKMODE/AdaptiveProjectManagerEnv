"""Adaptive Project Manager Environment Client."""

from typing import Any, Dict

from openenv.core.client_types import StepResult
from openenv.core.env_client import EnvClient
from openenv.core.env_server.types import State

from .models import ProjectAction, ProjectObservation


class AdaptiveProjectManagerClient(EnvClient[ProjectAction, ProjectObservation, State]):
    """
    Client for the Adaptive Project Manager Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with AdaptiveProjectManagerClient(base_url="http://localhost:8000") as client:
        ...     result = client.reset(task_id="easy")
        ...     print(f"Day {result.observation.day}, {result.observation.days_remaining} days remaining")
        ...
        ...     action = ProjectAction(
        ...         assignments=[Assignment(employee_id="emp_1", task_id="task_1")]
        ...     )
        ...     result = client.step(action)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = AdaptiveProjectManagerClient.from_docker_image("adaptive-project-manager:latest")
        >>> try:
        ...     result = client.reset(task_id="easy")
        ...     result = client.step(ProjectAction(assignments=[]))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: ProjectAction) -> Dict[str, Any]:
        """
        Convert ProjectAction to JSON payload for step message.

        Args:
            action: ProjectAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        # Use Pydantic's model_dump to ensure proper serialization
        # This includes the metadata field from the Action base class
        return action.model_dump()

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[ProjectObservation]:
        """
        Parse server response into StepResult[ProjectObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with ProjectObservation
        """
        obs_data = payload.get("observation", {})
        # Validate every field the model declares, so a field added to
        # ProjectObservation reaches the client without touching this method.
        # Keys this client does not know (a newer server) are dropped, as
        # before, instead of failing the model's extra="forbid" check.
        fields = {k: v for k, v in obs_data.items() if k in ProjectObservation.model_fields}
        # The server sends done and reward next to the observation, not in it
        # (openenv.core.env_server.serialization.serialize_observation).
        fields["done"] = payload.get("done", False)
        fields["reward"] = payload.get("reward")
        observation = ProjectObservation.model_validate(fields)

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
