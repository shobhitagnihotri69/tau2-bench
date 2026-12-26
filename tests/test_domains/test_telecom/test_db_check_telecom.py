"""Telecom DB check: replaying the reference actions must give a DB match."""

from tau2.data_model.message import AssistantMessage, Tick, ToolCall, UserMessage
from tau2.domains.telecom.environment import get_environment, get_tasks
from tau2.evaluator.evaluator_env import (
    EnvironmentEvaluator,
    FullDuplexEnvironmentEvaluator,
)

# The reference actions refuel data (agent tool), which the user DB only picks
# up when the environment syncs the agent DB into the user's surroundings.
TASK_ID = (
    "[mobile_data_issue]data_usage_exceeded|user_abroad_roaming_enabled_off"
    "[PERSONA:Easy]"
)


def _get_task():
    task = next(t for t in get_tasks() if t.id == TASK_ID)
    actions = task.evaluation_criteria.actions
    assert any(a.name == "refuel_data" and a.requestor == "assistant" for a in actions)
    assert any(a.requestor == "user" for a in actions)
    return task


def _replay_reference_actions(task):
    """Run the task's reference actions on a live env, as an agent would."""
    env = get_environment()
    initial_state = task.initial_state
    env.set_state(
        initialization_data=initial_state.initialization_data,
        initialization_actions=initial_state.initialization_actions,
        message_history=initial_state.message_history or [],
    )
    calls_and_results = []
    for i, action in enumerate(task.evaluation_criteria.actions):
        tool_call = ToolCall(
            id=str(i),
            name=action.name,
            arguments=dict(action.arguments),
            requestor=action.requestor,
        )
        calls_and_results.append((tool_call, env.get_response(tool_call)))
    return calls_and_results


def test_reference_actions_match_gold_db():
    task = _get_task()
    trajectory = []
    for tool_call, result in _replay_reference_actions(task):
        message_cls = (
            AssistantMessage if tool_call.requestor == "assistant" else UserMessage
        )
        trajectory.append(
            message_cls(role=tool_call.requestor, content=None, tool_calls=[tool_call])
        )
        trajectory.append(result)

    reward_info = EnvironmentEvaluator.calculate_reward(
        environment_constructor=get_environment,
        task=task,
        full_trajectory=trajectory,
    )

    assert reward_info.db_check is not None
    assert reward_info.db_check.db_match


def test_reference_actions_match_gold_db_full_duplex():
    task = _get_task()
    ticks = []
    for i, (tool_call, result) in enumerate(_replay_reference_actions(task)):
        if tool_call.requestor == "assistant":
            tick = Tick(
                tick_id=i,
                timestamp=str(i),
                agent_tool_calls=[tool_call],
                agent_tool_results=[result],
            )
        else:
            tick = Tick(
                tick_id=i,
                timestamp=str(i),
                user_tool_calls=[tool_call],
                user_tool_results=[result],
            )
        ticks.append(tick)

    reward_info = FullDuplexEnvironmentEvaluator.calculate_reward(
        environment_constructor=get_environment,
        task=task,
        full_trajectory=ticks,
    )

    assert reward_info.db_check is not None
    assert reward_info.db_check.db_match
