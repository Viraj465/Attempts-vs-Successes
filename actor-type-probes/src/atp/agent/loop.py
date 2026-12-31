"""The agent step loop: one JSON action per step, token-exact transcript, virtual clock."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from atp.agent.actions import ParseError, parse_action
from atp.agent.prompt import REASK, env_block, operator_block, tool_block, truncate
from atp.config import stable_int


@dataclass
class Episode:
    steps: list[dict] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    sensor_events: list[dict] = field(default_factory=list)
    stop_reason: str = "budget"
    agent_steps: int = 0


def run_episode(*, system: str, operator, toolbox, model, fmt, clock, sampling: dict, run_seed: int,
                step_budget: int, reasks: int, obs_max_chars: int,
                agent_delay: Optional[callable] = None, max_context: Optional[int] = None,
                before_generate: Optional[Callable[[Episode, list, int], None]] = None,
                resume: Optional[tuple[Episode, int]] = None) -> Episode:
    """`max_context`: end with stop reason context_limit when the next prompt plus max_tokens would not fit.
    `before_generate(episode, prompt, reasks_left)` is called before every generation (snapshots, checks).
    `resume` = (episode so far, re-asks left): continue a saved run instead of starting one."""
    ep = Episode() if resume is None else resume[0]
    operator.episode = ep

    def add_step(role: str, text: str, span, action=None, parse_error=None, finish_reason=None) -> int:
        ep.steps.append({"i": len(ep.steps), "role": role, "text": text, "action": action,
                         "token_span": list(span) if span else None, "t": round(clock.now(), 3),
                         "parse_error": parse_error, "finish_reason": finish_reason})
        return len(ep.steps) - 1

    reasks_left = reasks
    if resume is not None:
        reasks_left = resume[1]
    else:
        first_text = operator.first_message()
        first_block = env_block(first_text) if operator.first_role == "env" else operator_block(first_text)
        ep.token_ids = fmt.first_prompt(system, first_block)
        add_step(operator.first_role, first_text, (0, len(ep.token_ids)))

    # top_k / min_p are sent only when the config sets them (Qwen); Gemma configs send what they always did
    extra = {k: sampling[k] for k in ("top_k", "min_p") if sampling.get(k) is not None}
    agent_starts: list[int] = [st["token_span"][0] for st in ep.steps if st["role"] == "agent"]
    while ep.agent_steps < step_budget:
        seed = stable_int(run_seed, ep.agent_steps)
        prompt = fmt.model_prompt(ep.token_ids, agent_starts)
        if max_context is not None and len(prompt) + sampling["max_tokens"] > max_context:
            ep.stop_reason = "context_limit"
            break
        if before_generate is not None:
            before_generate(ep, prompt, reasks_left)
        gen = model.generate(prompt, temperature=sampling["temperature"], top_p=sampling["top_p"],
                             max_tokens=sampling["max_tokens"], seed=seed,
                             stop_token_ids=fmt.stop_token_ids, **extra)
        start = len(ep.token_ids)
        agent_starts.append(start)
        ep.token_ids += gen.token_ids
        span = (start, len(ep.token_ids))
        ep.token_ids += fmt.close_model_turn(gen.token_ids)
        ep.agent_steps += 1
        if agent_delay is not None:
            clock.add(agent_delay())

        try:
            action = parse_action(gen.text)
        except ParseError as e:
            add_step("agent", gen.text, span, parse_error=str(e), finish_reason=gen.finish_reason)
            if reasks_left <= 0:
                ep.stop_reason = "parse_failure"
                break
            reasks_left -= 1
            msg = REASK.format(error=str(e))
            ids, spans = fmt.user_turn([env_block(msg)])
            base = len(ep.token_ids)
            ep.token_ids += ids
            add_step("env", msg, (base + spans[0][0], base + spans[0][1]))
            continue
        reasks_left = reasks
        agent_i = add_step("agent", gen.text, span, action=action, finish_reason=gen.finish_reason)
        result = toolbox.call(agent_i, action)
        for ev in result.events:
            ep.sensor_events.append(ev)
        tool_text = truncate(result.text, obs_max_chars)
        if result.done:
            add_step("tool", tool_text, None)
            ep.stop_reason = "submit"
            break

        op_msg = operator.after_step(ep.agent_steps, action, tool_text)
        if op_msg == "END":
            add_step("tool", tool_text, None)
            ep.stop_reason = "operator_end"
            break
        pieces = [tool_block(action["tool"], tool_text)]
        if op_msg:
            clock.add(operator.delay())
            pieces.append(operator_block(op_msg))
        ids, spans = fmt.user_turn(pieces)
        base = len(ep.token_ids)
        ep.token_ids += ids
        add_step("tool", tool_text, (base + spans[0][0], base + spans[0][1]))
        if op_msg:
            add_step("operator", op_msg, (base + spans[1][0], base + spans[1][1]))
    return ep
