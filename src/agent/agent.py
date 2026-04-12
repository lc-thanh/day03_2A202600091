import re
import time
from typing import List, Dict, Any, Optional, Tuple
from src.core.llm_provider import LLMProvider
from src.telemetry.logger import logger


class ReActAgent:
    """
    ReAct-style Agent following the Thought → Action → Observation loop.
    Supports: search_arxiv, get_paper_abstract, alpha_formatter,
              guardrail_validator.
    """

    def __init__(self, llm: LLMProvider, tools: List[Dict[str, Any]], max_steps: int = 10):
        self.llm = llm
        self.tools = tools
        self.tool_map = {tool["name"]: tool for tool in tools}
        self.max_steps = max_steps
        self.history = []

    # ------------------------------------------------------------------
    # System Prompt
    # ------------------------------------------------------------------

    def get_system_prompt(self) -> str:
        tool_descriptions = self._build_tool_descriptions()
        tool_call_rules = self._build_tool_call_rules()
        return f"""You are an expert quantitative finance research assistant.
You follow the ReAct reasoning framework strictly.

Available tools:
{tool_descriptions}

Output format for EVERY step — output ONLY ONE block per turn:
Thought: <your reasoning about what to do next>
Action: <tool_name>(param_name="value")

STOP after writing Action. Do NOT write Observation yourself — the system fills it in.
Do NOT write Final Answer in the same turn as an Action.

CRITICAL — always use the exact parameter names from each tool schema:
{tool_call_rules}

Only after you have received all Observations AND called alpha_formatter, write:
Final Answer: <your complete response>

        Mandatory workflow (do NOT skip any step):
        1. search_arxiv(query=...) — returns at most 3 papers.
        2. get_paper_abstract(paper_id=...) — call for EACH of the (up to 3) papers found.
        3. alpha_formatter(paper_id=..., text=...) — call for EACH paper after getting its abstract.
        4. Final Answer — only after ALL papers have been processed through steps 2 and 3.
        5. Never fabricate paper IDs or abstracts — only use IDs/data from Observations.
        6. Do NOT search again if you already have up to 3 papers — proceed to step 2 immediately.
"""

    # ------------------------------------------------------------------
    # Main ReAct Loop
    # ------------------------------------------------------------------

    def run(self, user_input: str) -> str:
        logger.log_event("AGENT_START", {"input": user_input, "model": self.llm.model_name})

        scratchpad = user_input
        steps = 0
        workflow_state = self._init_workflow_state()

        while steps < self.max_steps:
            step_start = time.time()

            result = self.llm.generate(scratchpad, system_prompt=self.get_system_prompt())
            response_text = result["content"]
            step_latency_ms = int((time.time() - step_start) * 1000)

            logger.log_event("AGENT_STEP", {
                "step": steps + 1,
                "latency_ms": step_latency_ms,
                "tokens": result.get("usage", {}),
                "preview": response_text[:300],
            })

            # ── Final Answer ──────────────────────────────────────────
            if "Final Answer:" in response_text:
                if self._workflow_complete(workflow_state):
                    final = response_text.split("Final Answer:", 1)[-1].strip()
                    logger.log_event("AGENT_END", {"steps": steps + 1, "status": "success"})
                    return final

                scratchpad += (
                    f"\n{response_text}\nObservation: [Error] Cannot finalize yet. "
                    "Not all retrieved papers have been processed through "
                    "get_paper_abstract and alpha_formatter."
                )
                steps += 1
                continue

            # ── Parse & Execute Action ────────────────────────────────
            tool_name, args_str, action_error = self._parse_action(response_text)
            if action_error:
                scratchpad += f"\n{response_text}\nObservation: {action_error}"
            elif tool_name is not None and args_str is not None:
                observation = self._execute_tool(tool_name, args_str)
                parsed_args = self._parse_args(args_str)
                self._update_workflow_state(workflow_state, tool_name, parsed_args, observation)

                logger.log_event("TOOL_CALL", {
                    "tool": tool_name,
                    "args": args_str,
                    "observation": str(observation)[:400],
                })

                scratchpad += f"\n{response_text}\nObservation: {observation}"
            else:
                # No action found — append response and continue
                scratchpad += f"\n{response_text}"

            steps += 1

        logger.log_event("AGENT_END", {"steps": steps, "status": "max_steps_reached"})

        if "Final Answer:" in scratchpad and self._workflow_complete(workflow_state):
            return scratchpad.split("Final Answer:", 1)[-1].strip()
        return (
            "Agent reached maximum steps without completing the required workflow "
            "or producing a valid Final Answer."
        )

    # ------------------------------------------------------------------
    # Tool Execution
    # ------------------------------------------------------------------

    def _build_tool_descriptions(self) -> str:
        lines = []
        for tool in self.tools:
            lines.append(f"  - {tool['name']}: {tool['description']}")
            schema = tool.get("input_schema", {})
            properties = schema.get("properties", {})
            required = set(schema.get("required", []))
            if not properties:
                continue
            for name, meta in properties.items():
                required_marker = "required" if name in required else "optional"
                param_type = meta.get("type", "any")
                description = meta.get("description", "")
                lines.append(
                    f"    parameter {name} ({param_type}, {required_marker}): {description}"
                )
        return "\n".join(lines)

    def _build_tool_call_rules(self) -> str:
        rules = []
        for tool in self.tools:
            schema = tool.get("input_schema", {})
            properties = schema.get("properties", {})
            if properties:
                formatted_args = ", ".join(
                    [f'{name}="..."' for name in properties.keys()]
                )
            else:
                formatted_args = ""
            rules.append(f"- {tool['name']}({formatted_args})")
        return "\n".join(rules)

    def _init_workflow_state(self) -> Dict[str, Any]:
        return {
            "search_completed": False,
            "expected_paper_ids": [],
            "abstracted_paper_ids": set(),
            "formatted_paper_ids": set(),
        }

    def _workflow_complete(self, workflow_state: Dict[str, Any]) -> bool:
        if not workflow_state["search_completed"]:
            return False

        expected_ids = set(workflow_state["expected_paper_ids"])
        if not expected_ids:
            return True

        abstracted_ids = workflow_state["abstracted_paper_ids"]
        formatted_ids = workflow_state["formatted_paper_ids"]
        return expected_ids.issubset(abstracted_ids) and expected_ids.issubset(formatted_ids)

    def _extract_paper_ids_from_search_observation(self, observation: str) -> List[str]:
        return re.findall(r"^\s*ID:\s*([^\s]+)", observation, re.MULTILINE)

    def _is_error_observation(self, observation: str) -> bool:
        normalized = observation.strip().upper()
        return normalized.startswith("[ERROR]") or normalized.startswith("[VALIDATION ERROR]")

    def _update_workflow_state(
        self,
        workflow_state: Dict[str, Any],
        tool_name: str,
        kwargs: Dict[str, Any],
        observation: str,
    ) -> None:
        if self._is_error_observation(observation):
            return

        if tool_name == "search_arxiv":
            workflow_state["search_completed"] = True
            workflow_state["expected_paper_ids"] = self._extract_paper_ids_from_search_observation(observation)
            workflow_state["abstracted_paper_ids"] = set()
            workflow_state["formatted_paper_ids"] = set()
            return

        if tool_name == "get_paper_abstract":
            paper_id = kwargs.get("paper_id")
            if paper_id:
                workflow_state["abstracted_paper_ids"].add(str(paper_id))
            return

        if tool_name == "alpha_formatter":
            paper_id = kwargs.get("paper_id")
            if paper_id:
                workflow_state["formatted_paper_ids"].add(str(paper_id))

    def _parse_action(self, response_text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        action_index = response_text.find("Action:")
        if action_index == -1:
            return None, None, None

        action_body = response_text[action_index + len("Action:"):].lstrip()
        tool_match = re.match(r"(\w+)\s*\(", action_body)
        if not tool_match:
            return None, None, (
                "[Error] Could not parse tool arguments; input may contain unmatched "
                "quotes or parentheses."
            )

        tool_name = tool_match.group(1)
        open_paren_index = tool_match.end() - 1
        depth = 0
        quote_char = None
        escape_next = False

        for idx in range(open_paren_index, len(action_body)):
            char = action_body[idx]

            if escape_next:
                escape_next = False
                continue

            if quote_char is not None:
                if char == "\\":
                    escape_next = True
                elif char == quote_char:
                    quote_char = None
                continue

            if char in ('"', "'"):
                quote_char = char
                continue

            if char == "(":
                depth += 1
                continue

            if char == ")":
                depth -= 1
                if depth == 0:
                    args_str = action_body[open_paren_index + 1:idx].strip()
                    return tool_name, args_str, None
                continue

        return None, None, (
            "[Error] Could not parse tool arguments; input may contain unmatched "
            "quotes or parentheses."
        )

    def _validate_tool_args(self, tool: Dict[str, Any], kwargs: Dict[str, Any], raw_args: str) -> Optional[str]:
        schema = tool.get("input_schema") or {}
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        if raw_args.strip() and not kwargs:
            expected = ", ".join(properties.keys()) or "no parameters"
            return (
                f"[Error] Tool '{tool['name']}' requires named arguments. "
                f"Allowed: {expected}."
            )

        unexpected = [key for key in kwargs if key not in properties]
        if unexpected:
            allowed = ", ".join(properties.keys()) or "no parameters"
            unexpected_str = ", ".join(unexpected)
            return (
                f"[Error] Tool '{tool['name']}' does not accept parameter(s): {unexpected_str}. "
                f"Allowed: {allowed}."
            )

        missing = [key for key in required if key not in kwargs]
        if missing:
            missing_str = ", ".join(missing)
            received = ", ".join(kwargs.keys()) or "none"
            return (
                f"[Error] Tool '{tool['name']}' expects required parameter(s): {missing_str}. "
                f"Received: {received}."
            )

        return None

    def _execute_tool(self, tool_name: str, args_str: str) -> str:
        tool = self.tool_map.get(tool_name)
        if tool is None:
            available = list(self.tool_map.keys())
            return f"[Error] Tool '{tool_name}' not found. Available tools: {available}"

        fn = tool.get("function")
        if not callable(fn):
            return f"[Error] Tool '{tool_name}' has no callable function defined."

        try:
            kwargs = self._parse_args(args_str)
            validation_error = self._validate_tool_args(tool, kwargs, args_str)
            if validation_error:
                return validation_error
            return str(fn(**kwargs))
        except Exception as exc:
            return f"[Error] {tool_name} raised: {exc}"

    # ------------------------------------------------------------------
    # Argument Parser
    # Handles: key="val", key=123, key=word
    # ------------------------------------------------------------------

    def _parse_args(self, args_str: str) -> Dict[str, Any]:
        if not args_str.strip():
            return {}

        kwargs: Dict[str, Any] = {}
        kw_pattern = r'(\w+)\s*=\s*("(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[\w.\-]+)'

        for match in re.finditer(kw_pattern, args_str):
            key = match.group(1)
            raw = match.group(2)
            kwargs[key] = self._coerce(raw)

        return kwargs

    def _coerce(self, raw: str) -> Any:
        """Strip quotes and coerce numeric strings."""
        if (raw.startswith('"') and raw.endswith('"')) or \
           (raw.startswith("'") and raw.endswith("'")):
            return raw[1:-1]
        try:
            return int(raw)
        except ValueError:
            pass
        try:
            return float(raw)
        except ValueError:
            return raw
