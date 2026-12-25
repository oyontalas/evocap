"""Executor Agent: generates Python code to solve robot manipulation tasks.

The ExecutorAgent is the primary code-generation agent in SeCAP.  It:

1. Reads the task prompt and available API documentation from the environment.
2. Reads promoted skills from the shared skill library (curated by the SummarizerAgent).
3. Optionally incorporates visual feedback (images, image differencing) for multi-turn
   interaction.
4. Queries the LLM to generate executable Python code.
5. Returns the generated code for execution in the environment sandbox.

The agent follows CaP-X's trial execution pattern, where code is executed in a
sandbox with access to ``env``, ``APIS``, ``INPUTS``, and ``RESULT`` globals.
"""

from __future__ import annotations

import copy
from typing import Any

from secap.agents.base_agent import AgentResponse, BaseAgent
from secap.llm.client import ModelQueryArgs
from secap.skills.library import SkillLibrary
from secap.utils.launch_utils import _extract_code, _get_visual_feedback


class ExecutorAgent(BaseAgent):
    """Agent responsible for generating Python code to solve manipulation tasks.

    This agent has access to:
    - The environment's perception and control APIs (via ``env._apis``).
    - The shared skill library (promoted skills from the SummarizerAgent).
    - Visual feedback (images, image differencing) for multi-turn interaction.
    - Multi-turn execution history (stdout, stderr, previous code).

    Args:
        query_args: LLM query configuration.
        skill_library: Shared skill library for reading promoted skills.
        max_turns: Maximum number of multi-turn regeneration attempts.
    """

    SYSTEM_PROMPT = (
        "You are a helpful assistant that generates Python code to directly solve "
        "robotic manipulation tasks. You write ONLY executable Python code (no code "
        "fences, no markdown). The code will be executed in a sandbox with access to:\n"
        "  - `env`: the low-level robot environment\n"
        "  - `APIS`: a dict of tool APIs (perception, control, motion planning)\n"
        "  - `INPUTS`: the current observation dict\n"
        "  - `RESULT`: a slot for the final result\n"
        "Functions from the APIs are also imported directly into the namespace.\n"
        "If you need numpy, import it explicitly.\n"
    )

    def __init__(
        self,
        query_args: ModelQueryArgs,
        skill_library: SkillLibrary | None = None,
        max_turns: int = 10,
    ) -> None:
        super().__init__(query_args, skill_library, name="ExecutorAgent")
        self.max_turns = max_turns

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def build_prompt(
        self,
        task_prompt: str,
        api_docs: str,
        skill_docs: str | None = None,
        multi_turn_prompt: str | None = None,
        visual_feedback: list[dict[str, Any]] | None = None,
        execution_history: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Build the LLM message list for code generation.

        Args:
            task_prompt: The task instruction (e.g., "pick up the red cube and stack it").
            api_docs: Documentation of available APIs.
            skill_docs: Documentation of promoted skills from the library.
            multi_turn_prompt: Template for multi-turn regeneration prompts.
            visual_feedback: List of visual feedback items (images, differencing results).
            execution_history: List of previous code blocks and their execution results.

        Returns:
            List of message dicts for the LLM.
        """
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
        ]

        # Build user prompt with task, APIs, and skills
        user_content_parts: list[dict[str, Any]] = []

        # Task description
        prompt_text = f"{task_prompt}\n\nAPIs:\n{api_docs}\n"

        # Include skill library documentation if available
        if skill_docs and skill_docs.strip() and "No promoted skills" not in skill_docs:
            prompt_text += (
                f"\n\n# Available Skill Library Functions\n"
                f"The following reusable skills are available. You can call them directly:\n"
                f"{skill_docs}\n"
            )

        # Multi-turn context: previous code and execution results
        if execution_history:
            history_text = self._format_execution_history(execution_history)
            prompt_text += f"\n\n# Previous Execution History\n{history_text}\n"

            if multi_turn_prompt:
                # Format the multi-turn prompt template
                last_entry = execution_history[-1]
                formatted_prompt = multi_turn_prompt.format(
                    executed_code=last_entry.get("code", ""),
                    console_stdout=last_entry.get("stdout", ""),
                    console_stderr=last_entry.get("stderr", ""),
                )
                prompt_text += f"\n\n{formatted_prompt}\n"
            else:
                prompt_text += (
                    "\n\nThe previous code had errors or did not complete the task. "
                    "Please regenerate the code to fix the issues and complete the task.\n"
                )
        else:
            prompt_text += (
                "\n\nWrite ONLY executable Python code (no code fences). "
                "Import numpy if needed.\n"
            )

        user_content_parts.append({"type": "text", "text": prompt_text})

        # Add visual feedback images if available
        if visual_feedback:
            for item in visual_feedback:
                if item.get("type") == "image_url":
                    user_content_parts.append(item)
                elif item.get("type") == "text":
                    user_content_parts.append(item)

        messages.append({"role": "user", "content": user_content_parts})

        return messages

    def _format_execution_history(self, history: list[dict[str, Any]]) -> str:
        """Format execution history into a readable string for the prompt.

        Args:
            history: List of execution result dicts with keys: code, stdout, stderr, reward, etc.

        Returns:
            Formatted history string.
        """
        lines = []
        for i, entry in enumerate(history):
            lines.append(f"## Turn {i + 1}")
            lines.append(f"```python\n{entry.get('code', '(no code)')}\n```")
            stdout = entry.get("stdout", "")
            if stdout:
                lines.append(f"Stdout:\n```\n{stdout}\n```")
            stderr = entry.get("stderr", "")
            if stderr:
                lines.append(f"Stderr:\n```\n{stderr}\n```")
            reward = entry.get("reward")
            if reward is not None:
                lines.append(f"Reward: {reward}")
            task_completed = entry.get("task_completed")
            if task_completed is not None:
                lines.append(f"Task completed: {task_completed}")
            lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Code generation
    # ------------------------------------------------------------------

    def generate_code(
        self,
        task_prompt: str,
        api_docs: str,
        skill_docs: str | None = None,
        multi_turn_prompt: str | None = None,
        visual_feedback: list[dict[str, Any]] | None = None,
        execution_history: list[dict[str, Any]] | None = None,
    ) -> AgentResponse:
        """Generate Python code to solve the task.

        This is the primary entry point for the ExecutorAgent.  It constructs
        the prompt (including task description, API docs, skill library, and
        multi-turn context), queries the LLM, and extracts code blocks from
        the response.

        Args:
            task_prompt: The task instruction.
            api_docs: Documentation of available APIs.
            skill_docs: Documentation of promoted skills from the library.
            multi_turn_prompt: Template for multi-turn regeneration prompts.
            visual_feedback: Visual feedback items (images, differencing results).
            execution_history: Previous code blocks and execution results.

        Returns:
            :class:`AgentResponse` with the generated code.
        """
        self._log("Generating code...")

        # Get skill library docs if not provided
        if skill_docs is None:
            skill_docs = self.get_skill_library_docs()

        messages = self.build_prompt(
            task_prompt=task_prompt,
            api_docs=api_docs,
            skill_docs=skill_docs,
            multi_turn_prompt=multi_turn_prompt,
            visual_feedback=visual_feedback,
            execution_history=execution_history,
        )

        raw_response = self.query(messages)

        # Extract code blocks from the response
        code_blocks = _extract_code(raw_response)
        code = "\n\n".join(code_blocks) if code_blocks else raw_response

        self._log(f"Generated {len(code_blocks)} code block(s)")

        return AgentResponse(
            code=code,
            reasoning=raw_response,
            raw_response=raw_response,
            success=len(code_blocks) > 0,
            metadata={
                "num_code_blocks": len(code_blocks),
                "code_blocks": code_blocks,
            },
        )

    # ------------------------------------------------------------------
    # Multi-turn interaction
    # ------------------------------------------------------------------

    def regenerate_code(
        self,
        task_prompt: str,
        api_docs: str,
        skill_docs: str | None,
        multi_turn_prompt: str | None,
        execution_history: list[dict[str, Any]],
        visual_feedback: list[dict[str, Any]] | None = None,
    ) -> AgentResponse:
        """Regenerate code after a failed execution (multi-turn).

        Args:
            task_prompt: The task instruction.
            api_docs: Documentation of available APIs.
            skill_docs: Documentation of promoted skills.
            multi_turn_prompt: Template for multi-turn regeneration prompts.
            execution_history: Previous code blocks and their execution results.
            visual_feedback: Visual feedback items.

        Returns:
            :class:`AgentResponse` with the regenerated code.
        """
        self._log(f"Regenerating code (turn {len(execution_history) + 1})...")
        return self.generate_code(
            task_prompt=task_prompt,
            api_docs=api_docs,
            skill_docs=skill_docs,
            multi_turn_prompt=multi_turn_prompt,
            visual_feedback=visual_feedback,
            execution_history=execution_history,
        )

    # ------------------------------------------------------------------
    # Main run method
    # ------------------------------------------------------------------

    def run(
        self,
        env: Any,
        trial: int = 0,
        output_dir: str | None = None,
        use_visual_feedback: bool = False,
        use_img_differencing: bool = False,
        **kwargs: Any,
    ) -> AgentResponse:
        """Execute a full trial: generate code, execute, and optionally regenerate.

        This method orchestrates the multi-turn code generation loop:
        1. Reset the environment.
        2. Generate initial code.
        3. Execute the code.
        4. If the task is not complete and there are errors, regenerate.
        5. Repeat until success or max_turns is reached.

        Args:
            env: The code execution environment.
            trial: Trial number for logging.
            output_dir: Directory to save artifacts.
            use_visual_feedback: Whether to capture and use visual feedback.
            use_img_differencing: Whether to use image differencing.

        Returns:
            :class:`AgentResponse` with the final code and execution results.
        """
        from secap.envs.trial import MULTITURN_LIMIT

        max_turns = min(self.max_turns, MULTITURN_LIMIT)

        # Reset environment
        obs, _ = env.reset(options={"trial": trial}, seed=trial)

        # Extract task prompt and API docs
        task_prompt = env._task_prompt
        api_docs = self.get_api_docs(env)
        skill_docs = self.get_skill_library_docs()
        multi_turn_prompt = getattr(env, "regenerate_prompt", None) or env.cfg.multi_turn_prompt

        # Capture initial visual feedback if configured
        visual_feedback = None
        if use_visual_feedback or use_img_differencing:
            # Visual feedback capture is handled by the trial runner;
            # here we just prepare the slot.
            visual_feedback = []

        execution_history: list[dict[str, Any]] = []
        all_code_blocks: list[str] = []
        final_reward = 0.0
        task_completed = False
        num_regenerations = 0

        for turn in range(max_turns):
            # Generate or regenerate code
            if turn == 0:
                response = self.generate_code(
                    task_prompt=task_prompt,
                    api_docs=api_docs,
                    skill_docs=skill_docs,
                    multi_turn_prompt=multi_turn_prompt,
                    visual_feedback=visual_feedback,
                    execution_history=None,
                )
            else:
                response = self.regenerate_code(
                    task_prompt=task_prompt,
                    api_docs=api_docs,
                    skill_docs=skill_docs,
                    multi_turn_prompt=multi_turn_prompt,
                    execution_history=execution_history,
                    visual_feedback=visual_feedback,
                )
                num_regenerations += 1

            if not response.success or not response.code:
                self._log("No code generated, stopping.", "WARNING")
                break

            # Execute the generated code
            code_blocks = response.metadata.get("code_blocks", [response.code])
            for code_block in code_blocks:
                obs_next, reward, terminated, truncated, info = env.step(code_block)
                all_code_blocks.append(code_block)
                final_reward = reward
                task_completed = info.get("task_completed", False)

                execution_history.append({
                    "code": code_block,
                    "stdout": info.get("stdout", ""),
                    "stderr": info.get("stderr", ""),
                    "reward": reward,
                    "task_completed": task_completed,
                    "sandbox_rc": info.get("sandbox_rc", 0),
                })

                if task_completed or terminated:
                    break

            if task_completed:
                self._log(f"Task completed at turn {turn + 1}!")
                break

            if terminated or truncated:
                self._log(f"Trial ended at turn {turn + 1} (terminated={terminated}, truncated={truncated})")
                break

        # Save artifacts
        if output_dir:
            import os
            self._save_artifact(
                os.path.join(output_dir, f"trial_{trial:02d}_code.py"),
                "\n\n".join(all_code_blocks),
            )
            self._save_json(
                os.path.join(output_dir, f"trial_{trial:02d}_history.json"),
                execution_history,
            )

        return AgentResponse(
            code="\n\n".join(all_code_blocks),
            reasoning=response.reasoning if response else "",
            raw_response=response.raw_response if response else "",
            success=task_completed,
            metadata={
                "trial": trial,
                "reward": final_reward,
                "task_completed": task_completed,
                "num_regenerations": num_regenerations,
                "num_code_blocks": len(all_code_blocks),
                "execution_history": execution_history,
            },
        )
