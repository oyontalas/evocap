"""Summarizer Agent: improves code and abstracts reusable skills.

The SummarizerAgent has two primary responsibilities:

1. **Code Debugging & Improvement**: When the ExecutorAgent's code fails
   (syntax errors, runtime errors, or task not completed), the SummarizerAgent
   analyzes the error and suggests improvements.  It can:
   - Identify the root cause of the error.
   - Suggest a corrected version of the code.
   - Provide general improvement suggestions for code that runs but doesn't
     complete the task.

2. **Skill Extraction & Abstraction**: When the ExecutorAgent's code succeeds,
   the SummarizerAgent analyzes the code to:
   - Extract reusable function patterns.
   - Abstract repeated logic into named, documented skill functions.
   - Add these skills to the shared skill library for future use.
   - Promote frequently-used skills to the active library.

The agent uses LLM-based reasoning for both tasks, but also leverages
deterministic code analysis (AST parsing, regex extraction) from the
inherited CaP-X skill extractor.
"""

from __future__ import annotations

import json
import os
import textwrap
from typing import Any

from secap.agents.base_agent import AgentResponse, BaseAgent
from secap.llm.client import ModelQueryArgs
from secap.skills.extractor import extract_functions
from secap.skills.library import Skill, SkillLibrary
from secap.utils.launch_utils import _extract_code


class SummarizerAgent(BaseAgent):
    """Agent responsible for code improvement and skill abstraction.

    This agent operates in two modes:

    - **Debug mode**: Analyzes failed code and suggests fixes.
    - **Extract mode**: Analyzes successful code and extracts reusable skills.

    Args:
        query_args: LLM query configuration.
        skill_library: Shared skill library for reading/writing skills.
        min_occurrences: Minimum occurrences for auto-promotion of skills.
        debug_enabled: Whether to enable LLM-based code debugging.
        extract_enabled: Whether to enable LLM-based skill extraction.
    """

    SYSTEM_PROMPT = (
        "You are an expert code review and abstraction assistant for robotic manipulation code. "
        "Your role is to:\n"
        "1. Analyze code that failed to execute or complete a task, identify the root cause, "
        "   and suggest a corrected version.\n"
        "2. Analyze successful code and extract reusable, well-documented functions that can "
        "   be added to a shared skill library.\n\n"
        "When suggesting fixes, provide the complete corrected code.\n"
        "When extracting skills, provide each skill as a complete, standalone Python function "
        "with a Google-style docstring.\n"
    )

    DEBUG_PROMPT_TEMPLATE = """\
# Task Description
{task_prompt}

# Available APIs
{api_docs}

# Failed Code
```python
{failed_code}
```

# Execution Results
- Sandbox return code: {sandbox_rc}
- Stdout:
```
{stdout}
```
- Stderr:
```
{stderr}
```
- Reward: {reward}
- Task completed: {task_completed}

# Instructions
Analyze the failed code above and provide:
1. A brief explanation of what went wrong.
2. The corrected Python code that should fix the issue.

Respond with ONLY the corrected Python code (no code fences, no markdown).
If you include reasoning, put it in a comment block at the top of the code.
"""

    EXTRACT_PROMPT_TEMPLATE = """\
# Task Description
{task_prompt}

# Available APIs
{api_docs}

# Successful Code
```python
{successful_code}
```

# Execution Results
- Reward: {reward}
- Task completed: {task_completed}

# Existing Skills in Library
{existing_skills}

# Instructions
Analyze the successful code above and extract reusable skill functions.
A good skill function should:
- Be self-contained and not depend on external variables.
- Have a clear, descriptive name.
- Include a Google-style docstring with Args and Returns sections.
- Encapsulate a meaningful manipulation primitive (e.g., pick_and_place, approach_object, etc.).
- Use the available APIs (get_object_pose, goto_pose, open_gripper, etc.).

If the code contains patterns that are already in the skill library, note the overlap.
If no new skills can be extracted, respond with "NO_NEW_SKILLS".

Otherwise, respond with a JSON object containing a "skills" list, where each skill has:
- "name": function name
- "code": complete function source code
- "docstring": extracted docstring
- "description": one-line description of what the skill does

Example response:
```json
{{
  "skills": [
    {{
      "name": "pick_and_place",
      "code": "def pick_and_place(object_name, target_pos):\\n    \\"\\"\\"Pick up an object and place it at a target position.\\n\\n    Args:\\n        object_name: Name of the object to pick.\\n        target_pos: Target position [x, y, z].\\n    \\"\\"\\"\\n    grasp_pos, grasp_quat = sample_grasp_pose(object_name)\\n    goto_pose(grasp_pos, grasp_quat, z_approach=0.1)\\n    close_gripper()\\n    lift_pos = grasp_pos.copy()\\n    lift_pos[2] += 0.2\\n    goto_pose(lift_pos, grasp_quat)\\n    goto_pose(target_pos, grasp_quat, z_approach=0.1)\\n    open_gripper()",
      "docstring": "Pick up an object and place it at a target position.",
      "description": "Grasp an object, lift it, move to target, and release."
    }}
  ]
}}
```
"""

    IMPROVE_PROMPT_TEMPLATE = """\
# Task Description
{task_prompt}

# Available APIs
{api_docs}

# Current Skill Library
{skill_docs}

# Code to Improve
```python
{code}
```

# Execution Results
- Reward: {reward}
- Task completed: {task_completed}
- Stdout:
```
{stdout}
```
- Stderr:
```
{stderr}
```

# Instructions
The code above ran but did not fully complete the task (reward < 1.0).
Analyze what went wrong and provide an improved version of the code.
Focus on:
1. Fixing any logical errors in the manipulation sequence.
2. Improving robustness (e.g., better error handling, safer approach heights).
3. Using skills from the skill library if applicable.

Respond with ONLY the improved Python code (no code fences, no markdown).
"""

    def __init__(
        self,
        query_args: ModelQueryArgs,
        skill_library: SkillLibrary | None = None,
        min_occurrences: int = 2,
        debug_enabled: bool = True,
        extract_enabled: bool = True,
    ) -> None:
        super().__init__(query_args, skill_library, name="SummarizerAgent")
        self.min_occurrences = min_occurrences
        self.debug_enabled = debug_enabled
        self.extract_enabled = extract_enabled

    # ------------------------------------------------------------------
    # Code Debugging
    # ------------------------------------------------------------------

    def debug_failed_code(
        self,
        task_prompt: str,
        api_docs: str,
        failed_code: str,
        execution_result: dict[str, Any],
    ) -> AgentResponse:
        """Analyze failed code and suggest a corrected version.

        Args:
            task_prompt: The task instruction.
            api_docs: Documentation of available APIs.
            failed_code: The code that failed to execute or complete the task.
            execution_result: Dict with keys: sandbox_rc, stdout, stderr, reward, task_completed.

        Returns:
            :class:`AgentResponse` with the corrected code.
        """
        self._log("Debugging failed code...")

        if not self.debug_enabled:
            self._log("Debug disabled, skipping.", "WARNING")
            return AgentResponse(code=failed_code, success=False, error="Debug disabled")

        prompt_text = self.DEBUG_PROMPT_TEMPLATE.format(
            task_prompt=task_prompt,
            api_docs=api_docs,
            failed_code=failed_code,
            sandbox_rc=execution_result.get("sandbox_rc", 1),
            stdout=execution_result.get("stdout", ""),
            stderr=execution_result.get("stderr", ""),
            reward=execution_result.get("reward", 0.0),
            task_completed=execution_result.get("task_completed", False),
        )

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "text", "text": prompt_text}]},
        ]

        raw_response = self.query(messages)
        code_blocks = _extract_code(raw_response)
        corrected_code = "\n\n".join(code_blocks) if code_blocks else raw_response

        self._log(f"Generated corrected code ({len(code_blocks)} block(s))")

        return AgentResponse(
            code=corrected_code,
            reasoning=raw_response,
            raw_response=raw_response,
            success=len(code_blocks) > 0,
            metadata={
                "mode": "debug",
                "num_code_blocks": len(code_blocks),
                "original_code": failed_code,
                "execution_result": execution_result,
            },
        )

    # ------------------------------------------------------------------
    # Code Improvement (for code that runs but doesn't complete the task)
    # ------------------------------------------------------------------

    def improve_incomplete_code(
        self,
        task_prompt: str,
        api_docs: str,
        code: str,
        execution_result: dict[str, Any],
    ) -> AgentResponse:
        """Improve code that ran but did not complete the task (reward < 1.0).

        Args:
            task_prompt: The task instruction.
            api_docs: Documentation of available APIs.
            code: The code that ran but didn't complete the task.
            execution_result: Dict with execution results.

        Returns:
            :class:`AgentResponse` with the improved code.
        """
        self._log("Improving incomplete code...")

        skill_docs = self.get_skill_library_docs()

        prompt_text = self.IMPROVE_PROMPT_TEMPLATE.format(
            task_prompt=task_prompt,
            api_docs=api_docs,
            skill_docs=skill_docs,
            code=code,
            reward=execution_result.get("reward", 0.0),
            task_completed=execution_result.get("task_completed", False),
            stdout=execution_result.get("stdout", ""),
            stderr=execution_result.get("stderr", ""),
        )

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "text", "text": prompt_text}]},
        ]

        raw_response = self.query(messages)
        code_blocks = _extract_code(raw_response)
        improved_code = "\n\n".join(code_blocks) if code_blocks else raw_response

        self._log(f"Generated improved code ({len(code_blocks)} block(s))")

        return AgentResponse(
            code=improved_code,
            reasoning=raw_response,
            raw_response=raw_response,
            success=len(code_blocks) > 0,
            metadata={
                "mode": "improve",
                "num_code_blocks": len(code_blocks),
                "original_code": code,
                "execution_result": execution_result,
            },
        )

    # ------------------------------------------------------------------
    # Skill Extraction & Abstraction
    # ------------------------------------------------------------------

    def extract_skills(
        self,
        task_prompt: str,
        api_docs: str,
        successful_code: str,
        task_name: str = "",
        execution_result: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Extract reusable skills from successful code.

        This method uses a two-stage approach:
        1. **Deterministic extraction**: Uses regex-based function extraction
           (from CaP-X's ``extract_functions``) to find existing function definitions.
        2. **LLM-based abstraction**: Queries the LLM to identify reusable patterns
           and abstract them into new skill functions.

        Extracted skills are added to the shared skill library.

        Args:
            task_prompt: The task instruction.
            api_docs: Documentation of available APIs.
            successful_code: The code that successfully completed the task.
            task_name: Name of the task (for tracking skill sources).
            execution_result: Optional execution results for context.

        Returns:
            :class:`AgentResponse` with extracted skill information.
        """
        self._log("Extracting skills from successful code...")

        # Stage 1: Deterministic extraction of existing functions
        existing_functions = extract_functions(successful_code)
        deterministic_skills = []
        for func in existing_functions:
            deterministic_skills.append({
                "name": func["name"],
                "code": func["code"],
                "docstring": func["docstring"],
                "source": "deterministic",
            })

        self._log(f"Deterministic extraction found {len(deterministic_skills)} function(s)")

        # Add deterministic skills to the library
        new_deterministic_names = []
        for skill_info in deterministic_skills:
            self.skill_library.add_skill(
                name=skill_info["name"],
                code=skill_info["code"],
                docstring=skill_info["docstring"],
                source_task=task_name,
            )
            new_deterministic_names.append(skill_info["name"])

        # Stage 2: LLM-based abstraction (if enabled)
        llm_skills: list[dict[str, Any]] = []
        if self.extract_enabled:
            llm_skills = self._llm_extract_skills(
                task_prompt=task_prompt,
                api_docs=api_docs,
                successful_code=successful_code,
                execution_result=execution_result or {},
            )

            # Add LLM-extracted skills to the library
            for skill_info in llm_skills:
                self.skill_library.add_skill(
                    name=skill_info["name"],
                    code=skill_info["code"],
                    docstring=skill_info.get("docstring", ""),
                    source_task=task_name,
                )

        # Auto-promote skills that meet the occurrence threshold
        promoted = self.skill_library.get_promoted_skills(min_occurrences=self.min_occurrences)
        self._log(
            f"Extracted {len(deterministic_skills)} deterministic + {len(llm_skills)} LLM skills. "
            f"Promoted: {len(promoted)}"
        )

        # Save the updated skill library
        self.skill_library.save()

        all_skills = deterministic_skills + llm_skills
        return AgentResponse(
            code=successful_code,
            reasoning=json.dumps({
                "deterministic_skills": deterministic_skills,
                "llm_skills": llm_skills,
                "promoted_count": len(promoted),
            }, indent=2),
            raw_response="",
            success=len(all_skills) > 0,
            metadata={
                "mode": "extract",
                "task_name": task_name,
                "deterministic_skills": deterministic_skills,
                "llm_skills": llm_skills,
                "new_deterministic_names": new_deterministic_names,
                "promoted_count": len(promoted),
                "total_skills_in_library": len(self.skill_library.skills),
            },
        )

    def _llm_extract_skills(
        self,
        task_prompt: str,
        api_docs: str,
        successful_code: str,
        execution_result: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Use the LLM to abstract reusable skills from successful code.

        Args:
            task_prompt: The task instruction.
            api_docs: Documentation of available APIs.
            successful_code: The code that successfully completed the task.
            execution_result: Execution results for context.

        Returns:
            List of skill dicts with keys: name, code, docstring, description.
        """
        # Get existing skill names to avoid duplicates
        existing_skills = "\n".join(
            f"- {name}" for name in self.skill_library.skills.keys()
        ) or "No existing skills."

        prompt_text = self.EXTRACT_PROMPT_TEMPLATE.format(
            task_prompt=task_prompt,
            api_docs=api_docs,
            successful_code=successful_code,
            reward=execution_result.get("reward", 1.0),
            task_completed=execution_result.get("task_completed", True),
            existing_skills=existing_skills,
        )

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "text", "text": prompt_text}]},
        ]

        raw_response = self.query(messages)

        # Parse the JSON response
        skills: list[dict[str, Any]] = []
        try:
            # Try to extract JSON from the response
            json_str = raw_response.strip()
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]

            if "NO_NEW_SKILLS" in json_str:
                self._log("LLM found no new skills to extract.")
                return []

            data = json.loads(json_str)
            for skill_info in data.get("skills", []):
                # Dedent the code (LLMs often add extra indentation)
                code = textwrap.dedent(skill_info.get("code", ""))
                skills.append({
                    "name": skill_info["name"],
                    "code": code,
                    "docstring": skill_info.get("docstring", ""),
                    "description": skill_info.get("description", ""),
                    "source": "llm",
                })
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            self._log(f"Failed to parse LLM skill extraction response: {e}", "WARNING")
            # Fall back: try to extract code blocks as skills
            code_blocks = _extract_code(raw_response)
            for i, block in enumerate(code_blocks):
                funcs = extract_functions(block)
                for func in funcs:
                    skills.append({
                        "name": func["name"],
                        "code": func["code"],
                        "docstring": func["docstring"],
                        "description": "",
                        "source": "llm_fallback",
                    })

        return skills

    # ------------------------------------------------------------------
    # Main run method
    # ------------------------------------------------------------------

    def run(
        self,
        task_prompt: str,
        api_docs: str,
        code: str,
        execution_result: dict[str, Any],
        task_name: str = "",
        output_dir: str | None = None,
    ) -> AgentResponse:
        """Run the summarizer agent on a single trial's code and results.

        This method decides whether to debug (if the code failed) or extract
        skills (if the code succeeded), based on the execution result.

        Args:
            task_prompt: The task instruction.
            api_docs: Documentation of available APIs.
            code: The code that was executed.
            execution_result: Dict with execution results.
            task_name: Name of the task for skill tracking.
            output_dir: Directory to save artifacts.

        Returns:
            :class:`AgentResponse` with the agent's output.
        """
        task_completed = execution_result.get("task_completed", False)
        sandbox_rc = execution_result.get("sandbox_rc", 0)
        reward = execution_result.get("reward", 0.0)

        self._log(
            f"Processing trial: task_completed={task_completed}, "
            f"sandbox_rc={sandbox_rc}, reward={reward:.3f}"
        )

        if task_completed or reward >= 1.0:
            # Success: extract skills
            response = self.extract_skills(
                task_prompt=task_prompt,
                api_docs=api_docs,
                successful_code=code,
                task_name=task_name,
                execution_result=execution_result,
            )
        elif sandbox_rc != 0:
            # Code failed to execute: debug
            response = self.debug_failed_code(
                task_prompt=task_prompt,
                api_docs=api_docs,
                failed_code=code,
                execution_result=execution_result,
            )
        else:
            # Code ran but task not completed: improve
            response = self.improve_incomplete_code(
                task_prompt=task_prompt,
                api_docs=api_docs,
                code=code,
                execution_result=execution_result,
            )

        # Save artifacts
        if output_dir:
            self._save_artifact(
                os.path.join(output_dir, "summarizer_output.py"),
                response.code,
            )
            self._save_json(
                os.path.join(output_dir, "summarizer_metadata.json"),
                response.metadata,
            )

        return response
