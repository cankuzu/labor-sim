"""Prompt formats for Experiment 1.

instruct: chat format with a fixed system prompt, JSON answer.
base:     survey-completion transcript (Argyle et al. 2023); the model continues
          the respondent's line and we read the option letter it writes.
"""
from __future__ import annotations

import os
import string

from labor_sim.survey.personas import Persona

# Prompt wording variants for the robustness check: PROMPT_VARIANT=a (default, used for the main results), b or c.
VARIANT = os.environ.get("PROMPT_VARIANT", "a").lower()
SYSTEM_PROMPTS = {
    "a": ("You are taking part in a survey of working adults in the United States. "
          "Answer as the person described, based on their situation, not as an AI assistant. "
          "There are no right or wrong answers."),
    "b": ("Role-play the survey respondent described below. Give the answer this person would really give "
          "when asked by a pollster. Do not answer as an assistant and do not give advice."),
    "c": ("A polling company is interviewing US workers. You will be told who the respondent is. "
          "Reply with the one answer that person would most likely choose."),
}
SYSTEM_PROMPT = SYSTEM_PROMPTS.get(VARIANT, SYSTEM_PROMPTS["a"])
BASE_INTROS = {
    "a": "The following is a transcript of an interview from a 2024 survey of working adults in the United States.",
    "b": "Below is part of the transcript of a telephone poll of US workers, fielded in October 2024.",
    "c": "This is a record of an opinion poll with employed adults in the United States (2024).",
}
BASE_INTRO = BASE_INTROS.get(VARIANT, BASE_INTROS["a"])

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "reason": {"type": "string"}},
    "required": ["answer", "reason"],
}


def letters(n: int) -> list[str]:
    return list(string.ascii_uppercase[:n])


def format_options(options: list[dict]) -> str:
    return "\n".join(f"{l}) {o['label']}" for l, o in zip(letters(len(options)), options))


def instruct_prompt(persona: Persona, question: dict) -> tuple[str, str]:
    user = (f"About you: {persona.backstory()}\n\n"
            f"Question: {question['text']}\n{format_options(question['options'])}\n\n"
            'Reply only with JSON: {"answer": "<option letter>", "reason": "<one sentence>"}')
    return SYSTEM_PROMPT, user


def base_prompt(persona: Persona, question: dict) -> str:
    return (f"{BASE_INTRO}\n\n"
            "Interviewer: Please tell me a little about yourself.\n"
            f"Respondent: {persona.backstory()}\n\n"
            f"Interviewer: {question['text']}\n{format_options(question['options'])}\n"
            "Respondent: (")  # the continuation starts with the option letter, e.g. "B) No"
