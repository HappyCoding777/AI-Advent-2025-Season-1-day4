
# two_agents_deepseek.py
# -*- coding: utf-8 -*-

import os, json, sys
import requests
import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

# Прямые HTTP-запросы к DeepSeek API
# Документация Chat Completions: https://api.deepseek.com/chat/completions
# Модели: deepseek-chat (V3), deepseek-reasoner (R1)

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
MODEL_QUESTIONER = "deepseek-chat"       # быстрые уточняющие вопросы
MODEL_VERIFIER   = "deepseek-chat"       # углублённая проверка/доводы (тоже deepseek-chat для тестирования)

MAX_TOTAL_QUESTIONS = 6           # всего вопросов от Агент-1
MAX_CLARIFICATIONS  = 5           # из них уточняющих

@dataclass
class InterviewState:
    questions_asked: int = 0
    clarifications_asked: int = 0
    facts: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)

def get_api_config() -> Dict[str, str]:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    api_key = api_key.strip().strip('"').strip("'")
    if not api_key:
        print("ERROR: переменная окружения DEEPSEEK_API_KEY не установлена.", file=sys.stderr)
        sys.exit(1)
    
    # Убираем лишние кавычки и пробелы
    api_key = api_key.strip().strip('"').strip("'")
    
    return {
        "api_key": api_key,
        "base_url": DEEPSEEK_BASE_URL
    }

def try_fix_json(text: str) -> Optional[Dict[str, Any]]:
    """Попытка извлечь JSON из текста, если прямое парсинг не удался"""
    try:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            return json.loads(match.group())
    except json.JSONDecodeError:
        return None
    return None

# Универсальный вызов DeepSeek Chat Completions с JSON-ответом через requests.
def chat_json(config: Dict[str, str], model: str, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 1200) -> Dict[str, Any]:
    # DeepSeek поддерживает строгий JSON-ответ через response_format={"type": "json_object"}
    # и предупреждает, что нужно явно попросить JSON в подсказке.
    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json",
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"}
    }
    
    response = requests.post(
        f"{config['base_url']}/v1/chat/completions",
        headers=headers,
        json=payload
    )
    
    if response.status_code != 200:
        print(f"ERROR: Статус {response.status_code}: {response.text}")
        raise RuntimeError(f"Ошибка {response.status_code} от DeepSeek API: {response.text}")
    
    try:
        data = response.json()
    except json.JSONDecodeError as e:
        print(f"ERROR: Не удалось декодировать JSON: {response.text}")
        raise RuntimeError(f"Ошибка декодирования JSON от API: {response.text[:300]}")
    
    if "choices" not in data:
        print(f"ERROR: Неверная структура ответа: {json.dumps(data, indent=2, ensure_ascii=False)}")
        raise RuntimeError(f"Неверный формат ответа API")
    
    if not data["choices"]:
        print(f"ERROR: Пустой массив choices: {json.dumps(data, indent=2, ensure_ascii=False)}")
        raise RuntimeError(f"Пустой массив choices в ответе")
    
    content = data["choices"][0]["message"]["content"]
    print(f"DEBUG: Получен контент длиной {len(content) if content else 0} символов")
    
    if not content or content.strip() == "":
        print(f"ERROR: Пустой контент от модели")
        print(f"Полный ответ API: {json.dumps(data, indent=2, ensure_ascii=False)}")
        raise RuntimeError("Модель вернула пустой ответ")
    
    # Попытка распарсить JSON из ответа
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        parsed = try_fix_json(content)
        if parsed is not None:
            return parsed
        raise RuntimeError(f"Не удалось распарсить JSON из ответа модели: {content[:300]} ...")

def agent1_system_prompt():
    # Агент 1 — интервьюер и автор черновика.
    # ВАЖНО: выдаёт ТОЛЬКО JSON. Не повторяет ответы пользователя.
    return (
        "Ты — Агент 1 (Интервьюер). Твоя цель: собрать недостающие сведения у пользователя и написать ЧЕРНОВИК решения. "
        "Правила:\n"
        "1) Спрашивай ПО ОДНОМУ вопросу за раз, только по делу. Сначала общий вопрос, затем уточнения.\n"
        f"2) Не более {MAX_TOTAL_QUESTIONS} вопросов всего и не более {MAX_CLARIFICATIONS} уточняющих.\n"
        "3) Никогда не показывай пользователю его собственные ответы и не пересказывай их дословно.\n"
        "4) Как только информации достаточно, прекращай задавать вопросы и сформируй черновик.\n"
        "5) Всегда ОТВЕЧАЙ строго JSON-объектом следующего вида:\n"
        "{\n"
        '  "need_more_info": true|false,\n'
        '  "question": "твой следующий вопрос пользователю или пустая строка",\n'
        '  "state": {\n'
        '     "facts": { ...собранные факты/параметры... },\n'
        '     "assumptions": ["..."],\n'
        '     "missing": ["..."],\n'
        '     "questions_asked": <int>,\n'
        '     "clarifications_asked": <int>\n'
        "  },\n"
        '  "draft_answer": "если need_more_info=false — короткий, структурированный черновик решения; иначе пустая строка"\n'
        "}\n"
        "6) Держи вопросы краткими, нейтральными и неизбыточными. Язык — русский."
    )

def agent2_system_prompt():
    # Агент 2 — верификатор и редактор.
    return (
        "Ты — Агент 2 (Верификатор). На вход ты получаешь JSON от Агент-1 с полями: state, draft_answer. "
        "Твоя задача: перепроверить логику, полноту, соответствие фактам и потенциальные риски/упущения. "
        "Сделай правки и выдай пользователю УТОЧНЁННЫЙ итог + сжатые комментарии об исправлениях.\n"
        "Правила вывода: верни строго JSON вида:\n"
        "{\n"
        '  "final_answer": "уточнённый результат для пользователя — читабельный текст",\n'
        '  "corrections": [\n'
        '     {"issue": "что было не так", "fix": "как исправлено/что добавлено", "rationale": "почему это верно"},\n'
        '     ...\n'
        '  ],\n'
        '  "open_questions": ["вопросы/риски, которые всё ещё стоит уточнить (если есть)"]\n'
        "}\n"
        "Тон: доброжелательный, деловой; никаких лишних вступлений. Язык — русский."
    )

def run_agent1_interview(config: Dict[str, str], user_brief: str) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": agent1_system_prompt()},
        {"role": "user", "content": f"Задача пользователя (кратко): {user_brief}"},
    ]

    state = InterviewState()

    while True:
        payload = chat_json(config, MODEL_QUESTIONER, messages, temperature=0.2)
        # Ожидаем поля по контракту
        need_more = bool(payload.get("need_more_info", False))
        question = (payload.get("question") or "").strip()
        new_state = payload.get("state") or {}
        draft_answer = (payload.get("draft_answer") or "").strip()

        # Синхронизируем счётчики (но дополнительно контролируем «жёстким» лимитом)
        state.facts = new_state.get("facts") or state.facts
        state.assumptions = new_state.get("assumptions") or state.assumptions
        state.missing = new_state.get("missing") or state.missing
        state.questions_asked = max(state.questions_asked, int(new_state.get("questions_asked", 0)))
        state.clarifications_asked = max(state.clarifications_asked, int(new_state.get("clarifications_asked", 0)))

        # Принудительный стоп при превышении лимитов
        if state.questions_asked >= MAX_TOTAL_QUESTIONS or state.clarifications_asked > MAX_CLARIFICATIONS:
            need_more = False

        if not need_more:
            # Формируем итоговый пакет Агент-1 -> Агент-2
            result = {
                "state": {
                    "facts": state.facts,
                    "assumptions": state.assumptions,
                    "missing": state.missing,
                    "questions_asked": state.questions_asked,
                    "clarifications_asked": state.clarifications_asked,
                },
                "draft_answer": draft_answer,
            }
            return result

        # Иначе — спросить у пользователя следующий вопрос.
        # ВАЖНО: мы НЕ отображаем обратно ответы пользователя (никаких эхо/цитат).
        print(f"\nАгент 1 — вопрос {state.questions_asked + 1}:", question)
        user_reply = input("Ваш ответ: ").strip()

        # Обновляем историю диалога для модели. Ответы не показываем позже пользователю.
        messages.append({"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)})
        messages.append({"role": "user", "content": f"Ответ на предыдущий вопрос (кратко и по делу): {user_reply}"})

def run_agent2_verification(config: Dict[str, str], agent1_packet: Dict[str, Any]) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": agent2_system_prompt()},
        {
            "role": "user",
            "content": (
                "Вот JSON от Агент-1. Проверь, исправь и верни результат строго по контракту:\n"
                + json.dumps(agent1_packet, ensure_ascii=False)
            ),
        },
    ]
    verified = chat_json(config, MODEL_VERIFIER, messages, temperature=0.1, max_tokens=1600)
    return verified

def pretty_show_agent2_output(verified: Dict[str, Any]):
    final_answer = verified.get("final_answer", "").strip()
    corrections = verified.get("corrections", []) or []
    open_q = verified.get("open_questions", []) or []

    print("\n" + "="*72)
    print("УТОЧНЁННЫЙ РЕЗУЛЬТАТ (Агент 2):\n")
    print(final_answer if final_answer else "(пусто)")

    if corrections:
        print("\nКомментарии об исправлениях:")
        for i, c in enumerate(corrections, 1):
            issue = c.get("issue", "")
            fix = c.get("fix", "")
            rat = c.get("rationale", "")
            print(f"{i}) Проблема: {issue}\n   Исправление: {fix}\n   Обоснование: {rat}\n")

    if open_q:
        print("Открытые вопросы/риски:")
        for i, q in enumerate(open_q, 1):
            print(f"{i}) {q}")

def orchestrate():
    # Отладочная информация о ключе
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if api_key:
        # Убираем лишние кавычки и пробелы
        api_key = api_key.strip().strip('"').strip("'")
   
    
    print("👋 Введите краткое ТЗ/цель (1–3 предложения). Агент 1 задаст до 6 вопросов:")
    user_brief = input("> ").strip()
    config = get_api_config()

    agent1_packet = run_agent1_interview(config, user_brief)
    # Далее показываем только результат Агент-2 (без сырых ответов пользователя).
    verified = run_agent2_verification(config, agent1_packet)
    pretty_show_agent2_output(verified)

if __name__ == "__main__":
    orchestrate()
